from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from io import BytesIO
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.metrics import accuracy  # noqa: E402
from benchmark.parse_cache import (  # noqa: E402
    cache_key, dataset_source_id, evidence_text, load_parse_cache, single_parse_model,
)
from benchmark.text_retrieval import load_trec, trec_run_name  # noqa: E402

MODES = ("image_only", "parsed_text_only", "parsed_visual")
GENERATOR_BACKENDS = ("qwen2vl7b", "qwen2vl7b_bnb4", "minicpmv26", "gpt4o")
DEFAULT_BACKEND = "qwen2vl7b_bnb4"
_MODEL_CACHE: dict[tuple[str, ...], tuple[Any, Any]] = {}
REVISION_SHA = re.compile(r"[0-9a-fA-F]{40}")


def default_model_for_backend(backend: str) -> str:
    defaults = {
        "qwen2vl7b": "Qwen/Qwen2-VL-7B-Instruct",
        "qwen2vl7b_bnb4": "Qwen/Qwen2-VL-7B-Instruct",  # base weights, quantised on load
        "minicpmv26": "openbmb/MiniCPM-V-2_6",
        "gpt4o": "gpt-4o",
    }
    return defaults[backend]


def load_split(
    dataset_path: str, name: str, cache_dir: str | None, revision: str | None = None,
) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    return load_dataset(dataset_path, name=name, split="train", cache_dir=cache_dir, revision=revision)


def load_qrels(
    dataset_path: str, cache_dir: str | None, revision: str | None = None,
) -> dict[str, list[tuple[str, float]]]:
    # Preserve the supplied order of positive pages, as in the archived oracle run.
    pages: dict[str, list[tuple[str, float]]] = {}
    for row in load_split(dataset_path, "qrels", cache_dir, revision):
        if float(row.get("score", 1)) > 0:
            pages.setdefault(str(row["query-id"]), []).append((str(row["corpus-id"]), 1.0))
    return pages


def pil_to_part(img: Image.Image) -> dict[str, str]:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=85)
    return {"mime_type": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode("ascii")}


def build_prompt(query: str, parsed_context: str, mode: str) -> str:
    if mode == "image_only":
        evidence_instruction = "Use only the provided document page image(s)."
        context_block = "(not provided)"
    elif mode == "parsed_text_only":
        evidence_instruction = "Use only the parsed text/table evidence. No images are provided."
        context_block = parsed_context or "(not provided)"
    else:
        evidence_instruction = "Use parsed text/table evidence for exact labels and values, and use images to verify visual/layout evidence."
        context_block = parsed_context or "(not provided)"

    return f"""You are evaluating a document QA method on the VisRAG benchmark.
{evidence_instruction}
Answer only the final answer. For numeric answers, return the exact visible value when possible.
If the evidence is insufficient, answer: insufficient to answer.

[Parsed text/table evidence]
{context_block}

[Question]
{query}
"""


def build_minicpm_messages(prompt: str, images: list[Image.Image]) -> list[dict[str, Any]]:
    content: Any = images + [prompt] if images else prompt
    return [{"role": "user", "content": content}]


def call_minicpmv26(
    query: str, images: list[Image.Image], parsed_context: str, model_name: str,
    mode: str, max_new_tokens: int, *, trust_remote_code: bool = False,
    model_revision: str | None = None,
) -> dict[str, Any]:
    if not trust_remote_code:
        raise ValueError("MiniCPM requires explicit --trust-remote-code approval.")
    if not model_revision or not REVISION_SHA.fullmatch(model_revision):
        raise ValueError("MiniCPM requires --model-revision with a full commit SHA.")
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("MiniCPM requires torch and transformers.") from exc

    model_cache_key = ("minicpmv26", model_name, model_revision)
    if model_cache_key in _MODEL_CACHE:
        model, tokenizer = _MODEL_CACHE[model_cache_key]
    else:
        options = {
            "trust_remote_code": trust_remote_code,
            "revision": model_revision,
            "code_revision": model_revision,
        }
        tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = AutoModel.from_pretrained(model_name, torch_dtype=dtype, **options)
        model = model.eval()
        if torch.cuda.is_available():
            model = model.cuda()
        _MODEL_CACHE[model_cache_key] = (model, tokenizer)

    prompt = build_prompt(query, parsed_context, mode)
    msgs = build_minicpm_messages(prompt, images if mode in {"image_only", "parsed_visual"} else [])
    start = time.time()
    response = model.chat(
        image=None,
        msgs=msgs,
        tokenizer=tokenizer,
        sampling=False,
        max_new_tokens=max_new_tokens,
    )
    return {
        "prediction": response if isinstance(response, str) else str(response),
        "elapsed_sec": round(time.time() - start, 3),
        "input_tokens": 0,
        "output_tokens": 0,
    }


def call_gpt4o(
    query: str, images: list[Image.Image], parsed_context: str, model_name: str,
    mode: str, max_new_tokens: int,
) -> dict[str, Any]:
    from openai import OpenAI, OpenAIError

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for --generator-backend gpt4o")
    client = OpenAI(api_key=api_key)
    content: list[dict[str, Any]] = [{"type": "text", "text": build_prompt(query, parsed_context, mode)}]
    if mode in {"image_only", "parsed_visual"}:
        for image in images:
            encoded = pil_to_part(image)["data"]
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}})
    start = time.time()
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": content}],
            temperature=0,
            max_tokens=max_new_tokens,
        )
    except OpenAIError as exc:
        # Provider error bodies can include request details.
        raise RuntimeError(f"Generation failed ({type(exc).__name__})") from None
    usage = getattr(response, "usage", None)
    return {
        "prediction": response.choices[0].message.content or "",
        "response_model": response.model,
        "system_fingerprint": getattr(response, "system_fingerprint", None),
        "elapsed_sec": round(time.time() - start, 3),
        "input_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
        "output_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
    }


def build_qwen2vl_messages(prompt: str, images: list[Image.Image]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for img in images:
        parts.append({"type": "image", "image": img})
    parts.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": parts}]


def qwen_pixel_limits() -> tuple[int, int]:
    minimum = int(os.environ.get("QWEN_MIN_PIXELS", 256 * 256))
    maximum = int(os.environ.get("QWEN_MAX_PIXELS", 1280 * 1024))
    if not 0 < minimum <= maximum:
        raise ValueError("Expected 0 < QWEN_MIN_PIXELS <= QWEN_MAX_PIXELS")
    return minimum, maximum


def call_qwen2vl(
    query: str, images: list[Image.Image], parsed_context: str, model_name: str,
    mode: str, max_new_tokens: int, use_bnb4: bool,
    model_revision: str | None = None, pixel_limits: tuple[int, int] | None = None,
) -> dict[str, Any]:
    try:
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError("Qwen2-VL requires torch and transformers.") from exc
    try:
        from qwen_vl_utils import process_vision_info
    except ImportError as exc:
        raise RuntimeError("Qwen2-VL requires qwen-vl-utils.") from exc

    model_cache_key = ("qwen2vl7b_bnb4" if use_bnb4 else "qwen2vl7b", model_name, model_revision or "")
    if model_cache_key in _MODEL_CACHE:
        model, processor = _MODEL_CACHE[model_cache_key]
    else:
        kwargs: dict[str, Any] = {"revision": model_revision}
        if use_bnb4:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            kwargs["torch_dtype"] = torch.float16
        else:
            kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"
        model = Qwen2VLForConditionalGeneration.from_pretrained(model_name, **kwargs).eval()
        processor = AutoProcessor.from_pretrained(model_name, revision=model_revision, use_fast=True)
        # Drop sampling-only knobs from the generation_config so do_sample=False
        # doesn't trigger noisy warnings on every call.
        if hasattr(model, "generation_config") and model.generation_config is not None:
            for k in ("temperature", "top_p", "top_k"):
                if hasattr(model.generation_config, k):
                    setattr(model.generation_config, k, None)
        _MODEL_CACHE[model_cache_key] = (model, processor)

    # A cached processor may be reused in a run with different image limits.
    min_pixels, max_pixels = pixel_limits or qwen_pixel_limits()
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = max_pixels
        processor.image_processor.min_pixels = min_pixels
    prompt = build_prompt(query, parsed_context, mode)
    msgs = build_qwen2vl_messages(prompt, images if mode in {"image_only", "parsed_visual"} else [])
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(msgs)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    if torch.cuda.is_available():
        inputs = inputs.to("cuda")
    start = time.time()
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
    out_text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    in_tokens = int(inputs.input_ids.numel())
    out_tokens = int(sum(t.numel() for t in trimmed))
    return {
        "prediction": out_text.strip(),
        "elapsed_sec": round(time.time() - start, 3),
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
    }


def call_generator(
    backend: str, query: str, images: list[Image.Image], parsed_context: str,
    model_name: str, mode: str, max_new_tokens: int, *, trust_remote_code: bool = False,
    model_revision: str | None = None,
    pixel_limits: tuple[int, int] | None = None,
) -> dict[str, Any]:
    if backend in {"qwen2vl7b", "qwen2vl7b_bnb4"}:
        return call_qwen2vl(
            query, images, parsed_context, model_name, mode, max_new_tokens,
            use_bnb4=(backend == "qwen2vl7b_bnb4"),
            model_revision=model_revision, pixel_limits=pixel_limits,
        )
    if backend == "minicpmv26":
        return call_minicpmv26(
            query, images, parsed_context, model_name, mode, max_new_tokens,
            trust_remote_code=trust_remote_code, model_revision=model_revision,
        )
    if backend == "gpt4o":
        return call_gpt4o(query, images, parsed_context, model_name, mode, max_new_tokens)
    raise ValueError(f"Unsupported generator backend: {backend}")


def load_text_pages(
    dataset: str, docids: set[str], path: str, revision: str | None = None, source_id: str | None = None,
) -> tuple[dict[str, str], str | None]:
    cache = load_parse_cache(path)
    parse_model = single_parse_model(doc for doc in cache.values() if doc.dataset == dataset)
    pages = {}
    for docid in sorted(docids):
        doc = cache.get(cache_key(dataset, docid))
        if doc and doc.source_id != source_id:
            raise ValueError(f"Dataset source mismatch for parsed page: {docid}")
        if doc and doc.dataset_revision != revision:
            raise ValueError(f"Dataset revision mismatch for parsed page: {docid}")
        text = evidence_text(doc) if doc else ""
        if not text.strip():
            raise ValueError(f"Missing or empty parsed page: {docid}")
        pages[docid] = f"[Document {docid}]\n{text}"
    return pages, parse_model


def load_images(
    dataset_path: str, docids: set[str], cache_dir: str | None, revision: str | None = None,
) -> dict[str, Image.Image]:
    images = {}
    for row in load_split(dataset_path, "corpus", cache_dir, revision):
        cid = str(row["corpus-id"])
        if cid in docids and row.get("image") is not None:
            images[cid] = row["image"].convert("RGB")
            if len(images) == len(docids):
                break
    missing = docids.difference(images)
    if missing:
        raise ValueError(f"Missing image for {len(missing)} page(s), first: {min(missing)}")
    return images


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate answers from reference or retrieved pages.")
    parser.add_argument(
        "--dataset", required=True,
        choices=["ArxivQA", "ChartQA", "MP-DocVQA", "InfoVQA", "PlotQA", "SlideVQA"],
    )
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--dataset-revision", help="40-character dataset commit SHA")
    parser.add_argument("--cache-dir", default=None)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trec", help="TREC run from retrieval")
    source.add_argument("--oracle", action="store_true", help="Use positive pages from qrels")
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mode", choices=MODES, default="parsed_visual")
    parser.add_argument("--generator-backend", choices=GENERATOR_BACKENDS, default=DEFAULT_BACKEND)
    parser.add_argument(
        "--trust-remote-code", action="store_true",
        help="Allow MiniCPM to run Python code from its model repository",
    )
    parser.add_argument("--parse-cache", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--model-revision", help="40-character model commit SHA (required for MiniCPM)")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--output", default=None)
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing result")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without generation")
    args = parser.parse_args(argv)

    if args.topk < 1 or args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--topk, --limit and --max-new-tokens must be positive")
    if args.mode != "image_only" and not args.parse_cache:
        parser.error(f"--parse-cache is required for mode={args.mode}")
    if args.generator_backend == "minicpmv26" and not (args.trust_remote_code or args.dry_run):
        parser.error("Review the MiniCPM model code before opting in with --trust-remote-code")
    if args.generator_backend != "minicpmv26" and args.trust_remote_code:
        parser.error("--trust-remote-code only applies to MiniCPM")
    if args.generator_backend == "gpt4o" and args.model_revision is not None:
        parser.error("--model-revision applies to Qwen and MiniCPM")
    if args.dataset_revision is not None and not REVISION_SHA.fullmatch(args.dataset_revision):
        parser.error("Provide a full 40-character commit SHA with --dataset-revision")
    if (args.trust_remote_code or args.model_revision is not None) and not REVISION_SHA.fullmatch(args.model_revision or ""):
        parser.error("Provide a full 40-character commit SHA with --model-revision")
    if args.model is None:
        args.model = default_model_for_backend(args.generator_backend)
    source_name = "oracle" if args.oracle else "trec"
    suffix = ".dry_run.json" if args.dry_run else ".json"
    filename = (
        f"{args.dataset}_{args.mode}_{source_name}_{args.generator_backend}"
        f"_top{args.topk}_limit{args.limit or 'all'}{suffix}"
    )
    args.output = Path(args.output) if args.output else ROOT / "results" / "v12_on_visrag" / filename
    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output.name} exists. Choose a new --output or specify --overwrite.")
    return args


def save_run(path: Path, payload: dict, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A concurrent run may have created the same file after argument validation.
    with path.open("w" if overwrite else "x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    dataset_path = args.dataset_path or f"openbmb/VisRAG-Ret-Test-{args.dataset}"
    source_id = dataset_source_id(args.dataset, args.dataset_path)
    pixels = qwen_pixel_limits() if args.generator_backend.startswith("qwen") else None
    if args.oracle:
        run = load_qrels(dataset_path, args.cache_dir, args.dataset_revision)
    else:
        expected_run = trec_run_name(args.dataset, source_id, args.dataset_revision)
        run = load_trec(args.trec, expected_run=expected_run)
    selected = []
    needed = set()
    queries = load_split(dataset_path, "queries", args.cache_dir, args.dataset_revision)
    for ex in islice(queries, args.limit):
        qid = str(ex["query-id"])
        ranked = run.get(qid, [])[:args.topk]
        if not ranked:
            raise ValueError(f"No pages selected for question {qid}")
        docids = [docid for docid, _ in ranked]
        selected.append((ex, docids, [score for _, score in ranked]))
        needed.update(docids)
    if not selected:
        raise ValueError("Empty question set")

    # Validate the complete run before spending tokens on the first question.
    text_pages = {}
    parse_model = None
    corpus = {}
    if args.mode != "image_only":
        text_pages, parse_model = load_text_pages(
            args.dataset, needed, args.parse_cache, revision=args.dataset_revision, source_id=source_id,
        )
    if args.mode != "parsed_text_only":
        corpus = load_images(dataset_path, needed, args.cache_dir, args.dataset_revision)

    rows: list[dict[str, Any]] = []
    for ex, docids, scores in selected:
        qid = str(ex["query-id"])
        query = str(ex["query"])
        answer = ex.get("answer")
        images = [corpus[d] for d in docids] if corpus else []
        parsed_docids = docids if text_pages else []
        parsed_context = "\n\n".join(text_pages[d] for d in parsed_docids)
        row: dict[str, Any] = {
            "dataset": args.dataset,
            "qid": qid,
            "query": query,
            "answer": answer,
            "docids": docids,
            "scores": scores,
            "topk": args.topk,
            "method": args.mode,
            "generator_backend": args.generator_backend,
            "generator_model": args.model,
            "retrieval_source": "oracle_qrels" if args.oracle else "trec",
            "ocr_context_available": bool(parsed_docids),
            "parsed_docids": parsed_docids,
            "n_images": len(images),
        }
        if args.model_revision:
            row["generator_revision"] = args.model_revision
        if args.dry_run:
            row["prediction"] = "DRY_RUN"
        else:
            row.update(call_generator(
                args.generator_backend,
                query,
                images,
                parsed_context=parsed_context,
                model_name=args.model,
                mode=args.mode,
                max_new_tokens=args.max_new_tokens,
                trust_remote_code=args.trust_remote_code,
                model_revision=args.model_revision,
                pixel_limits=pixels,
            ))
        rows.append(row)
        print(f"[{len(rows)}/{len(selected)}] mode={args.mode} pages={len(docids)} images={len(images)}")

    summary = {"dry_run": True, "total": len(rows)} if args.dry_run else accuracy(rows)
    metadata = {
        # A custom path may identify a local account or a private dataset.
        "dataset_path": None if args.dataset_path else dataset_path,
        "source_id": source_id,
        "parse_model": parse_model,
        "dataset_revision": args.dataset_revision,
        "model_revision": args.model_revision,
        "max_new_tokens": args.max_new_tokens,
        "QWEN_MIN_PIXELS": pixels[0] if pixels else None,
        "QWEN_MAX_PIXELS": pixels[1] if pixels else None,
    }
    payload = {"metadata": metadata, "summary": summary, "rows": rows}
    save_run(args.output, payload, overwrite=args.overwrite)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {args.output.name}")


if __name__ == "__main__":
    main()
