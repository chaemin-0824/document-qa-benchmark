# Does adding the page image help document QA?

With the same reference page and question, giving Qwen2-VL both the image and parsed text helped on **16 questions** and hurt on **7**. The other 340 had the same correctness outcome. Two examples show why the average alone is hard to interpret.

| Question in the saved run | Parsed text | Text + image | Reference |
| --- | ---: | ---: | ---: |
| ChartQA, row 22. Share of voters supporting the option to vote early or absentee | 28 | 71 | 71 |
| InfoVQA, row 21. Ashes series won by Australia | 37 | 76 | 37 |

Rows are numbered from 1 in the [archived predictions](results/v12_on_visrag/today/). Each question came with one known reference page. This experiment measures answer generation given that page. It cannot establish how well a retriever would find it.

## Reproduce the comparison

From the repository root, run these commands with Python 3.10 or newer. They use the standard library and the included predictions. No GPU, network access or API key is required.

```sh
python -m benchmark.rescore
python -m unittest discover -s tests -v
```

[The scorer](benchmark/rescore.py) matches question IDs across modes and checks the question, accepted answers, page IDs, model name, backend and recorded input types. It rejects mismatched runs before printing results. The twelve archived files predate revision tracking. New files must agree on generation settings across runs and dataset revisions within each dataset.

## Results

The model was Qwen2-VL-7B-Instruct with 4-bit NF4 weights. The three inputs were the page image, text extracted using Upstage Document Parse, and both together. For each dataset the experiment took up to 100 questions in dataset order. Several questions can refer to one page.

| Dataset | Questions | Distinct pages | Image | Parsed text | Text + image |
| --- | ---: | ---: | ---: | ---: | ---: |
| ChartQA | 63 | 60 | 10 | 10 | 12 |
| InfoVQA | 100 | 29 | 13 | 49 | 50 |
| MP-DocVQA | 100 | 62 | 11 | 70 | 75 |
| SlideVQA | 100 | 84 | 10 | 35 | 36 |
| Macro accuracy | | | 12.47% | 42.47% | 45.01% |

Each dataset row counts correct answers. The last row averages the four dataset accuracies with equal weights. The paired counts above instead count individual questions. These results describe one sample and generation setup.

## Scoring decisions

The archived summaries used substring matching and converted lists of answers into strings. This could accept `no` for `north`. The command prints both the archived counts and scores recalculated from exactly the same predictions. The table uses the recalculated scores.

- [Normalized exact match](benchmark/metrics.py) checks each accepted answer separately after case folding and whitespace normalization. Empty predictions count as misses. There were no empty predictions in the 1,089 saved answers.
- Standalone numbers compare by value, so `1,000.0` and `1000` match. Percent signs must agree and units in text matter. Numeric tolerance defaults to zero. Even a 5% allowance would accept 2019 for 2020.
- `python -m benchmark.rescore --tolerance 0.05` measures sensitivity to that choice across the four datasets. This is a local scoring rule. It does not implement a dataset leaderboard metric or measure OCR accuracy.

## Running a new experiment

The [optional dependencies](requirements-benchmark.txt) are for new runs. The four sources are the `openbmb/VisRAG-Ret-Test-` datasets on Hugging Face. The commands below download data. The first selects pages without sending them for parsing. The second checks the image input without running a model.

```sh
python scripts/parse_visrag_with_upstage.py --dataset ChartQA --qrels-for-first-queries 2 --dry-run
python -m benchmark.v12_on_visrag --dataset ChartQA --oracle --topk 1 --limit 2 --mode image_only --dry-run
```

To generate fresh predictions, remove `--dry-run` and install a compatible model environment. [Parsing](scripts/parse_visrag_with_upstage.py) sends page images to the [Document Parse API](https://console.upstage.ai/api/parse/document-parsing) and may incur charges. It reads `UPSTAGE_API_KEY` from the environment. Keep the resulting cache local. For `parsed_text_only` or `parsed_visual`, pass `--parse-cache data/parsed/ChartQA_upstage.jsonl`. The archived runs used `--max-new-tokens 32`. New parses prefer a single page rendering and skip duplicate table text, so newly generated inputs can differ from the archived experiment.

Use the same `--dataset-revision` commit for parsing, retrieval, evaluation and generation. Use a separate cache for each custom `--dataset-path`. The cache stores a fingerprint of the source path. It cannot detect edits to files at that path. Rebuild legacy caches for custom sources. The reader accepts both the old `tables_markdown` field and the current `table_markup` field, which can contain HTML.

For Qwen, `--model-revision` pins the weights and processor. Omitting a revision lets the upstream version change. MiniCPM requires a reviewed model commit and explicit `--trust-remote-code`. The optional GPT backend sends inputs to OpenAI and may incur charges. It records the served model and requests zero temperature. Repeat runs may still vary.

## Evaluating retrieval separately

[BM25 search](scripts/run_parsed_text_retrieval.py) checks that every page in the corpus has a successful parse before indexing. Using just the reference pages removes potential distractors. To run the following commands, first parse the full corpus without `--qrels-for-first-queries` or `--limit`. Check the expected API cost before doing so.

```sh
python scripts/run_parsed_text_retrieval.py --dataset ChartQA --parse-cache data/parsed/ChartQA_upstage.jsonl --output results/chartqa.trec
python scripts/evaluate_retrieval.py --dataset ChartQA --trec results/chartqa.trec --k 10
```

The [evaluator](scripts/evaluate_retrieval.py) and [generator](benchmark/v12_on_visrag.py) share a six-column TREC reader. Each query needs consecutive ranks starting at 1 and unique page IDs. Pass the ranking to generation using `--trec` in place of `--oracle`.

- Only pages that share a token with the question are eligible. Ties are resolved by the number of shared terms, then by page ID. The order of the cache lines does not matter.
- The last column records the dataset, source fingerprint and revision. The reader checks those fields on runs produced here. Older and third-party rankings without this tag have no source check. Use `--overwrite` to replace an existing ranking.
- Evaluation counts all questions with a positive relevance judgment, including those missing from the ranking. The output reports unmatched question counts in each direction.
- Keep pages from each parser model in their own cache. The API may return a model alias. Only differences in the reported identifier can be detected.

For changes to scoring, add a boundary case in [tests](tests/) and include the old and new counts for the affected dataset. This makes it possible to review a metric change separately from a change in model output.
