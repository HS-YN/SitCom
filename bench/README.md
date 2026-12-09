# SitCom-Bench

Evaluate listener-grounded questions and score predictions using the Table 4
metrics. Run commands from the repository root.

## Score predictions

```bash
python -m pip install -r bench/requirements.txt
python -m bench.score \
  --benchmark /path/to/bench/public \
  --predictions predictions.jsonl \
  --output scores.json
```

The benchmark may be a `{gcc,itm}/*.json` directory, JSON list/keyed object, or
JSONL subset. Prediction rows use the full item key and a parsed answer:

```json
{"key": "gcc/sitcom/0000", "predicted": "A"}
```

Use a single letter for MCQ, text for open questions, or `null` for a failed
response. References are read from the benchmark, not the predictions.

| Column | Categories | Metric |
| --- | --- | --- |
| Retrieval | Needle, counting, temporal grounding | Accuracy |
| Reasoning | Causal, attribute change, topic progression, relationship | Accuracy |
| Identity | Speaker reference, membership | Accuracy |
| Utterance | Utterance recall | BLEU-1 |
| Summarize | Summarization | ROUGE-L F1 |
| Prospective | Prospective inference | Accuracy |

Items are pooled across datasets within each column. **General** averages
Retrieval and Reasoning; **Moment** averages the four remaining columns.
Scores are in [0, 1]. Empty responses score zero. Missing predictions are errors
unless `--allow-missing` is specified, which scores them as zero.

## Run your model

```bash
python -m bench.evaluate \
  --benchmark /path/to/bench/public \
  --audio-root /path/to/bench \
  --adapter my_adapter:predict \
  --output predictions.jsonl
```

Implement `predict(item) -> str | None` in `my_adapter.py`. It receives
`audio` (absolute clip path), `query`, `options`, `question_type`, `listener`
and `key`. Gold answers and reference transcripts are not passed to the adapter.

Use the supplied clips. Do not process a full conversation and then truncate its
transcript for an in-the-moment question. Record model revision, prompts and
decoding settings alongside results. This interface does not include every
paper baseline's inference implementation.
