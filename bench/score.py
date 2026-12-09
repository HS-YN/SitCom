"""Table 4 metrics; authoritative gold is read separately from predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

COL = {
    "needle": "Retrieval",
    "counting": "Retrieval",
    "temporal_grounding": "Retrieval",
    "causal": "Reasoning",
    "attribute_change": "Reasoning",
    "topic_progression": "Reasoning",
    "relationship": "Reasoning",
    "speaker_ref": "Identity",
    "membership": "Identity",
    "utter_ref": "Utterance",
    "summary": "Summarize",
    "proactive": "Prospective",
}
COLUMNS = (
    "Retrieval",
    "Reasoning",
    "Identity",
    "Utterance",
    "Summarize",
    "Prospective",
)


def load_items(path):
    """Read final public/{gcc,itm}/*.json or an explicit JSON/JSONL item subset."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("gcc/*.json")) + sorted(path.glob("itm/*.json"))
        if not files:
            raise ValueError(
                "Expected gcc/*.json and/or itm/*.json under the benchmark root"
            )
        rows = [row for p in files for row in load_items(p)]
    elif path.suffix == ".jsonl":
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
    else:
        obj = json.loads(path.read_text())
        rows = obj if isinstance(obj, list) else list(obj.values())
    if not rows:
        raise ValueError("Empty benchmark")
    seen = set()
    for row in rows:
        key = row["key"]
        if not isinstance(key, str) or key in seen:
            raise ValueError(f"Invalid or duplicate key: {key}")
        seen.add(key)
        if row["question_type"] not in COL:
            raise ValueError(f"Unknown question type: {row['question_type']}")
        if not isinstance(row.get("answer"), str) or not row["answer"].strip():
            raise ValueError(f"Empty reference: {key}")
        if COL[row["question_type"]] not in ("Utterance", "Summarize"):
            if row["answer"].strip().upper() not in row.get("options", {}):
                raise ValueError(f"MCQ reference is not an option: {key}")
    return rows


def load_predictions(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
    else:
        obj = json.loads(path.read_text())
        rows = obj["results"] if isinstance(obj, dict) else obj
    out = {}
    for row in rows:
        if row["key"] in out:
            raise ValueError(f"Duplicate prediction: {row['key']}")
        pred = row.get("predicted")
        if pred is not None and not isinstance(pred, str):
            raise ValueError("predicted must be a string or null")
        out[row["key"]] = pred
    return out


def item_score(item, prediction):
    """Parsed predictions only; never fall back to raw response or cached score."""
    ref, pred = item["answer"], (prediction or "").strip()
    column = COL[item["question_type"]]
    if not pred:
        return 0.0
    if column not in ("Utterance", "Summarize"):
        return float(
            pred.upper() in item["options"] and pred.upper() == ref.strip().upper()
        )
    if column == "Utterance":
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

        def norm(s):
            return (
                re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip().split()
            )

        r, h = norm(ref), norm(pred)
        if not r or not h:
            return 0.0
        return float(
            sentence_bleu(
                [r], h, weights=(1.0,), smoothing_function=SmoothingFunction().method1
            )
        )
    from rouge_score import rouge_scorer

    return float(
        rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        .score(ref, pred)["rougeL"]
        .fmeasure
    )


def evaluate(items, predictions, allow_missing=False):
    keys = {r["key"] for r in items}
    if len(keys) != len(items):
        raise ValueError("Duplicate benchmark keys")
    extra, missing = set(predictions) - keys, keys - set(predictions)
    if extra:
        raise ValueError(f"{len(extra)} prediction keys outside benchmark")
    if missing and not allow_missing:
        raise ValueError(
            f"{len(missing)} missing predictions; use --allow-missing to score them as zero"
        )
    cols, breakdown, per_item = defaultdict(list), defaultdict(list), []
    for item in items:
        column = COL[item["question_type"]]
        score = item_score(item, predictions.get(item["key"]))
        cols[column].append(score)
        breakdown[f"{item['question_type']}|{item.get('dataset', 'unknown')}"].append(
            score
        )
        per_item.append({"key": item["key"], "column": column, "score": score})
    scores = {c: sum(cols[c]) / len(cols[c]) if cols[c] else None for c in COLUMNS}
    for label, components in (("General", COLUMNS[:2]), ("Moment", COLUMNS[2:])):
        scores[label] = (
            sum(scores[c] for c in components) / len(components)
            if all(scores[c] is not None for c in components)
            else None
        )
    digest = hashlib.sha256(
        json.dumps(items, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return {
        "protocol": "table4-final-parsed-v1",
        "benchmark_sha256": digest,
        "n_items": len(items),
        "missing_predictions": len(missing),
        "scores": scores,
        "n": {c: len(cols[c]) for c in COLUMNS},
        "breakdown": {
            k: {"mean": sum(v) / len(v), "n": len(v)}
            for k, v in sorted(breakdown.items())
        },
        "results": per_item,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", required=True, type=Path)
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()
    result = evaluate(
        load_items(args.benchmark),
        load_predictions(args.predictions),
        args.allow_missing,
    )
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(
        json.dumps(
            {
                "scores": result["scores"],
                "n_items": result["n_items"],
                "missing": result["missing_predictions"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
