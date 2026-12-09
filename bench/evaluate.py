"""Run a trusted local adapter against immutable, already-cut benchmark audio."""

import argparse
import importlib
import json
from pathlib import Path

from .score import load_items


def adapter_payload(item, audio_root):
    root = Path(audio_root).resolve()
    audio = (root / item["audio"]).resolve()
    if not audio.is_relative_to(root) or not audio.is_file():
        raise ValueError(f"Missing audio or path outside audio root: {item['key']}")

    return {
        "key": item["key"],
        "query": item["query"],
        "options": item.get("options", {}),
        "question_type": item["question_type"],
        "listener": item.get("listener"),
        "audio": str(audio),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--adapter", required=True, help="Trusted Python module:function")
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    items = load_items(args.benchmark)
    payloads = [adapter_payload(item, args.audio_root) for item in items]
    if args.output.exists():
        raise FileExistsError(args.output)
    mod, name = args.adapter.split(":", 1)
    predict = getattr(importlib.import_module(mod), name)

    with args.output.open("x") as f:
        for payload in payloads:
            try:
                pred = predict(payload)
                if pred is not None and not isinstance(pred, str):
                    raise TypeError("Adapter must return parsed answer string or None")
                row = {"key": payload["key"], "predicted": pred}
            except Exception as exc:
                row = {
                    "key": payload["key"],
                    "predicted": None,
                    "error_type": type(exc).__name__,
                }
            f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
