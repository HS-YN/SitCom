"""Parakeet integration; kept separate from Perceiver and RST serialization."""

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ParakeetASR:
    base_nemo: Path

    def __post_init__(self):
        self.base_nemo = Path(self.base_nemo).resolve()
        if not self.base_nemo.is_file():
            raise FileNotFoundError(self.base_nemo)

    def command(self, *, manifest, predictions, output_dir):
        return [
            sys.executable,
            "-m",
            "sitformer._asr_worker",
            "--manifest",
            str(manifest),
            "--output-dir",
            str(output_dir),
            "--diar-preds",
            str(predictions),
            "--sortformer-path",
            str(self.base_nemo),
        ]

    def transcribe(self, *, manifest, predictions, output_dir, sample_id):
        output_dir = Path(output_dir)
        if output_dir.exists():
            raise FileExistsError(output_dir)
        subprocess.run(
            self.command(
                manifest=manifest, predictions=predictions, output_dir=output_dir
            ),
            check=True,
        )
        meta = json.loads((output_dir / "run_meta.json").read_text())
        if meta["n_in"] != 1 or meta["n_skipped"] != 0 or meta["n_emitted"] != 1:
            raise RuntimeError("ASR did not emit the input; inspect asr/skipped.jsonl")
        rows = [
            json.loads(s)
            for s in (output_dir / "turn_transcripts.jsonl").read_text().splitlines()
            if s.strip()
        ]
        if len(rows) != 1 or rows[0]["sample_id"] != sample_id:
            raise RuntimeError("ASR sample ID/count mismatch")
        return rows[0]["seglst"]
