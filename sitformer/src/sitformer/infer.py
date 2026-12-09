"""CLI adapter for Sitformer; model and orchestration logic live in the library."""

import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        required=True,
        help="Local bundle directory or HF model repository ID",
    )
    p.add_argument("--revision", default=None)
    p.add_argument("--audio", type=Path, required=True, help="16 kHz stereo")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--transcribe", action="store_true")
    p.add_argument("--base-nemo", type=Path)
    a = p.parse_args()
    import numpy as np
    import soundfile as sf

    from .asr import ParakeetASR
    from .pipeline import Sitformer

    audio, sr = sf.read(a.audio, dtype="float32", always_2d=True)
    if (
        sr != 16000
        or audio.shape[1] != 2
        or len(audio) < 512
        or not np.isfinite(audio).all()
    ):
        raise ValueError("Sanity failed: expected finite stereo 16 kHz audio")
    del audio
    if a.output_dir.exists():
        raise FileExistsError("Use a new output directory")
    if a.transcribe and a.base_nemo is None:
        p.error("--transcribe requires --base-nemo")
    transcriber = ParakeetASR(a.base_nemo) if a.transcribe else None
    model = Sitformer.from_pretrained(
        a.model, revision=a.revision, device=a.device, transcriber=transcriber
    )
    result = model.process_file(
        a.audio, output_dir=a.output_dir, transcribe=a.transcribe
    )
    print(result.output_dir)


if __name__ == "__main__":
    main()
