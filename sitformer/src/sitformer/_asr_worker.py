"""Parakeet subprocess for a single recording."""

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

ASR_MODEL = "nvidia/multitalker-parakeet-streaming-0.6b-v1"
ASR_REVISION = "8749fc71fd6e2d88ef230159bbf2aea69b524ee1"


def load_inputs(manifest, predictions):
    rows = [json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip()]
    if len(rows) != 1:
        raise ValueError("ASR worker requires exactly one recording")
    row = rows[0]
    audio, sr = sf.read(row["audio_path"], dtype="float32", always_2d=True)
    if (
        sr != 16000
        or audio.shape[1] != 2
        or len(audio) < 512
        or not np.isfinite(audio).all()
    ):
        raise ValueError("Expected finite 16 kHz stereo audio")
    with np.load(predictions, allow_pickle=False) as data:
        masks = np.asarray(data[row["sample_id"]], dtype=np.float32)
    if (
        masks.ndim != 2
        or masks.shape[1] != 4
        or not len(masks)
        or not np.isfinite(masks).all()
    ):
        raise ValueError("Expected finite nonempty [T,4] speaker activity")
    if (masks < 0).any() or (masks > 1).any():
        raise ValueError("Speaker activity must be probabilities")
    if abs(len(masks) / 12.5 - len(audio) / sr) > 0.16:
        raise ValueError("Activity frames do not match audio duration")
    return row, audio, masks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--diar-preds", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sortformer-path", type=Path, required=True)
    a = p.parse_args()
    row, audio, masks = load_inputs(a.manifest, a.diar_preds)
    if not a.sortformer_path.is_file():
        raise FileNotFoundError(a.sortformer_path)
    a.output_dir.mkdir(parents=True, exist_ok=False)
    import torch
    from huggingface_hub import hf_hub_download
    from nemo.collections.asr.models import ASRModel, SortformerEncLabelModel

    from ._internal.streaming_asr import streaming_multispk_transcribe_mask_batch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()
    diar = (
        SortformerEncLabelModel.restore_from(str(a.sortformer_path), map_location="cpu")
        .to(device)
        .eval()
    )
    asr_file = hf_hub_download(
        ASR_MODEL, "multitalker-parakeet-streaming-0.6b-v1.nemo", revision=ASR_REVISION
    )
    asr = ASRModel.restore_from(asr_file, map_location="cpu").to(device).eval()

    graph_mode = os.environ.get("ASR_CUDA_GRAPH_MODE", "").strip()
    if graph_mode:
        asr.decoding.decoding.decoding_computer.force_cuda_graphs_mode(graph_mode)
    elif os.environ.get("DISABLE_ASR_CUDA_GRAPHS", "0") == "1":
        asr.disable_cuda_graphs()
    result = streaming_multispk_transcribe_mask_batch(
        asr_model=asr,
        diar_model=diar,
        audios=[
            dict(
                left=audio[:, 0],
                right=audio[:, 1],
                sample_id=row["sample_id"],
                stem="sitformer_" + uuid.uuid4().hex,
            )
        ],
        mask_mats=[masks],
        sample_rate=16000,
    )
    if len(result) != 1 or result[0]["sample_id"] != row["sample_id"]:
        raise RuntimeError("ASR output count or sample ID mismatch")
    (a.output_dir / "turn_transcripts.jsonl").write_text(
        json.dumps(result[0], ensure_ascii=False) + "\n"
    )
    (a.output_dir / "skipped.jsonl").write_text("")
    (a.output_dir / "run_meta.json").write_text(
        json.dumps(
            dict(
                n_in=1,
                n_emitted=1,
                n_skipped=0,
                asr_model=ASR_MODEL,
                asr_revision=ASR_REVISION,
                precision="fp32",
                masked_asr=False,
                sent_break_sec=2.0,
                device=str(device),
                elapsed_s=time.perf_counter() - start,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
