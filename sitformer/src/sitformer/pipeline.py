"""Sitformer composes perception, transcription and on-demand response."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .perceiver import SitformerPerceiver
from .rst import RST


@dataclass(frozen=True)
class RecordingResult:
    perception: dict[str, np.ndarray]
    rst: RST | None
    output_dir: Path


class Sitformer:
    def __init__(self, perceiver=None, *, transcriber=None, responder=None):
        self.perceiver = perceiver
        self.transcriber = transcriber
        self.responder = responder

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path,
        *,
        revision=None,
        device="cpu",
        local_files_only=False,
        transcriber=None,
        responder=None,
    ):
        perceiver = SitformerPerceiver.from_pretrained(
            model_id_or_path,
            revision=revision,
            device=device,
            local_files_only=local_files_only,
        )
        return cls(perceiver, transcriber=transcriber, responder=responder)

    def answer(self, rst, question, *, as_of=None):
        """Answer from an existing RST; never re-run perception or ASR."""
        if self.responder is None:
            raise RuntimeError("Configure a Responder before answering questions")
        return self.responder.answer(rst, question, as_of=as_of)

    def transcribe_file(self, audio_path, *, output_dir):
        return self.process_file(audio_path, output_dir=output_dir, transcribe=True).rst

    def process_file(self, audio_path, *, output_dir, transcribe=False):
        import soundfile as sf

        if self.perceiver is None:
            raise RuntimeError("Configure a Perceiver before processing audio")
        if transcribe and self.transcriber is None:
            raise RuntimeError("Configure an ASR transcriber before requesting RST")
        audio_path, output_dir = Path(audio_path).resolve(), Path(output_dir).resolve()
        audio, sr = sf.read(audio_path, dtype="float32", always_2d=True)
        if (
            sr != 16000
            or audio.shape[1] != 2
            or len(audio) < 512
            or not np.isfinite(audio).all()
        ):
            raise ValueError(
                "Sanity failed: finite stereo 16 kHz audio, >=512 samples required"
            )
        output_dir.mkdir(parents=True, exist_ok=False)
        result = self.perceiver.predict(audio, sample_rate=sr)
        sid = "audio"
        for key, name in [
            ("activity", "preds"),
            ("self_logits", "slot_self"),
            ("doa_logits", "frame_doa"),
        ]:
            np.savez(
                output_dir / (name + ".npz"), **{sid: result[key].astype(np.float16)}
            )
        manifest = output_dir / "input.jsonl"
        manifest.write_text(
            json.dumps(
                dict(
                    sample_id=sid,
                    audio_path=str(audio_path),
                    audio_duration_s=len(audio) / sr,
                    sample_rate=sr,
                )
            )
            + "\n"
        )
        metadata = dict(
            sample_id=sid,
            sample_rate=sr,
            duration_s=len(audio) / sr,
            frame_rate_hz=12.5,
            precision="fp32",
            storage_dtype="float16",
            output_shapes={k: list(v.shape) for k, v in result.items()},
            scope="Perceiver outputs; DOA/SELF are logits, not probabilities",
            continuous_microphone_api=False,
            asr_completed=False,
        )
        metadata_path = output_dir / "inference.json"
        metadata_path.write_text(json.dumps(metadata, indent=2))
        rst = None
        if transcribe:
            with self.perceiver.offloaded():
                segments = self.transcriber.transcribe(
                    manifest=manifest,
                    predictions=output_dir / "preds.npz",
                    output_dir=output_dir / "asr",
                    sample_id=sid,
                )
            rst = RST.from_predictions(
                segments,
                result["activity"].astype(np.float16),
                result["self_logits"].astype(np.float16),
            )
            (output_dir / "rst.json").write_text(rst.to_json())
            (output_dir / "rst.xml").write_text(rst.to_xml() + "\n")
            metadata["asr_completed"] = True
            metadata_path.write_text(json.dumps(metadata, indent=2))
        return RecordingResult(result, rst, output_dir)
