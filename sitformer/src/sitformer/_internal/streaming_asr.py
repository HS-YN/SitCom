"""Single-recording Parakeet transcription from soft speaker activity."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

SAMPLE_RATE = 16000


SORTFORMER_MAX_SPEAKERS = 4


@dataclass(frozen=True)
class StreamingAudioInputs:
    wav_paths: list[Path]
    manifest_path: Path
    sample_ids: list[str]
    audio_durations: list[float]


def pad_speaker_mask_mats(
    mask_mats: list[np.ndarray],
    *,
    max_speakers: int = SORTFORMER_MAX_SPEAKERS,
) -> np.ndarray:
    """Pad variable-length soft speaker masks to `[B, T, S]` without thresholding."""
    if not mask_mats:
        return np.zeros((0, 0, int(max_speakers)), dtype=np.float32)
    max_t = max(int(np.asarray(mask).shape[0]) for mask in mask_mats)
    out = np.zeros((len(mask_mats), max_t, int(max_speakers)), dtype=np.float32)
    for idx, mask in enumerate(mask_mats):
        arr = np.asarray(mask, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(
                f"mask_mats[{idx}] must be 2-D [T, S], got shape={arr.shape}"
            )
        t = min(arr.shape[0], max_t)
        s = min(arr.shape[1], int(max_speakers))
        out[idx, :t, :s] = arr[:t, :s]
    return out


def prepare_streaming_audio_inputs(
    *,
    audios: list[dict],
    sample_rate: int,
    tmp_dir: Path,
    manifest_stem: str = "streaming",
) -> StreamingAudioInputs:
    """Write mono WAVs and a NeMo manifest for streaming ASR."""
    import soundfile as sf

    tmp_dir.mkdir(parents=True, exist_ok=True)
    wav_paths: list[Path] = []
    sample_ids: list[str] = []
    audio_durations: list[float] = []
    manifest_path = tmp_dir / f"{manifest_stem}_{os.getpid()}_manifest.json"

    with manifest_path.open("w") as manifest_f:
        for idx, audio in enumerate(audios):
            left = np.asarray(audio["left"], dtype=np.float32)
            right = np.asarray(audio["right"], dtype=np.float32)
            stem = str(audio.get("stem") or f"{manifest_stem}_{os.getpid()}_{idx}")
            sample_id = str(audio.get("sample_id", stem))
            mono = ((left + right) / 2.0).astype(np.float32)
            duration_s = float(mono.shape[0]) / float(sample_rate)
            wav_path = tmp_dir / f"{stem}.wav"
            sf.write(str(wav_path), mono, sample_rate)
            manifest_f.write(
                json.dumps(
                    {
                        "audio_filepath": str(wav_path),
                        "duration": round(duration_s, 3),
                        "offset": 0.0,
                    }
                )
                + "\n"
            )
            wav_paths.append(wav_path)
            sample_ids.append(sample_id)
            audio_durations.append(duration_s)

    return StreamingAudioInputs(
        wav_paths=wav_paths,
        manifest_path=manifest_path,
        sample_ids=sample_ids,
        audio_durations=audio_durations,
    )


def render_turn_xml_from_seglst(seglst: Iterable[Mapping[str, object]]) -> str:
    """Render a NeMo seglst dict list as ``<turn id=... start=... end=...>words</turn>`` XML."""
    rendered: list[str] = []
    for seg in seglst:
        words = str(seg.get("words", "")).strip()
        if not words:
            continue
        speaker = escape(str(seg["speaker"]), quote=True)
        start = float(seg["start_time"])
        end = float(seg["end_time"])
        rendered.append(
            f'<turn id="{speaker}" start="{start:.2f}" end="{end:.2f}">'
            f"{escape(words, quote=False)}</turn>"
        )
    return "\n".join(rendered)


def _load_multitalker_config():
    """Import the packaged upstream configuration (numeric defaults unchanged)."""
    from sitformer._internal.multitalker_config import MultitalkerTranscriptionConfig

    return MultitalkerTranscriptionConfig


def _setup_diar_model_for_streaming(diar_model: Any, cfg: Any) -> Any:
    """Apply streaming-mode settings from cfg to an already-loaded SortformerEncLabelModel."""
    diar_model.streaming_mode = cfg.streaming_mode
    diar_model.sortformer_modules.chunk_len = cfg.chunk_len
    diar_model.sortformer_modules.spkcache_len = cfg.spkcache_len
    diar_model.sortformer_modules.chunk_left_context = cfg.chunk_left_context
    diar_model.sortformer_modules.chunk_right_context = cfg.chunk_right_context
    diar_model.sortformer_modules.fifo_len = cfg.fifo_len
    diar_model.sortformer_modules.log = cfg.log
    diar_model.sortformer_modules.spkcache_refresh_rate = cfg.spkcache_refresh_rate
    return diar_model


def streaming_multispk_transcribe_mask_batch(
    *,
    asr_model: Any,
    diar_model: Any,
    audios: list[dict],
    mask_mats: list[np.ndarray],
    sample_rate: int,
) -> list[dict]:
    """Transcribe one recording with four speaker slots in FP32."""
    import tempfile

    import torch
    from nemo.collections.asr.parts.utils.multispk_transcribe_utils import (
        SpeakerTaggedASR,
    )
    from nemo.collections.asr.parts.utils.streaming_utils import (
        CacheAwareStreamingAudioBuffer,
    )
    from omegaconf import OmegaConf

    if len(audios) != 1 or sample_rate != 16000:
        raise ValueError("Expected one 16 kHz recording")
    if len(audios) != len(mask_mats):
        raise ValueError(
            f"audios and mask_mats length mismatch: {len(audios)} != {len(mask_mats)}"
        )

    tmp_dir = Path(tempfile.gettempdir())
    prepared = prepare_streaming_audio_inputs(
        audios=audios,
        sample_rate=sample_rate,
        tmp_dir=tmp_dir,
        manifest_stem="soft_mask_streaming",
    )
    previous_rttms = getattr(diar_model, "rttms_mask_mats", None)
    per_id: dict[str, list[dict]] = {path.stem: [] for path in prepared.wav_paths}

    try:
        MultitalkerTranscriptionConfig = _load_multitalker_config()
        cfg = OmegaConf.structured(MultitalkerTranscriptionConfig())
        cfg.online_normalization = False
        cfg.pad_and_drop_preencoded = False
        cfg.sent_break_sec = 2.0
        cfg.manifest_file = str(prepared.manifest_path)
        cfg.audio_file = None
        cfg.batch_size = len(prepared.wav_paths)
        cfg.max_num_of_spks = 4
        cfg.masked_asr = False
        cfg.use_amp = False

        soft_masks = pad_speaker_mask_mats(mask_mats, max_speakers=4)
        diar_model.rttms_mask_mats = torch.as_tensor(
            soft_masks,
            dtype=torch.float32,
            device=asr_model.device,
        )
        diar_model = _setup_diar_model_for_streaming(diar_model, cfg)

        streaming_buffer = CacheAwareStreamingAudioBuffer(
            model=asr_model,
            online_normalization=cfg.online_normalization,
            pad_and_drop_preencoded=cfg.pad_and_drop_preencoded,
        )
        for wav_path in prepared.wav_paths:
            streaming_buffer.append_audio_file(
                audio_filepath=str(wav_path), stream_id=-1
            )

        multispk_asr_streamer = SpeakerTaggedASR(cfg, asr_model, diar_model)
        device_type = getattr(getattr(asr_model, "device", None), "type", "cuda")
        with torch.inference_mode(), torch.no_grad():
            for step_num, (chunk_audio, chunk_lengths) in enumerate(
                iter(streaming_buffer)
            ):
                drop_extra_pre_encoded = (
                    0
                    if step_num == 0 and not cfg.pad_and_drop_preencoded
                    else asr_model.encoder.streaming_cfg.drop_extra_pre_encoded
                )
                with torch.amp.autocast(device_type, enabled=False):
                    multispk_asr_streamer.perform_parallel_streaming_stt_spk(
                        step_num=step_num,
                        chunk_audio=chunk_audio,
                        chunk_lengths=chunk_lengths,
                        is_buffer_empty=streaming_buffer.is_buffer_empty(),
                        drop_extra_pre_encoded=drop_extra_pre_encoded,
                    )

        samples = [{"audio_filepath": str(path)} for path in prepared.wav_paths]
        raw_seglst = (
            multispk_asr_streamer.generate_seglst_dicts_from_parallel_streaming(
                samples=samples
            )
        )
        if raw_seglst and isinstance(raw_seglst[0], list):
            for wav_path, segs in zip(prepared.wav_paths, raw_seglst):
                per_id[wav_path.stem] = list(segs)
        else:
            for seg in raw_seglst:
                sid = seg.get("session_id")
                if sid in per_id:
                    per_id[sid].append(seg)

    finally:
        if hasattr(asr_model, "set_speaker_targets"):
            asr_model.set_speaker_targets(None, None)
        diar_model.rttms_mask_mats = previous_rttms
        for path in [*prepared.wav_paths, prepared.manifest_path]:
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    results: list[dict] = []
    for wav_path, sample_id, duration_s in zip(
        prepared.wav_paths,
        prepared.sample_ids,
        prepared.audio_durations,
    ):
        seglst = per_id.get(wav_path.stem, [])
        clipped: list[dict] = []
        for seg in seglst:
            st = max(0.0, float(seg["start_time"]))
            en = max(st, min(float(seg["end_time"]), duration_s))
            seg2 = dict(seg)
            seg2["start_time"] = round(min(st, duration_s), 3)
            seg2["end_time"] = round(en, 3)
            clipped.append(seg2)
        results.append(
            {
                "sample_id": sample_id,
                "audio_duration_s": round(duration_s, 3),
                "seglst": clipped,
                "transcript_xml": render_turn_xml_from_seglst(clipped),
            }
        )
    return results
