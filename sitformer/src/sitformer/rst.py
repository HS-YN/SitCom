"""Rich Situated Transcription: records, serialization and query-time views."""

import json
import math
from dataclasses import dataclass

import numpy as np

from sitformer._internal.transcript import (
    TranscriptTurn,
    map_slots_to_public_ids,
    render_public_transcript,
)


@dataclass(frozen=True)
class RSTTurn:
    speaker_id: str
    start: float
    end: float
    text: str

    def __post_init__(self):
        if (
            not isinstance(self.speaker_id, str)
            or not self.speaker_id
            or any(c.isspace() or c in "<>=" for c in self.speaker_id)
        ):
            raise ValueError("Invalid speaker ID")
        if (
            not math.isfinite(self.start)
            or not math.isfinite(self.end)
            or self.start < 0
            or self.end < self.start
        ):
            raise ValueError("Turn times must be finite seconds with 0 <= start <= end")
        if not isinstance(self.text, str):
            raise TypeError("Turn text must be a string")


@dataclass(frozen=True)
class RST:
    turns: tuple[RSTTurn, ...]
    ego_slot: str | None = None
    wearer_rule: str = "act_weighted"

    def __post_init__(self):
        object.__setattr__(self, "turns", tuple(self.turns))
        if any(not isinstance(t, RSTTurn) for t in self.turns):
            raise TypeError("RST requires RSTTurn records")
        if any(a.start > b.start for a, b in zip(self.turns, self.turns[1:])):
            raise ValueError("RST turns must be ordered by start time")

    @property
    def speaker_mapping(self):
        return map_slots_to_public_ids(
            [t.speaker_id for t in self.turns], ego_slot=self.ego_slot
        )

    def to_xml(self):
        return render_public_transcript(
            [TranscriptTurn(t.speaker_id, t.start, t.end, t.text) for t in self.turns],
            speaker_mapping=self.speaker_mapping,
        )

    def to_prompt(self):
        """Paper-style utterances; exact benchmark prompt parity is not claimed."""
        ids = self.speaker_mapping
        return "\n".join(
            f"<id={ids[t.speaker_id]} s={t.start:.2f} e={t.end:.2f}>{t.text}"
            for t in self.turns
        )

    def before(self, seconds):
        """Only fully completed utterances; no future words from crossing turns."""
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Query time must be finite and nonnegative")
        return RST(
            tuple(t for t in self.turns if t.end <= seconds),
            self.ego_slot,
            self.wearer_rule,
        )

    def to_dict(self):
        return dict(
            schema_version=1,
            turns=[
                dict(speaker_id=t.speaker_id, start=t.start, end=t.end, text=t.text)
                for t in self.turns
            ],
            ego_slot=self.ego_slot,
            wearer_rule=self.wearer_rule,
            speaker_mapping=self.speaker_mapping,
            transcript_xml=self.to_xml(),
        )

    @classmethod
    def from_dict(cls, value):
        if value.get("schema_version") != 1:
            raise ValueError(
                "Expected structured RST schema_version=1, not a legacy XML-only dict"
            )
        return cls(
            tuple(RSTTurn(**t) for t in value["turns"]),
            value.get("ego_slot"),
            value.get("wearer_rule", "act_weighted"),
        )

    def to_json(self):
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_predictions(cls, seglst, activity, self_logits):
        return _from_predictions(seglst, activity, self_logits)


def _from_predictions(seglst, activity, self_logits):
    activity = np.asarray(activity, dtype=np.float64)
    logits = np.asarray(self_logits, dtype=np.float64)
    if (
        activity.shape != logits.shape
        or activity.ndim != 2
        or activity.shape[1] != 4
        or not len(activity)
    ):
        raise ValueError("Expected matching nonempty [T,4] activity and SELF logits")
    if not np.isfinite(activity).all() or not np.isfinite(logits).all():
        raise ValueError("Non-finite perception output")
    probability = np.exp(logits - logits.max(axis=1, keepdims=True))
    probability /= probability.sum(axis=1, keepdims=True)
    score = (probability * activity).sum(axis=0) / activity.sum(axis=0).clip(min=1e-4)
    ego = f"speaker_{int(score.argmax())}"
    turns = []
    for segment in sorted(seglst, key=lambda s: float(s["start_time"])):
        slot = str(segment["speaker"])
        if slot not in {f"speaker_{i}" for i in range(4)}:
            raise ValueError(f"Unexpected NeMo speaker identifier: {slot}")
        if str(segment.get("words", "")).strip():
            turns.append(
                RSTTurn(
                    slot,
                    float(segment["start_time"]),
                    float(segment["end_time"]),
                    str(segment["words"]),
                )
            )
    return RST(tuple(turns), ego_slot=ego)
