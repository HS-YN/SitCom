from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Iterable, Mapping


@dataclass(frozen=True)
class TranscriptTurn:
    """One diarization-bounded ASR turn."""

    slot_id: str
    start: float
    end: float
    text: str
    direction: str | None = None


def map_slots_to_public_ids(
    ordered_slot_ids: Iterable[str],
    *,
    ego_slot: str | None = None,
) -> dict[str, str]:
    """Map neutral model slots to public transcript ids."""

    mapping: dict[str, str] = {}
    next_other = 1
    for slot_id in ordered_slot_ids:
        slot_id = str(slot_id)
        if slot_id in mapping:
            continue
        if ego_slot is not None and slot_id == str(ego_slot):
            mapping[slot_id] = "ego"
        else:
            mapping[slot_id] = str(next_other)
            next_other += 1
    return mapping


def render_public_transcript(
    turns: Iterable[TranscriptTurn],
    *,
    speaker_mapping: Mapping[str, str] | None = None,
) -> str:
    """Render turns as direction-free QA transcript markup."""

    rendered: list[str] = []
    for turn in turns:
        public_id = (
            speaker_mapping.get(turn.slot_id, turn.slot_id)
            if speaker_mapping
            else turn.slot_id
        )
        rendered.append(
            f'<turn id="{escape(str(public_id), quote=True)}" '
            f'start="{turn.start:.2f}" end="{turn.end:.2f}">'
            f"{escape(turn.text, quote=True)}</turn>"
        )
    return "\n".join(rendered)
