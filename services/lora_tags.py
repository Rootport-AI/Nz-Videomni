"""Prompt-embedded ``<lora:name[:strength[:audio_strength]]>`` parsing and
local-minimal stripping (Algorithm β).

Shared backend counterpart of the WebUI's ``loraTags.ts``. Strips matched tags
only at their immediate boundary so unrelated whitespace, indentation, blank
lines, and structured/JSON prompts remain byte-for-byte intact.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from api.models import LoraSpec

LORA_TAG_RE = re.compile(
    r"<lora:([^:>]+)(?::([^:>]*))?(?::([^>]*))?>",
    re.IGNORECASE,
)
INVALID_NAME_RE = re.compile(r"[\\/]|\.\.")

LORA_WEIGHT_MIN = 0.05
LORA_WEIGHT_MAX = 2.0
LORA_WEIGHT_DEFAULT = 1.0
LORA_AUDIO_WEIGHT_MIN = 0.0
LORA_AUDIO_WEIGHT_MAX = 2.0
LORA_NAME_MAX_LENGTH = 200


@dataclass(frozen=True)
class ParsedLoraPrompt:
    stripped_prompt: str
    loras: list[LoraSpec]


def _parse_finite_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text or "_" in text:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def _parse_video_strength(raw: str | None) -> float:
    val = _parse_finite_float(raw)
    if val is None:
        return LORA_WEIGHT_DEFAULT
    return min(max(val, LORA_WEIGHT_MIN), LORA_WEIGHT_MAX)


def _parse_audio_strength(raw: str | None) -> float | None:
    val = _parse_finite_float(raw)
    if val is None:
        return None
    return min(max(val, LORA_AUDIO_WEIGHT_MIN), LORA_AUDIO_WEIGHT_MAX)


def _is_valid_lora_name(name: str) -> bool:
    return bool(name) and len(name) <= LORA_NAME_MAX_LENGTH and not INVALID_NAME_RE.search(name)


def _find_line_end(text: str, pos: int) -> int:
    next_cr = text.find("\r", pos)
    next_lf = text.find("\n", pos)
    if next_cr == -1 and next_lf == -1:
        return len(text)
    if next_cr == -1:
        return next_lf
    if next_lf == -1:
        return next_cr
    return min(next_cr, next_lf)


def remove_spans_local_minimal(text: str, spans: Sequence[tuple[int, int]]) -> str:
    """Remove non-overlapping ``[start, end)`` spans with local-minimal
    whitespace cleanup (Algorithm β).

    Processes spans from last to first and recomputes line boundaries against
    the latest updated string ``s`` at every step:

    1. Standalone tag line (only ``[ \\t]*`` around the tag on its line):
       removes the line plus one adjacent line break (handling CRLF ``\\r\\n``
       without leaving an orphaned ``\\r``), or returns ``""`` if the whole
       string was that single line.
    2. Same line with other content: adjusts at most one adjacent ASCII space
       so spaces/tabs used for indentation and surrounding text stay intact.
    """
    if not spans:
        return text

    s = text
    for start, end in reversed(spans):
        prev_nl = s.rfind("\n", 0, start)
        line_start = 0 if prev_nl == -1 else prev_nl + 1
        line_end = _find_line_end(s, end)

        before_is_indent_only = all(ch in " \t" for ch in s[line_start:start])
        after_is_ws_only = all(ch in " \t" for ch in s[end:line_end])

        if before_is_indent_only and after_is_ws_only:
            if s[line_end : line_end + 2] == "\r\n":
                s = s[:line_start] + s[line_end + 2 :]
            elif line_end < len(s) and s[line_end] == "\n":
                s = s[:line_start] + s[line_end + 1 :]
            elif line_start > 0:
                prev_nl_start = (
                    line_start - 2
                    if line_start >= 2 and s[line_start - 2 : line_start] == "\r\n"
                    else line_start - 1
                )
                s = s[:prev_nl_start] + s[line_end:]
            else:
                s = s[line_end:]
            continue

        before_char = s[start - 1] if start > 0 else ""
        after_char = s[end] if end < len(s) else ""

        if before_char == " " and after_char == " ":
            s = s[:start] + s[end + 1 :]
        elif after_char == " " and before_is_indent_only:
            s = s[:start] + s[end + 1 :]
        elif before_char == " " and not before_is_indent_only:
            s = s[: start - 1] + s[end:]
        else:
            s = s[:start] + s[end:]

    return s


def merge_and_dedupe_loras(
    existing: Sequence[LoraSpec],
    extracted: Sequence[LoraSpec],
) -> list[LoraSpec]:
    """Merge ``existing`` and ``extracted`` LoRA specs, keeping first-seen
    position with last occurrence winning on exact (case-sensitive) name match.
    """
    merged: dict[str, LoraSpec] = {}
    for spec in existing:
        merged[spec.name] = spec
    for spec in extracted:
        merged[spec.name] = spec
    return list(merged.values())


def parse_lora_prompt(prompt: str) -> ParsedLoraPrompt:
    """Extract valid ``<lora:...>`` tags from ``prompt`` and strip them with
    Algorithm β. Invalid names (empty, path-like, or >200 chars) are ignored
    and left untouched in the prompt.
    """
    if not prompt or "<" not in prompt:
        return ParsedLoraPrompt(stripped_prompt=prompt, loras=[])

    spans: list[tuple[int, int]] = []
    collected: list[LoraSpec] = []
    for match in LORA_TAG_RE.finditer(prompt):
        name = match.group(1).strip()
        if not _is_valid_lora_name(name):
            continue
        strength = _parse_video_strength(match.group(2))
        audio_strength = _parse_audio_strength(match.group(3))
        collected.append(
            LoraSpec(name=name, strength=strength, audio_strength=audio_strength)
        )
        spans.append((match.start(), match.end()))

    if not spans:
        return ParsedLoraPrompt(stripped_prompt=prompt, loras=[])

    return ParsedLoraPrompt(
        stripped_prompt=remove_spans_local_minimal(prompt, spans),
        loras=merge_and_dedupe_loras([], collected),
    )


def strip_lora_tags_only(prompt: str) -> str:
    """Remove valid ``<lora:...>`` tags from ``prompt`` with Algorithm β
    without applying them (used for chained per-clip prompts and negative
    prompts).
    """
    if not prompt or "<" not in prompt:
        return prompt

    spans: list[tuple[int, int]] = []
    for match in LORA_TAG_RE.finditer(prompt):
        name = match.group(1).strip()
        if not _is_valid_lora_name(name):
            continue
        spans.append((match.start(), match.end()))

    if not spans:
        return prompt
    return remove_spans_local_minimal(prompt, spans)
