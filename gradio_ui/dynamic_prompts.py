"""Dynamic Prompts for the Gradio UI: the request keys and the ``<lora:...>``
tag rule (no ``gradio`` import; pure functions).

Dynamic Prompts is the server's expansion of ``{a|b}`` choices and
``__name__`` wildcards in the prompt before it is generated
(``services/dynamic_prompts.py``). Every base model and every send takes it
(``POST /generate`` and ``POST /generate/chain``), so the Settings tab's three
checkboxes ride on every Gradio send.

* :func:`dynamic_prompts_fields` -- the operation panel's
  ``webui/src/shell/dynamicPromptsSettings.ts`` ``dynamicPromptsRequestFields``:
  nothing at all while disabled (every body stays byte-identical to one made
  without the checkboxes); while enabled ``dynamic_prompts_enabled: true`` and
  only those of the other two that differ from the server's defaults. Each send
  places them right after its Settings keys, where the panel spreads them
  after ``accelerationRequestFields``.
* :func:`find_dynamic_variant_spans`, :func:`has_dynamic_prompt_syntax` and
  :func:`is_dynamic_lora_occurrence` -- the panel's ``webui/src/lora/loraTags.ts``
  ``skipDynamicVariants`` rule: while Dynamic Prompts is on, a ``<lora:...>``
  tag inside a ``{...|...}`` / ``{n$$...}`` block, or whose own text holds such
  a block or a ``__wildcard__``, is not taken out of the prompt by the screen;
  it stays in the text for the server to expand (``handlers.parse_prompt_loras``).

The server-default mirrors below follow the rule of the constants at the top of
``handlers.py``: this package talks to the backend over HTTP only and does not
import ``api/`` -- change the canonical constants in ``api/models.py`` and these
mirrors in one move. ``tests/test_gradio_dynamic_prompts.py`` pins the tables
against the panel's own tests (``dynamicPromptsSettings.test.ts``,
``loraTags.test.ts``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

#: api/models.py DYNAMIC_PROMPTS_ENABLED_DEFAULT (the Settings checkbox's default).
DYNAMIC_PROMPTS_ENABLED_DEFAULT = False
#: api/models.py DYNAMIC_PROMPTS_LINK_SEED_DEFAULT.
DYNAMIC_PROMPTS_LINK_SEED_DEFAULT = False
#: api/models.py DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT.
DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT = True

#: The Settings controls' names, in the screen's (and the request's) order.
DYNAMIC_PROMPTS_FIELDS: tuple[str, ...] = (
    "dynamic_prompts_enabled", "dynamic_prompts_link_seed", "dynamic_prompts_write_template")


def dynamic_prompts_fields(enabled, link_seed=DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
                           write_template=DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT) -> dict:
    """The Dynamic Prompts request keys (``dynamicPromptsRequestFields``):
    ``{}`` while disabled, whatever the other two say; while enabled
    ``dynamic_prompts_enabled: True``, then ``dynamic_prompts_link_seed: True``
    only when it is on and ``dynamic_prompts_write_template: False`` only when
    it is off (the server's defaults are off / on)."""
    if not enabled:
        return {}
    out: dict = {"dynamic_prompts_enabled": True}
    if bool(link_seed) != DYNAMIC_PROMPTS_LINK_SEED_DEFAULT:
        out["dynamic_prompts_link_seed"] = bool(link_seed)
    if bool(write_template) != DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT:
        out["dynamic_prompts_write_template"] = bool(write_template)
    return out


# --------------------------------------------------------------------------- #
# The tag rule: loraTags.ts' findDynamicVariantSpans / hasWildcardToken /
# hasDynamicPromptSyntax / isDynamicLoraOccurrence, line for line.
# --------------------------------------------------------------------------- #

_ESCAPE_TARGETS = frozenset("{}|\\#_")
_WILDCARD_BOUNDARY_CHAR = re.compile(r"[A-Za-z0-9_]")
_WILDCARD_FORBIDDEN_CHAR = re.compile(r"[\r\n{}|]")
_WILDCARD_EDGE = re.compile(r"^[\s_]|[\s_]$")


def _is_escaped(text: str, index: int) -> bool:
    backslashes = 0
    i = index - 1
    while i >= 0 and text[i] == "\\":
        backslashes += 1
        i -= 1
    return backslashes % 2 == 1


def _is_variant_brace_block(text: str, start: int, end: int) -> bool:
    """Whether the ``{...}`` span ``[start, end)`` has a ``|`` or ``$$`` at its
    own top level (outside nested ``{...}`` and outside ``"..."`` string
    literals closed on the same line)."""
    depth = 0
    i = start + 1
    limit = end - 1
    while i < limit:
        ch = text[i]
        if ch == "\\" and i + 1 < limit:
            i += 2 if text[i + 1] in _ESCAPE_TARGETS else 1
            continue
        if depth == 0 and ch == '"':
            j = i + 1
            closed_at = -1
            while j < limit:
                inner = text[j]
                if inner in "\r\n":
                    break
                if inner == "\\" and j + 1 < limit:
                    j += 2
                    continue
                if inner == '"':
                    closed_at = j
                    break
                j += 1
            i = closed_at + 1 if closed_at != -1 else i + 1
            continue
        if ch == "{":
            depth += 1
            i += 1
            continue
        if ch == "}":
            if depth > 0:
                depth -= 1
            i += 1
            continue
        if depth == 0:
            if ch == "|":
                return True
            if ch == "$" and i + 1 < limit and text[i + 1] == "$":
                return True
        i += 1
    return False


def find_dynamic_variant_spans(text: str) -> list[tuple[int, int]]:
    """Every matched ``{...}`` span ``(start, end)`` that is a dynamic variant
    (a top-level ``|`` or ``$$``). Escaped braces, an unclosed ``{`` and a JSON
    object's own braces are not."""
    text = text or ""
    open_stack: list[int] = []
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2 if text[i + 1] in _ESCAPE_TARGETS else 1
            continue
        if ch == "{":
            open_stack.append(i)
        elif ch == "}" and open_stack:
            start = open_stack.pop()
            if _is_variant_brace_block(text, start, i + 1):
                spans.append((start, i + 1))
        i += 1
    return spans


def _has_wildcard_token(text: str) -> bool:
    """Whether ``text`` holds a ``__pattern__`` wildcard: no ``[A-Za-z0-9_]``
    right before the opening ``__`` or right after the closing one; the pattern
    is not empty, does not start or end with whitespace or ``_``, and holds no
    line break, ``{``, ``}``, ``|`` or ``__``."""
    i = 0
    while i < len(text) - 3:
        if text[i] == "_" and text[i + 1] == "_" and not _is_escaped(text, i):
            prev_char = text[i - 1] if i > 0 else ""
            if prev_char and _WILDCARD_BOUNDARY_CHAR.match(prev_char):
                i += 1
                continue
            j = i + 2
            closed_at = -1
            while j < len(text) - 1:
                ch = text[j]
                if _WILDCARD_FORBIDDEN_CHAR.match(ch):
                    break
                if ch == "_" and text[j + 1] == "_" and not _is_escaped(text, j):
                    pattern = text[i + 2:j]
                    next_char = text[j + 2] if j + 2 < len(text) else ""
                    valid_after = not next_char or not _WILDCARD_BOUNDARY_CHAR.match(next_char)
                    if (valid_after and pattern and not _WILDCARD_EDGE.search(pattern)
                            and "__" not in pattern):
                        return True
                    closed_at = j
                    break
                j += 1
            i = closed_at if closed_at != -1 else i + 2
            continue
        i += 1
    return False


def has_dynamic_prompt_syntax(text: str) -> bool:
    """Whether ``text`` holds at least one dynamic variant ``{...}`` block or
    one ``__wildcard__`` (``hasDynamicPromptSyntax``)."""
    text = text or ""
    return bool(find_dynamic_variant_spans(text)) or _has_wildcard_token(text)


def is_dynamic_lora_occurrence(raw: str, start: int, end: int,
                               variant_spans: Sequence[tuple[int, int]]) -> bool:
    """Whether the tag ``raw`` at ``[start, end)`` of a prompt is left for the
    server: it overlaps one of the prompt's ``variant_spans``
    (:func:`find_dynamic_variant_spans`), or its own text holds dynamic
    syntax."""
    for span_start, span_end in variant_spans:
        if span_start < end and start < span_end:
            return True
    return has_dynamic_prompt_syntax(raw)
