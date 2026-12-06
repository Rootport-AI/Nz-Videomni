"""Lightweight self-contained Dynamic Prompts parser & evaluator.

Implemented with Python standard library + existing ``pyyaml`` only (zero
additional dependencies). Supports ``adieyal/dynamicprompts``-compatible syntax:

* Wildcards ``__name__`` (``.txt``, ``.yaml``, ``.yml``, subdirectories, globs
  ``*`` / ``**`` with ``**/{pattern}`` fallback, nested expansion, on-demand
  directory scan for immediate editor save reflection).
* Inline variants ``{a|b|c}`` (empty options, nesting, ``w::`` weights,
  ``N$$`` / ``N-M$$`` / ``-M$$`` / ``N-$$`` / ``range$$sep$$`` multi-select
  without replacement, ``{N$$__wildcard__}`` single-wildcard expansion).
* Comments (full-line ``#`` removed with its newline; inline ``[ \\t]+#(?:[ \\t]|$)``
  outside JSON string literals removed up to EOL).
* Escapes (``\\{``, ``\\}``, ``\\|``, ``\\\\``, ``\\#``, ``\\_`` only).
* JSON prompt protection: ``{...}`` with no top-level ``|`` or valid ``$$``
  outside nested ``{}`` and JSON string literals preserves its outer braces
  while recursively evaluating inner dynamic expressions.
* Ancestor-stack cycle detection only (no artificial depth cap): circular
  wildcard references raise :class:`WildcardCycleError` before generation.
"""

from __future__ import annotations

import fnmatch
import logging
import math
import os
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml

logger = logging.getLogger("ltx.dynamic_prompts")

T = TypeVar("T")

_ESCAPABLE = frozenset({"{", "}", "|", "\\", "#", "_"})
_WILDCARD_EXTENSIONS = frozenset({".txt", ".yaml", ".yml"})

_WEIGHT_RE = re.compile(r"^(\d+(?:\.\d+)?)[ \t]*::(.*)$", re.DOTALL)
_BOUND_RE = re.compile(
    r"^[ \t]*(?:(\d+)[ \t]*-[ \t]*(\d+)|(\d+)[ \t]*-|-[ \t]*(\d+)|(\d+))[ \t]*\$\$"
)
_COMMENT_ONLY_LINE_RE = re.compile(r"^[ \t]*#")
_LINE_RE = re.compile(r"[^\n]*(?:\n|$)")


class WildcardCycleError(Exception):
    """Raised when wildcard expansion encounters a true ancestor cycle."""

    def __init__(self, cycle: Sequence[str]) -> None:
        self.cycle: tuple[str, ...] = tuple(cycle)
        chain = " -> ".join(self.cycle)
        super().__init__(f"Wildcard circular reference detected: {chain}")


@dataclass(frozen=True)
class WildcardOption:
    text: str
    weight: float
    collection_name: str


def _is_ident_char(ch: str) -> bool:
    """ASCII ``[A-Za-z0-9_]`` check (intentionally ASCII-only so non-ASCII
    prefixes like ``青い__sky__`` still recognise the wildcard)."""
    return (
        ("A" <= ch <= "Z")
        or ("a" <= ch <= "z")
        or ("0" <= ch <= "9")
        or ch == "_"
    )


def _match_wildcard_at(src: str, pos: int) -> tuple[str, int] | None:
    """If ``src[pos:]`` begins a valid ``__pattern__`` wildcard, return
    ``(pattern, end_pos)``; otherwise ``None``."""
    n = len(src)
    if pos + 5 > n or src[pos : pos + 2] != "__":
        return None
    if pos > 0 and _is_ident_char(src[pos - 1]):
        return None
    i = pos + 2
    while i < n:
        ch = src[i]
        if ch in "\r\n{}|":
            return None
        if ch == "_" and i + 1 < n and src[i + 1] == "_":
            end = i + 2
            if end < n and _is_ident_char(src[end]):
                return None
            pattern = src[pos + 2 : i]
            if not pattern:
                return None
            if pattern[0].isspace() or pattern[-1].isspace():
                return None
            if pattern[0] == "_" or pattern[-1] == "_":
                return None
            return pattern, end
        i += 1
    return None


def _is_link_or_junction(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        if callable(is_junction) and is_junction():
            return True
    except OSError:
        return True
    return False


def _parse_weighted_text(raw: str, *, preserve_unweighted: bool = False) -> tuple[str, float] | None:
    """Parse optional ``<float>::<text>`` prefix.

    Returns ``(text, weight)``, or ``None`` if a matched weight is non-finite.
    """
    trimmed = raw.strip()
    match = _WEIGHT_RE.match(trimmed)
    if match:
        weight = float(match.group(1))
        if not math.isfinite(weight) or weight < 0.0:
            return None
        return match.group(2).strip(), weight
    return (raw if preserve_unweighted else trimmed), 1.0


def _glob_match(name: str, pattern: str) -> bool:
    if fnmatch.fnmatch(name, pattern):
        return True
    if pattern.startswith("**/") and fnmatch.fnmatch(name, pattern[3:]):
        return True
    return False


class WildcardStore:
    """On-demand reader for ``.txt`` / ``.yaml`` / ``.yml`` wildcard files
    under ``root_dir``.

    Constructed per request when ``__`` appears in a template, so edits saved
    in external editors take effect immediately with zero cache/lock state.
    """

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self._collections: dict[str, list[WildcardOption]] = {}
        self._load_all()

    @property
    def collections(self) -> dict[str, list[WildcardOption]]:
        return self._collections

    def _load_all(self) -> None:
        if not self.root_dir.exists() or not self.root_dir.is_dir():
            return
        if _is_link_or_junction(self.root_dir):
            logger.warning("Refusing to scan symlink/junction wildcards dir: %s", self.root_dir)
            return
        try:
            root_resolved = self.root_dir.resolve()
        except OSError as exc:
            logger.warning("Could not resolve wildcards dir %s: %s", self.root_dir, exc)
            return

        files: list[tuple[str, Path]] = []
        self._collect_files(self.root_dir, root_resolved, files)
        files.sort(key=lambda item: item[0])

        for rel_posix, path in files:
            suffix = path.suffix.lower()
            if suffix == ".txt":
                self._load_txt(path, rel_posix)
            elif suffix in (".yaml", ".yml"):
                self._load_yaml(path, rel_posix)

    def _collect_files(
        self,
        directory: Path,
        root_resolved: Path,
        out: list[tuple[str, Path]],
    ) -> None:
        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name)
        except OSError as exc:
            logger.warning("Could not scan wildcards directory %s: %s", directory, exc)
            return

        for entry in entries:
            if entry.name.startswith("."):
                continue
            child = Path(entry.path)
            if _is_link_or_junction(child):
                logger.warning("Skipping symlink/junction inside wildcards dir: %s", child)
                continue
            try:
                resolved = child.resolve()
            except OSError as exc:
                logger.warning("Skipping unreadable wildcard path %s: %s", child, exc)
                continue
            if not resolved.is_relative_to(root_resolved):
                logger.warning("Skipping path escaping wildcards root: %s", child)
                continue
            if entry.is_dir(follow_symlinks=False):
                self._collect_files(child, root_resolved, out)
            elif entry.is_file(follow_symlinks=False):
                if child.suffix.lower() in _WILDCARD_EXTENSIONS:
                    rel_posix = resolved.relative_to(root_resolved).as_posix()
                    out.append((rel_posix, resolved))

    def _add_options(self, collection_name: str, options: list[WildcardOption]) -> None:
        if not options:
            return
        self._collections.setdefault(collection_name, []).extend(options)

    def _load_txt(self, path: Path, rel_posix: str) -> None:
        collection_name = Path(rel_posix).with_suffix("").as_posix()
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.warning("Failed to read wildcard file %s: %s", path, exc)
            return

        options: list[WildcardOption] = []
        for raw_line in content.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parsed = _parse_weighted_text(stripped)
            if parsed is None:
                logger.warning(
                    "Skipping wildcard entry with invalid weight in %s: %r",
                    rel_posix,
                    stripped,
                )
                continue
            text, weight = parsed
            options.append(WildcardOption(text=text, weight=weight, collection_name=collection_name))
        self._add_options(collection_name, options)

    def _load_yaml(self, path: Path, rel_posix: str) -> None:
        try:
            raw_text = path.read_text(encoding="utf-8", errors="replace")
            data = yaml.safe_load(raw_text)
        except (OSError, yaml.YAMLError) as exc:
            logger.warning("Failed to load YAML wildcard file %s: %s", rel_posix, exc)
            return

        if data is None:
            return
        if isinstance(data, list):
            collection_name = Path(rel_posix).with_suffix("").as_posix()
            self._load_yaml_list(collection_name, data, rel_posix)
        elif isinstance(data, dict):
            self._load_yaml_dict("", data, rel_posix)
        else:
            logger.warning(
                "Skipping YAML wildcard file %s with unsupported root type %s",
                rel_posix,
                type(data).__name__,
            )

    def _load_yaml_dict(self, prefix: str, node: dict[Any, Any], rel_posix: str) -> None:
        for key, value in node.items():
            if not isinstance(key, str):
                logger.warning(
                    "Skipping non-string YAML key %r in %s",
                    key,
                    rel_posix,
                )
                continue
            seg = key.strip("/")
            if not seg:
                continue
            child_name = f"{prefix}/{seg}" if prefix else seg
            if value is None:
                continue
            if isinstance(value, dict):
                self._load_yaml_dict(child_name, value, rel_posix)
            elif isinstance(value, list):
                self._load_yaml_list(child_name, value, rel_posix)
            elif isinstance(value, str):
                self._load_yaml_list(child_name, [value], rel_posix)
            else:
                logger.warning(
                    "Skipping unsupported YAML value type %s for key '%s' in %s",
                    type(value).__name__,
                    child_name,
                    rel_posix,
                )

    def _load_yaml_list(self, collection_name: str, items: list[Any], rel_posix: str) -> None:
        options: list[WildcardOption] = []
        for elem in items:
            if isinstance(elem, str):
                parsed = _parse_weighted_text(elem, preserve_unweighted=True)
                if parsed is None:
                    logger.warning(
                        "Skipping YAML wildcard entry with invalid weight in %s (%s): %r",
                        rel_posix,
                        collection_name,
                        elem,
                    )
                    continue
                text, weight = parsed
                options.append(
                    WildcardOption(text=text, weight=weight, collection_name=collection_name)
                )
            elif isinstance(elem, dict):
                if "text" in elem:
                    raw_text = elem["text"]
                elif "content" in elem:
                    raw_text = elem["content"]
                else:
                    logger.warning(
                        "Skipping YAML wildcard mapping without 'text'/'content' in %s (%s)",
                        rel_posix,
                        collection_name,
                    )
                    continue
                if not isinstance(raw_text, str):
                    logger.warning(
                        "Skipping YAML wildcard mapping with non-string text in %s (%s): %r",
                        rel_posix,
                        collection_name,
                        raw_text,
                    )
                    continue
                raw_weight = elem.get("weight", 1.0)
                if raw_weight is None:
                    weight = 1.0
                elif isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
                    logger.warning(
                        "Skipping YAML wildcard entry with invalid weight type %s in %s (%s)",
                        type(raw_weight).__name__,
                        rel_posix,
                        collection_name,
                    )
                    continue
                else:
                    weight = float(raw_weight)
                    if not math.isfinite(weight) or weight < 0.0:
                        logger.warning(
                            "Skipping YAML wildcard entry with invalid weight %r in %s (%s)",
                            raw_weight,
                            rel_posix,
                            collection_name,
                        )
                        continue
                options.append(
                    WildcardOption(text=raw_text, weight=weight, collection_name=collection_name)
                )
            else:
                logger.warning(
                    "Skipping YAML wildcard element of unsupported type %s in %s (%s)",
                    type(elem).__name__,
                    rel_posix,
                    collection_name,
                )
        self._add_options(collection_name, options)

    def resolve(self, pattern: str) -> list[WildcardOption]:
        """Resolve a wildcard pattern (with ``fnmatch`` and ``**/{pattern}``
        fallback). Returns an empty list and logs a warning if unmatched."""
        normalized = re.sub(r"/+", "/", pattern.replace("\\", "/")).strip("/")
        if not normalized or ".." in normalized:
            logger.warning("Wildcard pattern rejected or empty: __%s__", pattern)
            return []

        names = sorted(self._collections.keys())
        matched = [name for name in names if _glob_match(name, normalized)]
        if not matched and not normalized.startswith("**"):
            fallback = f"**/{normalized}"
            matched = [name for name in names if _glob_match(name, fallback)]

        if not matched:
            logger.warning("Wildcard not found: __%s__", pattern)
            return []

        result: list[WildcardOption] = []
        for name in matched:
            result.extend(self._collections[name])
        return result


def choose_without_replacement(
    items: Sequence[T],
    weights: Sequence[float],
    k: int,
    rng: random.Random,
) -> list[T]:
    """Weighted random selection without replacement.

    Excludes candidates with non-positive/invalid weight from the sampling
    population. If all candidates have weight ``<= 0``, logs a warning and
    falls back to uniform sampling (never raises on zero total weight).
    """
    if k <= 0 or not items:
        return []

    positive = [
        (item, float(w))
        for item, w in zip(items, weights)
        if isinstance(w, (int, float))
        and not isinstance(w, bool)
        and math.isfinite(w)
        and w > 0.0
    ]
    if not positive:
        logger.warning(
            "All %d dynamic-prompt candidates have non-positive weight; "
            "falling back to uniform selection",
            len(items),
        )
        return rng.sample(list(items), min(k, len(items)))

    pool_items = [item for item, _ in positive]
    pool_weights = [w for _, w in positive]
    count = min(k, len(pool_items))
    chosen: list[T] = []
    for _ in range(count):
        total = sum(pool_weights)
        if not math.isfinite(total) or total <= 0.0:
            idx = rng.randrange(len(pool_items))
        else:
            threshold = rng.random() * total
            acc = 0.0
            idx = len(pool_items) - 1
            for i, w in enumerate(pool_weights):
                acc += w
                if threshold < acc:
                    idx = i
                    break
        chosen.append(pool_items.pop(idx))
        pool_weights.pop(idx)
    return chosen


def _try_skip_json_string(src: str, pos: int, limit: int) -> int:
    """If ``src[pos] == '"'`` opens a single-line JSON-like string literal,
    return the index of its closing ``'"'``; otherwise ``-1``.

    Skips quotes immediately following an alphanumeric character (e.g. ``12"``)
    so English inch marks do not swallow subsequent variant delimiters.
    """
    if pos > 0 and src[pos - 1].isalnum():
        return -1
    j = pos + 1
    while j < limit:
        ch = src[j]
        if ch in "\r\n":
            return -1
        if ch == "\\":
            j += 2
            continue
        if ch == '"':
            return j
        j += 1
    return -1


def _strip_inline_comment(body: str) -> str:
    """Remove an unescaped ``[ \\t]+#(?:[ \\t]|$)`` inline comment outside
    single-line JSON string literals."""
    n = len(body)
    i = 0
    ws_start: int | None = None
    while i < n:
        ch = body[i]
        if ch == "\\" and i + 1 < n and body[i + 1] in ("\\", "#", '"'):
            ws_start = None
            i += 2
            continue
        if ch == '"':
            close_q = _try_skip_json_string(body, i, n)
            ws_start = None
            if close_q != -1:
                i = close_q + 1
                continue
            i += 1
            continue
        if ch in (" ", "\t"):
            if ws_start is None:
                ws_start = i
            i += 1
            continue
        if ch == "#" and ws_start is not None and (i + 1 == n or body[i + 1] in (" ", "\t")):
            return body[:ws_start]
        ws_start = None
        i += 1
    return body


def _split_lines_keepends(text: str) -> list[tuple[str, str]]:
    lines: list[tuple[str, str]] = []
    for match in _LINE_RE.finditer(text):
        seg = match.group(0)
        if not seg:
            continue
        if seg.endswith("\r\n"):
            lines.append((seg[:-2], "\r\n"))
        elif seg.endswith("\n"):
            lines.append((seg[:-1], "\n"))
        else:
            lines.append((seg, ""))
    return lines


def strip_comments(text: str) -> str:
    """Strip ``#`` comments from a dynamic prompt template.

    * Comment-only lines (``^[ \\t]*#``) are removed together with their line
      break so no blank lines are injected.
    * Inline comments (``[ \\t]+#(?:[ \\t]|$)``) outside JSON string literals
      and not escaped as ``\\#`` are removed up to end-of-line, preserving the
      line break.
    """
    if "#" not in text:
        return text

    out: list[tuple[str, str]] = []
    for body, eol in _split_lines_keepends(text):
        if _COMMENT_ONLY_LINE_RE.match(body):
            if eol == "" and out:
                prev_body, _prev_eol = out[-1]
                out[-1] = (prev_body, "")
            continue
        out.append((_strip_inline_comment(body), eol))
    return "".join(body + eol for body, eol in out)


def _find_matching_brace(src: str, open_pos: int) -> int:
    depth = 1
    n = len(src)
    i = open_pos + 1
    while i < n:
        ch = src[i]
        if ch == "\\" and i + 1 < n and src[i + 1] in _ESCAPABLE:
            i += 2
            continue
        if ch == '"':
            close_q = _try_skip_json_string(src, i, n)
            if close_q != -1:
                i = close_q + 1
                continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _find_top_level_dd(text: str, start: int = 0) -> int:
    depth = 0
    n = len(text)
    i = start
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in _ESCAPABLE:
            i += 2
            continue
        if depth == 0 and ch == '"':
            close_q = _try_skip_json_string(text, i, n)
            if close_q != -1:
                i = close_q + 1
                continue
        if ch == "{":
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
        elif depth == 0 and text[i : i + 2] == "$$":
            return i
        i += 1
    return -1


def _split_top_level_pipes(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    n = len(text)
    seg_start = 0
    i = 0
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in _ESCAPABLE:
            i += 2
            continue
        if depth == 0 and ch == '"':
            close_q = _try_skip_json_string(text, i, n)
            if close_q != -1:
                i = close_q + 1
                continue
        if ch == "{":
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
        elif depth == 0 and ch == "|":
            parts.append(text[seg_start:i])
            seg_start = i + 1
        i += 1
    parts.append(text[seg_start:])
    return parts


def _unescape_text(text: str) -> str:
    if "\\" not in text:
        return text
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] == "\\" and i + 1 < n and text[i + 1] in _ESCAPABLE:
            out.append(text[i + 1])
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _check_cycle(collection_name: str, active_stack: tuple[str, ...]) -> None:
    if collection_name in active_stack:
        idx = active_stack.index(collection_name)
        raise WildcardCycleError(active_stack[idx:] + (collection_name,))


def _pick_count(lo: int, hi: int | None, pool_size: int, rng: random.Random) -> int:
    if pool_size <= 0:
        return 0
    actual_hi = pool_size if hi is None else min(hi, pool_size)
    actual_lo = min(lo, actual_hi)
    if actual_hi <= 0:
        return 0
    return rng.randint(actual_lo, actual_hi)


def _eval_brace_block(
    inner: str,
    *,
    get_store: Callable[[], WildcardStore | None],
    rng: random.Random,
    active_stack: tuple[str, ...],
) -> str:
    bound_match = _BOUND_RE.match(inner)
    has_bound = bound_match is not None

    if bound_match is not None:
        g1, g2, g3, g4, g5 = bound_match.groups()
        if g1 is not None and g2 is not None:
            lo, hi = int(g1), int(g2)
            if lo > hi:
                lo, hi = hi, lo
        elif g3 is not None:
            lo, hi = int(g3), None
        elif g4 is not None:
            hi = int(g4)
            lo = min(1, hi)
        else:
            lo = hi = int(g5)

        rest_start = bound_match.end()
        second_dd = _find_top_level_dd(inner, rest_start)
        if second_dd != -1:
            separator = _unescape_text(inner[rest_start:second_dd])
            options_str = inner[second_dd + 2 :]
        else:
            separator = ","
            options_str = inner[rest_start:]
        raw_options = _split_top_level_pipes(options_str)
    else:
        raw_options = _split_top_level_pipes(inner)
        if len(raw_options) == 1:
            # No valid bound_expr and no top-level '|' outside nested {} and
            # JSON string literals -> preserve outer braces (JSON protection).
            return "{" + _eval(inner, get_store=get_store, rng=rng, active_stack=active_stack) + "}"
        lo = 1
        hi = 1
        separator = ","

    # Special case: {N$$__wildcard__} (single option that is purely a wildcard)
    # expands the wildcard's candidate pool directly for N-without-replacement,
    # propagating collection_name into active_stack for cycle detection.
    if has_bound and len(raw_options) == 1:
        single_raw = raw_options[0].strip()
        wc = _match_wildcard_at(single_raw, 0)
        if wc is not None and wc[1] == len(single_raw):
            pattern = wc[0]
            store = get_store()
            if store is None:
                logger.warning("Wildcard not found (no wildcards_dir): __%s__", pattern)
                candidates = []
            else:
                candidates = store.resolve(pattern)
            if candidates:
                pos_count = sum(
                    1
                    for c in candidates
                    if math.isfinite(c.weight) and c.weight > 0.0
                )
                pool_size = pos_count if pos_count > 0 else len(candidates)
                k = _pick_count(lo, hi, pool_size, rng)
                chosen = choose_without_replacement(
                    candidates, [c.weight for c in candidates], k, rng
                )
                rendered: list[str] = []
                for opt in chosen:
                    _check_cycle(opt.collection_name, active_stack)
                    rendered.append(
                        _eval(
                            opt.text,
                            get_store=get_store,
                            rng=rng,
                            active_stack=active_stack + (opt.collection_name,),
                        )
                    )
                return separator.join(rendered)
            # Unmatched wildcard -> literal __pattern__ as single candidate
            k = _pick_count(lo, hi, 1, rng)
            return f"__{pattern}__" if k > 0 else ""

    parsed_opts: list[tuple[str, float]] = []
    for raw_opt in raw_options:
        trimmed = raw_opt.strip()
        parsed = _parse_weighted_text(trimmed)
        if parsed is None:
            parsed_opts.append((trimmed, 1.0))
        else:
            parsed_opts.append(parsed)

    pos_count = sum(1 for _, w in parsed_opts if math.isfinite(w) and w > 0.0)
    pool_size = pos_count if pos_count > 0 else len(parsed_opts)
    k = _pick_count(lo, hi, pool_size, rng)
    chosen_texts = choose_without_replacement(
        [text for text, _ in parsed_opts],
        [weight for _, weight in parsed_opts],
        k,
        rng,
    )
    return separator.join(
        _eval(text, get_store=get_store, rng=rng, active_stack=active_stack)
        for text in chosen_texts
    )


def _eval(
    src: str,
    *,
    get_store: Callable[[], WildcardStore | None],
    rng: random.Random,
    active_stack: tuple[str, ...],
) -> str:
    out: list[str] = []
    n = len(src)
    pos = 0
    while pos < n:
        ch = src[pos]
        if ch == "\\":
            if pos + 1 < n and src[pos + 1] in _ESCAPABLE:
                out.append(src[pos + 1])
                pos += 2
            else:
                out.append("\\")
                pos += 1
            continue

        if ch == "{":
            close_pos = _find_matching_brace(src, pos)
            if close_pos == -1:
                out.append("{")
                pos += 1
                continue
            out.append(
                _eval_brace_block(
                    src[pos + 1 : close_pos],
                    get_store=get_store,
                    rng=rng,
                    active_stack=active_stack,
                )
            )
            pos = close_pos + 1
            continue

        if ch == "_" and pos + 1 < n and src[pos + 1] == "_":
            wc = _match_wildcard_at(src, pos)
            if wc is not None:
                pattern, end_pos = wc
                store = get_store()
                if store is None:
                    logger.warning("Wildcard not found (no wildcards_dir): __%s__", pattern)
                    candidates = []
                else:
                    candidates = store.resolve(pattern)
                if not candidates:
                    out.append(src[pos:end_pos])
                else:
                    chosen = choose_without_replacement(
                        candidates, [c.weight for c in candidates], 1, rng
                    )
                    opt = chosen[0]
                    _check_cycle(opt.collection_name, active_stack)
                    out.append(
                        _eval(
                            opt.text,
                            get_store=get_store,
                            rng=rng,
                            active_stack=active_stack + (opt.collection_name,),
                        )
                    )
                pos = end_pos
                continue

        out.append(ch)
        pos += 1
    return "".join(out)


class LazyWildcardStore:
    """Request-scoped lazy holder so multiple prompts in one request share at
    most one directory scan and perform zero I/O when no ``__`` appears."""

    def __init__(self, root_dir: Path | None) -> None:
        self._root_dir = root_dir
        self._loaded = False
        self._store: WildcardStore | None = None

    def get(self) -> WildcardStore | None:
        if not self._loaded:
            self._loaded = True
            if self._root_dir is not None:
                self._store = WildcardStore(self._root_dir)
        return self._store


def expand_dynamic_prompt(
    template: str,
    *,
    wildcards_dir: Path | None = None,
    store: WildcardStore | None = None,
    lazy_store: LazyWildcardStore | None = None,
    rng: random.Random | None = None,
) -> str:
    """Expand Dynamic Prompts syntax in ``template``.

    When ``store`` / ``lazy_store`` are omitted, ``wildcards_dir`` is scanned
    on demand only if a wildcard expression is actually evaluated.
    """
    if not template:
        return template
    cleaned = strip_comments(template)
    if not cleaned:
        return cleaned

    effective_rng = rng if rng is not None else random.Random()

    if store is not None:
        get_store: Callable[[], WildcardStore | None] = lambda: store
    elif lazy_store is not None:
        get_store = lazy_store.get
    else:
        holder = LazyWildcardStore(wildcards_dir)
        get_store = holder.get

    return _eval(cleaned, get_store=get_store, rng=effective_rng, active_stack=())
