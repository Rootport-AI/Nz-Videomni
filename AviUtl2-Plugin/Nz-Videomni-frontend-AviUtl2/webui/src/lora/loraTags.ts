import type { LoraSpec } from "../api/types";

export type { LoraSpec };

/**
 * Prompt `<lora:name:strength>` tag parsing/formatting (Docs/API_REFERENCE.md
 * §5.3 `LoraSpec`: "既存UIはプロンプト内 `<lora:名前:強さ>` トークンをパース
 * して `loras` 配列に変換…この記法はフロント側の慣習であり、API自体は
 * `loras` 配列で受ける").
 *
 * The prompt string is the *single source of truth* for STYLE LoRAs —
 * `LoraChips` (`lora/LoraChips.tsx`) and the Library's style-card click
 * (`modes/inventory/InventoryScreen.tsx`) never hold separate chip state; they
 * read tags out of the current prompt and write a new prompt string back.
 * `useGenerationForm.toGenerateRequest` (`modes/single/useGenerationForm.ts`)
 * calls `parseLoraPrompt` at submission time to split the prompt into the
 * body the backend actually renders (`strippedPrompt`) and the `loras[]`
 * array (Docs/API_REFERENCE.md §5.1) — the API itself never sees tag syntax.
 *
 * IC-LoRA UI redesign (2026-07-17, 第5波): the CONTROL LoRA (the one
 * conditioning off a reference video) is deliberately NOT part of this tag
 * channel any more — it's a state-owned single selection (`lora/controlLoras.ts`'s
 * `ControlLoraSelection`, owned by `shell/AppShell.tsx`) merged into `loras[]`
 * at submission time via `combineLoras`. A hand-typed control tag is treated
 * as a one-shot input to migrate INTO that state (see `AppShell`'s
 * auto-migration effect and {@link stripLoraTagsByName} below), not a
 * standing alternate representation of it.
 */

export interface ParsedLoraTag extends LoraSpec {
  /** Exact substring matched, e.g. `"<lora:Foo:1.5>"` — identifies this
   * specific occurrence for replace/remove (two tags can share the same
   * `name`+`strength` and thus the same `raw` text; `index` disambiguates). */
  raw: string;
  /** Index into the prompt string passed to `parseLoraPrompt` where `raw`
   * starts. */
  index: number;
  /** False when `name` contains `/`, `\`, or `..` (Docs/API_REFERENCE.md
   * §5.3: "`/`・`\`・`..` を含む名前は拒否"). An invalid tag is left
   * untouched in the prompt body: it's never stripped, never becomes a
   * `loras[]` entry, and never renders as a chip. */
  valid: boolean;
}

export interface ParsedLoraPrompt {
  /** `prompt` with every *valid* tag removed via local minimal whitespace
   * cleanup (Policy β: only the boundary around each removed tag is tidied,
   * leaving unrelated spaces, tabs, blank lines, and indentation intact).
   * Strictly `=== prompt` (same string) when no valid tag was removed. */
  strippedPrompt: string;
  /** Valid tags only, ready to hand to `GenerateRequest.loras`. */
  loras: LoraSpec[];
  /** Every tag found, valid or not — `LoraChips` renders only the valid
   * ones (`tags.filter(t => t.valid)`). */
  tags: ParsedLoraTag[];
}

export interface ParseLoraOptions {
  /** When `true` (Dynamic Prompts enabled), skip `<lora:...>` tags inside a
   * dynamic variant `{...}` block or whose raw text contains dynamic variant
   * `{...}` or wildcard `__pattern__` syntax so they stay intact for backend
   * expansion. */
  skipDynamicVariants?: boolean | undefined;
}

export const LORA_STRENGTH_MIN = 0.05;
export const LORA_STRENGTH_MAX = 2.0;
export const LORA_STRENGTH_STEP = 0.1;
export const LORA_STRENGTH_DEFAULT = 1.0;

/** Audio-side strength range (Docs/API_REFERENCE.md §5.3 `LoraSpec.audio_strength`).
 * Unlike {@link LORA_STRENGTH_MIN}, `0` IS a valid floor here — it means
 * "apply no audio-side weight at all" (skip the audio-side LoRA delta),
 * distinct from the field being omitted (which means "follow the video-side
 * `strength`"). `clampLoraStrength`'s 0.05 floor must never be reused for
 * this axis. */
export const LORA_AUDIO_STRENGTH_MIN = 0.0;
export const LORA_AUDIO_STRENGTH_MAX = 2.0;
export const LORA_AUDIO_STRENGTH_DEFAULT = 1.0;

/** Matches `<lora:name>`, `<lora:name:strength>`, or
 * `<lora:name:strength:audioStrength>`, case-insensitively. `name` stops at
 * the first `:` or `>`; `strength` (2nd group) also stops at the next `:` or
 * `>` now that a 3rd group can follow it; `audioStrength` (3rd group), when
 * present, is whatever text follows up to `>`. Both strength segments are
 * validated/clamped in `normalizeStrength`/`normalizeAudioStrength`, not by
 * the regex — an unparseable 3rd group (e.g. `<lora:A:1.0:junk>`) still
 * matches the tag as a whole, it just yields no `audio_strength` (see
 * {@link normalizeAudioStrength}). */
const LORA_TAG_RE = /<lora:([^:>]+)(?::([^:>]*))?(?::([^>]*))?>/gi;

/** Docs/API_REFERENCE.md §5.3: names containing a path separator or `..`
 * are rejected — the WebUI never lets a tag reach the backend as a path. */
const INVALID_NAME_RE = /[\\/]|\.\./;

export function clampLoraStrength(value: number): number {
  return Math.min(LORA_STRENGTH_MAX, Math.max(LORA_STRENGTH_MIN, value));
}

/** Clamps an audio-side strength to `[0.0, 2.0]` — NOT `clampLoraStrength`'s
 * 0.05 floor, since `0` is a valid, distinct audio-side value (mute). */
export function clampLoraAudioStrength(value: number): number {
  return Math.min(LORA_AUDIO_STRENGTH_MAX, Math.max(LORA_AUDIO_STRENGTH_MIN, value));
}

export function isValidLoraName(name: string): boolean {
  return name.length > 0 && !INVALID_NAME_RE.test(name);
}

/** Formats a strength value back into tag text: one decimal place for the
 * common case (default 1.0, ±0.1 chip steps), two only when that would lose
 * precision — reachable only at the 0.05 clamp floor. */
export function formatLoraStrength(value: number): string {
  const rounded = Math.round(value * 100) / 100;
  const oneDecimal = Math.round(rounded * 10) / 10;
  return Math.abs(rounded - oneDecimal) < 1e-9 ? rounded.toFixed(1) : rounded.toFixed(2);
}

function normalizeStrength(raw: string | undefined): number {
  if (raw === undefined || raw.trim() === "") return LORA_STRENGTH_DEFAULT;
  const parsed = Number(raw);
  return clampLoraStrength(Number.isFinite(parsed) ? parsed : LORA_STRENGTH_DEFAULT);
}

/** Normalizes the tag's optional 3rd (audio-strength) segment. Unlike
 * {@link normalizeStrength}, an absent/blank/unparseable segment yields
 * `undefined` — NOT a default value — so the resulting `LoraSpec` simply
 * omits `audio_strength` (follows the video-side strength) rather than
 * pinning it to some fallback number. A present-but-unparseable segment
 * (e.g. `<lora:A:1.0:junk>`) is treated the same as absent: the tag as a
 * whole still matches and strips, it just carries no audio strength. */
function normalizeAudioStrength(raw: string | undefined): number | undefined {
  if (raw === undefined || raw.trim() === "") return undefined;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) return undefined;
  return clampLoraAudioStrength(parsed);
}

interface TextRange {
  start: number;
  end: number;
}

const DYNAMIC_ESCAPE_TARGETS = new Set(["{", "}", "|", "\\", "#", "_"]);
const WILDCARD_BOUNDARY_CHAR_RE = /[A-Za-z0-9_]/;
const WILDCARD_FORBIDDEN_CHAR_RE = /[\r\n{}|]/;

function isEscaped(text: string, index: number): boolean {
  let backslashes = 0;
  for (let i = index - 1; i >= 0 && text[i] === "\\"; i -= 1) {
    backslashes += 1;
  }
  return backslashes % 2 === 1;
}

/** Checks whether a matched `{...}` span `[start, end)` has at least one `|`
 * or `$$` at its own top level (outside nested `{...}` and outside JSON-like
 * `"..."` string literals), matching backend `services/dynamic_prompts.py`. */
function isVariantBraceBlock(text: string, start: number, end: number): boolean {
  let depth = 0;
  let i = start + 1;
  const limit = end - 1;

  while (i < limit) {
    const ch = text[i]!;
    if (ch === "\\" && i + 1 < limit) {
      const next = text[i + 1]!;
      if (DYNAMIC_ESCAPE_TARGETS.has(next)) {
        i += 2;
        continue;
      }
      i += 1;
      continue;
    }

    if (depth === 0 && ch === '"') {
      // Skip JSON-like string literal if closed on the same line before `limit`.
      let j = i + 1;
      let closedAt = -1;
      while (j < limit) {
        const inner = text[j]!;
        if (inner === "\r" || inner === "\n") break;
        if (inner === "\\" && j + 1 < limit) {
          j += 2;
          continue;
        }
        if (inner === '"') {
          closedAt = j;
          break;
        }
        j += 1;
      }
      if (closedAt !== -1) {
        i = closedAt + 1;
        continue;
      }
      i += 1;
      continue;
    }

    if (ch === "{") {
      depth += 1;
      i += 1;
      continue;
    }
    if (ch === "}") {
      if (depth > 0) depth -= 1;
      i += 1;
      continue;
    }

    if (depth === 0) {
      if (ch === "|") return true;
      if (ch === "$" && i + 1 < limit && text[i + 1] === "$") return true;
    }

    i += 1;
  }

  return false;
}

/** Finds every matched `{...}` span that represents a dynamic variant
 * (top-level `|` or `$$` outside nested `{...}` and `"..."`). Unclosed `{` and
 * pure JSON object wrappers are ignored. */
function findDynamicVariantSpans(text: string): TextRange[] {
  const openStack: number[] = [];
  const variantSpans: TextRange[] = [];

  let i = 0;
  while (i < text.length) {
    const ch = text[i]!;
    if (ch === "\\" && i + 1 < text.length) {
      const next = text[i + 1]!;
      if (DYNAMIC_ESCAPE_TARGETS.has(next)) {
        i += 2;
        continue;
      }
      i += 1;
      continue;
    }
    if (ch === "{") {
      openStack.push(i);
    } else if (ch === "}" && openStack.length > 0) {
      const start = openStack.pop()!;
      const end = i + 1;
      if (isVariantBraceBlock(text, start, end)) {
        variantSpans.push({ start, end });
      }
    }
    i += 1;
  }

  return variantSpans;
}

/** Checks whether `text` contains at least one wildcard `__pattern__` under the
 * backend-shared non-`[A-Za-z0-9_]` boundary rule:
 * - char before opening `__` (if any) is not `[A-Za-z0-9_]`
 * - char after closing `__` (if any) is not `[A-Za-z0-9_]`
 * - `pattern` is non-empty, does not start/end with whitespace or `_`, and does
 *   not contain `\r`, `\n`, `{`, `}`, `|`, or `__`. */
function hasWildcardToken(text: string): boolean {
  let i = 0;
  while (i < text.length - 3) {
    if (text[i] === "_" && text[i + 1] === "_" && !isEscaped(text, i)) {
      const prevChar = i > 0 ? text[i - 1]! : "";
      if (prevChar !== "" && WILDCARD_BOUNDARY_CHAR_RE.test(prevChar)) {
        i += 1;
        continue;
      }

      let j = i + 2;
      let closedAt = -1;
      while (j < text.length - 1) {
        const ch = text[j]!;
        if (WILDCARD_FORBIDDEN_CHAR_RE.test(ch)) {
          break;
        }
        if (ch === "_" && text[j + 1] === "_" && !isEscaped(text, j)) {
          const pattern = text.slice(i + 2, j);
          const nextChar = j + 2 < text.length ? text[j + 2]! : "";
          const validAfter = nextChar === "" || !WILDCARD_BOUNDARY_CHAR_RE.test(nextChar);
          if (
            validAfter &&
            pattern.length > 0 &&
            !/^[\s_]|[\s_]$/.test(pattern) &&
            !pattern.includes("__")
          ) {
            return true;
          }
          closedAt = j;
          break;
        }
        j += 1;
      }

      i = closedAt !== -1 ? closedAt : i + 2;
      continue;
    }
    i += 1;
  }
  return false;
}

/** Returns `true` when `prompt` contains at least one dynamic variant `{...}`
 * block or valid wildcard `__pattern__` token (shared with C1 reference-video
 * gate relaxation and `skipDynamicVariants` LoRA tag protection). */
export function hasDynamicPromptSyntax(prompt: string): boolean {
  return findDynamicVariantSpans(prompt).length > 0 || hasWildcardToken(prompt);
}

function isDynamicLoraOccurrence(
  raw: string,
  start: number,
  end: number,
  variantSpans: readonly TextRange[],
): boolean {
  for (const span of variantSpans) {
    if (span.start < end && start < span.end) return true;
  }
  return hasDynamicPromptSyntax(raw);
}

/** Policy β local minimal removal: removes `ranges` in descending order while
 * recomputing line boundaries from the latest updated string `s` at each step.
 * - Standalone tag line (`[ \t]*<lora:...>[ \t]*`): removes the line plus one
 *   adjacent newline (`\r\n` / `\n`), leaving surrounding blank lines intact.
 * - Inline tag: adjusts at most one adjacent ASCII space while preserving
 *   leading space/tab indentation and unrelated whitespace elsewhere. */
function removeRangesLocally(prompt: string, ranges: readonly TextRange[]): string {
  if (ranges.length === 0) return prompt;
  const sorted = [...ranges].sort((a, b) => b.start - a.start);
  let s = prompt;

  for (const { start, end } of sorted) {
    const prevLf = start > 0 ? s.lastIndexOf("\n", start - 1) : -1;
    const lineStart = prevLf === -1 ? 0 : prevLf + 1;

    let lineEnd = end;
    while (lineEnd < s.length && s[lineEnd] !== "\r" && s[lineEnd] !== "\n") {
      lineEnd += 1;
    }

    const beforeOnLine = s.slice(lineStart, start);
    const afterOnLine = s.slice(end, lineEnd);
    const beforeIsIndentOnly = /^[ \t]*$/.test(beforeOnLine);
    const afterIsSpaceOnly = /^[ \t]*$/.test(afterOnLine);

    if (beforeIsIndentOnly && afterIsSpaceOnly) {
      if (lineEnd < s.length) {
        const newlineEnd =
          s[lineEnd] === "\r" && s[lineEnd + 1] === "\n" ? lineEnd + 2 : lineEnd + 1;
        s = s.slice(0, lineStart) + s.slice(newlineEnd);
      } else if (lineStart > 0) {
        const prevNewlineStart =
          lineStart >= 2 && s[lineStart - 2] === "\r" && s[lineStart - 1] === "\n"
            ? lineStart - 2
            : lineStart - 1;
        s = s.slice(0, prevNewlineStart);
      } else {
        s = "";
      }
      continue;
    }

    const beforeChar = start > 0 ? s[start - 1]! : "";
    const afterChar = end < s.length ? s[end]! : "";

    if (beforeChar === " " && afterChar === " ") {
      s = s.slice(0, start) + s.slice(end + 1);
    } else if (afterChar === " " && beforeIsIndentOnly) {
      s = s.slice(0, start) + s.slice(end + 1);
    } else if (beforeChar === " " && !beforeIsIndentOnly) {
      s = s.slice(0, start - 1) + s.slice(end);
    } else {
      s = s.slice(0, start) + s.slice(end);
    }
  }

  return s;
}

/** Parses every `<lora:...>` occurrence out of `prompt`. See
 * `ParsedLoraPrompt` for the three views this returns. */
export function parseLoraPrompt(prompt: string, options?: ParseLoraOptions): ParsedLoraPrompt {
  const skipDynamic = Boolean(options?.skipDynamicVariants);
  const variantSpans = skipDynamic ? findDynamicVariantSpans(prompt) : [];
  const loras: LoraSpec[] = [];
  const tags: ParsedLoraTag[] = [];
  const rangesToRemove: TextRange[] = [];

  LORA_TAG_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = LORA_TAG_RE.exec(prompt)) !== null) {
    const full = match[0];
    const offset = match.index;
    const end = offset + full.length;
    if (skipDynamic && isDynamicLoraOccurrence(full, offset, end, variantSpans)) {
      continue;
    }

    const rawName = match[1] ?? "";
    const rawStrength = match[2];
    const rawAudio = match[3];
    const name = rawName.trim();
    const strength = normalizeStrength(rawStrength);
    const audioStrength = normalizeAudioStrength(rawAudio);
    const valid = isValidLoraName(name);
    tags.push({
      name,
      strength,
      ...(audioStrength !== undefined ? { audio_strength: audioStrength } : {}),
      raw: full,
      index: offset,
      valid,
    });
    if (!valid) continue;
    rangesToRemove.push({ start: offset, end });
    loras.push({ name, strength, ...(audioStrength !== undefined ? { audio_strength: audioStrength } : {}) });
  }

  return {
    strippedPrompt: rangesToRemove.length > 0 ? removeRangesLocally(prompt, rangesToRemove) : prompt,
    loras,
    tags,
  };
}

/** Formats a tag's text: `<lora:name:strength>` when `audioStrength` is
 * `undefined` (video-only — the tag's original 2-argument shape), or
 * `<lora:name:strength:audioStrength>` when it's a number. The video-side
 * strength is ALWAYS written out explicitly whenever an audio strength is
 * present — this never produces `<lora:name::audio>` (an empty 2nd
 * position), which Gradio's own tag parser does not accept (asymmetric by
 * design, Docs/API_REFERENCE.md §5.3). The single formatting choke point for
 * every tag-writing call site (`appendLoraTag`/`setLoraTagStrength`/
 * `setLoraTagAudioStrength`), so none of them can accidentally drop a 3rd
 * argument a caller already set. */
export function formatLoraTag(name: string, strength: number, audioStrength?: number): string {
  const strengthText = formatLoraStrength(strength);
  if (audioStrength === undefined) return `<lora:${name}:${strengthText}>`;
  return `<lora:${name}:${strengthText}:${formatLoraStrength(audioStrength)}>`;
}

/** Appends `<lora:name:1.0:1.0>` to `prompt` (Library style-card click)
 * unless a valid tag for that exact name is already present. The 3-argument
 * default (owner decision: "カードクリック挿入は3引数") surfaces the
 * audio-strength slot from the very first insertion so users notice the
 * feature exists; audio `1.0` is numerically identical to the video-follow
 * default, so this doesn't change the generated output on its own. Returns
 * `prompt` unchanged (same string) when it's a no-op, so callers can test
 * `result === prompt` to decide whether to show an "added" toast. */
export function appendLoraTag(prompt: string, name: string): string {
  const { loras } = parseLoraPrompt(prompt);
  if (loras.some((l) => l.name === name)) return prompt;
  const tag = formatLoraTag(name, LORA_STRENGTH_DEFAULT, LORA_AUDIO_STRENGTH_DEFAULT);
  if (prompt.length === 0) return tag;
  const separator = /\s$/.test(prompt) ? "" : " ";
  return `${prompt}${separator}${tag}`;
}

/** Rewrites one specific tag occurrence (matched by its exact
 * `index`/`raw`, as returned in `ParsedLoraPrompt.tags`) to a new strength —
 * a chip's −/+ buttons. Routed through {@link formatLoraTag} with the tag's
 * OWN `audio_strength` passed straight through, so adjusting the video-side
 * strength never silently drops an existing 3rd argument. */
export function setLoraTagStrength(prompt: string, tag: ParsedLoraTag, newStrength: number): string {
  const strength = clampLoraStrength(newStrength);
  const replacement = formatLoraTag(tag.name, strength, tag.audio_strength);
  return prompt.slice(0, tag.index) + replacement + prompt.slice(tag.index + tag.raw.length);
}

/** Rewrites one specific tag occurrence's audio-side strength — the mute
 * toggle's underlying primitive (`LoraChips.tsx`). `value === undefined`
 * removes the 3rd argument entirely (audio strength reverts to following the
 * video-side `strength`); any number is clamped to
 * `[LORA_AUDIO_STRENGTH_MIN, LORA_AUDIO_STRENGTH_MAX]` and written explicitly
 * (see {@link formatLoraTag}'s "never `::`" guarantee). The video-side
 * strength is left exactly as-is. */
export function setLoraTagAudioStrength(prompt: string, tag: ParsedLoraTag, value: number | undefined): string {
  const audioStrength = value === undefined ? undefined : clampLoraAudioStrength(value);
  const replacement = formatLoraTag(tag.name, tag.strength, audioStrength);
  return prompt.slice(0, tag.index) + replacement + prompt.slice(tag.index + tag.raw.length);
}

/** Removes one specific tag occurrence entirely (a chip's × button), cleaning
 * only its local whitespace boundary (Policy β). */
export function removeLoraTag(prompt: string, tag: ParsedLoraTag): string {
  return removeRangesLocally(prompt, [{ start: tag.index, end: tag.index + tag.raw.length }]);
}

/** Removes every *valid* `<lora:name:strength>` tag whose `name` is in
 * `names`, cleaning only each tag's local whitespace boundary (Policy β) — the
 * IC-LoRA UI redesign's auto-migration effect (`shell/AppShell.tsx`) calls this
 * with the control-LoRA name set right after moving a hand-typed control tag
 * into the panel's own state, so the tag doesn't linger in the prompt body
 * alongside its new home. Strictly `=== prompt` (same string, no-op) when
 * nothing matched, mirroring {@link parseLoraPrompt}'s own "untouched when
 * there's nothing to strip" contract — callers rely on this to skip a
 * redundant `setPrompt` call. */
export function stripLoraTagsByName(
  prompt: string,
  names: ReadonlySet<string>,
  options?: ParseLoraOptions,
): string {
  if (names.size === 0) return prompt;
  const skipDynamic = Boolean(options?.skipDynamicVariants);
  const variantSpans = skipDynamic ? findDynamicVariantSpans(prompt) : [];
  const rangesToRemove: TextRange[] = [];

  LORA_TAG_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = LORA_TAG_RE.exec(prompt)) !== null) {
    const full = match[0];
    const offset = match.index;
    const end = offset + full.length;
    if (skipDynamic && isDynamicLoraOccurrence(full, offset, end, variantSpans)) {
      continue;
    }
    const name = (match[1] ?? "").trim();
    if (!isValidLoraName(name) || !names.has(name)) continue;
    rangesToRemove.push({ start: offset, end });
  }

  return rangesToRemove.length > 0 ? removeRangesLocally(prompt, rangesToRemove) : prompt;
}

/** 台帳 §1-104: `specs` with every `audio_strength` dropped (the rest of each
 * spec untouched) — Single's submission on an engine whose LoRAs have one
 * strength only (`featureScope.loraAudioStrengthHiddenFor`), the same shape
 * as `keyframeUtils.omitStrength`. Pure: returns new objects, never mutates. */
export function omitLoraAudioStrength(specs: LoraSpec[]): LoraSpec[] {
  return specs.map(({ audio_strength: _dropped, ...rest }) => rest);
}
