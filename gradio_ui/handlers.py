"""Generate + Clip-Chain flows, factored out for unit testing (mock transport).
Both yield ``(progress_text, job_id, video_path)`` tuples and share the SAME
poll loop (``_poll_job_until_done``, at the Settings poll interval), so
/generate and /generate/chain get byte-identical progress/complete/fail
handling.
"""

from __future__ import annotations

import math
import os
import re
import time
import wave
from pathlib import Path

import gradio as gr
import httpx

from .adapters import ADAPTER_NONE, _FALLBACK_MAX_VIDEO_MB, _FALLBACK_VIDEO_EXTS
from .adapters import MODEL_CATEGORIES, MODEL_DEFAULT
import h3_client_math

from .api_client import ApiClient
from .constraints import PI_H3_OFF, pi_h3_locked_values, sampling_payload, single_shape_error
from .dynamic_prompts import (
    DYNAMIC_PROMPTS_ENABLED_DEFAULT,
    DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
    DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
    dynamic_prompts_fields,
    find_dynamic_variant_spans,
    is_dynamic_lora_occurrence,
)
from .formatting import format_api_error
from .h3_requests import (
    build_reference_body,
    reference_files,
    references_sent,
    settings_rows_body,
    single_audio_frames,
    source_audio_body,
    source_audio_strength_value,
    takes,
)
from .i18n import L, _DEFAULT_LANG
from .presets import KF_STRENGTH_DEFAULT
from .validation import check_chain_total, check_v2v_context

# Clip-chain generation modes (stable values of the chain handler's ``mode``;
# the mode Radio offers only MODE_NONE / MODE_V2V, since A2V lives on the
# Generate tab, which builds its own payload). V2V and A2V are mutually
# exclusive by construction — ONE mode value (mirrors the API's
# source_video x source_audio 422 without ever being able to trigger it).
MODE_NONE = "none"
MODE_V2V = "v2v"
MODE_A2V = "a2v"

# A2V source-audio precheck fallbacks used when /config is unavailable. Kept
# here since only the chain flow consumes them. The size mirrors the server
# default (config.py UploadConfig.max_audio_size_mb); the extensions stay
# audio-only on purpose, since the Gradio picker accepts audio files only (the
# server also takes video containers).
_FALLBACK_AUDIO_EXTS = [".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"]
_FALLBACK_MAX_AUDIO_MB = 200

# Acceleration: block-swap prefetch checkbox default. Default-on was approved
# by the owner after the real-device gate (bit-exact output + VRAM headroom)
# passed (VERIFICATION_LOG §44.7). Every default= below (this module, ui.py,
# batch.py) reads from here so there is exactly one place to change. Mirrors
# the server's own GenerateRequest/GenerateChainRequest default
# (api/models.py) — the two must move together, since this constant also
# anchors the "send explicitly only when it differs from the default"
# payload discipline below (with a True default, an explicit False is the
# value that has to be sent).
BLOCK_SWAP_PREFETCH_DEFAULT = True

# Acceleration: keep-resident (cross-job CPU-skeleton cache) checkbox default.
# Mirrors api/models.py's KEEP_RESIDENT_DEFAULT for the same reason the
# constant above mirrors its own server-side twin (this module talks to the
# backend purely over HTTP, so it does not import from api/). **The direction
# is the OPPOSITE of block_swap_prefetch**: the server default is off, so the
# "send only when it differs from the default" discipline below means the key
# is emitted only when the box is CHECKED. Owner decision: never default-on a
# feature that parks ~20GB in main memory (64GB+ recommended).
KEEP_RESIDENT_DEFAULT = False

# Acceleration: keep the LTX 2.5 embeddings processor resident between jobs.
# Mirrors api/models.py's KEEP_RESIDENT_EMBEDDINGS_DEFAULT for the same reason
# as the constants above (this module talks to the backend purely over HTTP, so
# it does not import from api/) -- **change the canonical constant in
# api/models.py and this mirror in one move** (the MCP tools import the
# canonical constant itself). Same direction as KEEP_RESIDENT_DEFAULT: the
# server default is off, so the "send only when it differs from the default"
# discipline below emits the key only when the box is CHECKED. The control
# itself is independent of every other acceleration switch (no prefetch /
# keep_resident precondition), and LTX 2.3 has no such component at all -- it
# names the field in its ``unsupported_features``, which is what hides the
# checkbox and writes it back to this default (gradio_ui/feature_scope.py).
KEEP_RESIDENT_EMBEDDINGS_DEFAULT = False

# Acceleration: fused GGUF dequantization kernel (Triton, Q4_K/Q5_K/Q6_K)
# checkbox default. Mirrors api/models.py's FUSED_GGUF_DEQUANT_KERNEL_DEFAULT
# for the same reason as the constants above (this module talks to the
# backend purely over HTTP, so it does not import from api/) — **change the
# canonical constant in api/models.py and this mirror in one move** (the MCP
# tools import the canonical constant itself). Same direction as
# block_swap_prefetch (server default ON; the owner approved the flip after
# the real-device gates passed, VERIFICATION_LOG §51), so the "send only when
# it differs from the default" discipline below emits the key only when the
# box is UNCHECKED.
FUSED_GGUF_DEQUANT_KERNEL_DEFAULT = True

# Output: write the generation conditions (the same JSON as metadata.json) into
# the finished output.mp4 / joined.mp4 as the ``comment`` tag. Mirrors
# the server default of GenerateRequest/GenerateChainRequest.embed_mp4_metadata
# (api/models.py) for the same reason as the constants above (this module talks
# to the backend purely over HTTP, so it does not import from api/). Same
# direction as block_swap_prefetch: the server default is ON, so the "send only
# when it differs from the default" discipline below emits the key only when
# the box is UNCHECKED.
EMBED_MP4_METADATA_DEFAULT = True

# Acceleration: MiniMax H3's "VRAM 16GB mode" checkbox default. Mirrors
# api/models.py's VRAM16_MODE_DEFAULT_H3 for the same reason as the constants
# above (this module talks to the backend purely over HTTP, so it does not
# import from api/) -- **change the canonical constant in api/models.py and
# this mirror in one move** (the MCP tools hold no value: their argument
# defaults to None = not sent, and only their description says "on for H3").
# The server field defaults to None (= the family default, ON for H3),
# so the "send only when it differs from the default" discipline below emits
# ``vram16_mode: false`` only when the box is UNCHECKED. Both LTX families name
# the field in their ``unsupported_features``, which hides the checkbox and
# writes it back to this default (gradio_ui/feature_scope.py), so an LTX job
# never carries the key.
VRAM16_MODE_DEFAULT_H3 = True

# Acceleration: MiniMax H3's Spark-H3 (sparse attention; design source
# Docs/MINIMAX_H3_DESIGN.md §6.11). The two sliders' defaults, in the units the
# sliders show: the ratio is a PERCENT (1-50) and is sent divided by 100, so
# the default 20 mirrors api/models.py's spark_h3_topk_ratio default 0.2, and
# the step count mirrors spark_h3_full_steps' default 2. The toggle's default
# is off (the server's spark_h3 default is False).
SPARK_H3_RATIO_PERCENT_DEFAULT = 20
SPARK_H3_FULL_STEPS_DEFAULT = 2


def spark_h3_payload(spark_h3, ratio_percent, full_steps) -> dict:
    """The Spark-H3 request keys: all three when the toggle is on, none when
    it is off (an off job carries no Spark-H3 key at all). The ratio slider's
    percent is divided by 100 and not rounded further; range checks are the
    server's 422. The one builder every generation path that sends
    ``attention_backend`` uses (single, A2V, batch and chain)."""
    if not spark_h3:
        return {}
    return {"spark_h3": True,
            "spark_h3_topk_ratio": float(ratio_percent) / 100,
            "spark_h3_full_steps": int(full_steps)}


# MCPサーバー側 mcp_server/batch_planning.py に写経あり。変更時は両方＋パリティテストを更新
def _wav_duration_seconds(path) -> float | None:
    """Duration in seconds of a ``.wav`` file via the stdlib :mod:`wave` module,
    or ``None`` when ``path`` is not a readable ``.wav`` (a non-wav container, an
    unreadable/short header, or a zero frame rate).

    Used by the A2V length precheck to reject a too-short upload with the exact
    seconds needed BEFORE any API call. A ``None`` result means "cannot measure
    here" and the caller defers to the server's ffprobe preflight — so mp3/m4a/…
    (which the stdlib cannot decode) and malformed wavs still reach the server
    unchanged and are judged there."""
    if not path or Path(str(path)).suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as w:
            frames = w.getnframes()
            rate = w.getframerate()
    except Exception:
        return None
    if not rate or rate <= 0:
        return None
    return frames / float(rate)


def _resolve_fps(fps) -> float:
    """Coerce a (possibly falsy/non-numeric) frame-rate input to a float,
    falling back to 24.0 — the same fallback the A2V length precheck in
    :func:`make_generate_handler` uses for ``frame_rate``."""
    try:
        fps_v = float(fps) if fps else 24.0
    except (TypeError, ValueError):
        fps_v = 24.0
    return fps_v or 24.0


def _snap_frame_rate(value: float) -> float:
    """Round a frame rate to a whole number — but only inside the range the
    server accepts.

    ``floor(value + 0.5)`` when ``value`` is finite and ``1.0 <= value <= 60.0``;
    everything else (out of range, NaN, ±inf) is passed through UNCHANGED so the
    server's own ``Field(ge=1.0, le=60.0)`` returns its 422. Silently
    substituting a default here would swallow that 422 and fire a GPU job on an
    argument the caller never meant.

    **Why integers at all (VERIFICATION_LOG §91).** A non-integer fps on a
    generation request breaks two things downstream: the chain flow's stage-2
    audio tile re-assembly check accumulates rounding error and rejects ordinary
    clip lists with a 422 (``[257, 257]`` at 29.97 is the headline case,
    fine at 24 or 30), and the mp4 writer truncates fps to an integer so a 29.97
    request drifts further out of audio sync the longer it runs. The
    server-side fix reaches deep into frozen code, so every CLIENT entry point
    snaps instead.

    **Why not** :func:`round`. Python's ``round`` is banker's rounding
    (``round(0.5) == 0``, ``round(2.5) == 2``), which disagrees with
    JavaScript's ``Math.round`` (always half-up). ``math.floor(x + 0.5)``
    matches ``Math.round``.

    **How the three implementations relate** (read this before writing a
    parity test): the rounding rule ``floor(x + 0.5)`` is shared by
    ``webui/src/modes/single/paramUtils.ts``'s ``snapFrameRate`` (the operator
    panel), ``mcp_server/tools/generate.py``'s ``_snap_frame_rate`` (MCP — a
    line-for-line sibling of this one, including the pass-through), and this
    function. The OUT-OF-RANGE behaviour, however, is the opposite: webui clamps
    into [1, 60], while MCP and Gradio pass the value through and let the server
    answer 422. A test that assumes all three behave identically will fail.

    Note the UI path never actually exercises the rounding: ``ui.py``'s fps
    ``gr.Number`` fields carry ``precision=0``, so Gradio has already coerced the
    value to a whole number (with Python's own banker's rounding) before a
    handler sees it, making this call the identity there. The rounding matters
    for direct (non-UI) handler calls — tests, and anything driving these
    functions programmatically.

    Known limitation on that direct path: the live chain estimates
    (``presets.py``'s ``fps_v = float(fps) if fps else 24.0``) and the
    audio-driven frame-count suggestion (:func:`a2v_audio_change_handler` ->
    :func:`suggest_frames_for_audio`, via :func:`_resolve_fps`) still read the
    RAW fps, so a caller who passes 29.97 straight in can see an estimate or a
    suggestion computed from 29.97 while the request carries 30.
    """
    if not math.isfinite(value) or value < 1.0 or value > 60.0:
        return value
    return float(math.floor(value + 0.5))


# MCPサーバー側 mcp_server/batch_planning.py に写経あり。変更時は両方＋パリティテストを更新
def suggest_frames_for_audio(dur: float, fps) -> int:
    """Suggest a ``Frames`` value (8n+1) that fits ``dur`` seconds of audio at
    ``fps`` (auto-adjust the Generate-tab A2V audio attach).

    Starts from the largest 8n+1 frame count the duration covers
    (``((floor(dur*fps) - 1) // 8) * 8 + 1``), then verifies it against the
    SAME arithmetic as the server preflight (mirrors the A2V length precheck
    in :func:`make_generate_handler`: :func:`chain_math.audio_latents_required`
    with ``kv=3`` — mirroring the A2V chain payload's fixed
    ``overlap_frames`` — vs ``round(dur * chain_math.AUDIO_LATENTS_PER_SEC)``),
    shrinking by 8 while the attached audio would VAE-encode to fewer latent
    frames than that frame count requires. The result is finally clamped to
    ``[9, 481]`` (the server's ``num_frames`` range); both the formula and the
    shrink step stay on the 8n+1 grid so the clamp bounds (9 and 481) are the
    only values that can land off-grid, and both of those are themselves
    8n+1."""
    import chain_math

    fps_v = _resolve_fps(fps)
    nf = ((math.floor(dur * fps_v) - 1) // 8) * 8 + 1
    nf = max(nf, 9)
    while nf > 9:
        try:
            required = chain_math.audio_latents_required([nf], fps_v, kv=3)
        except ValueError:
            # nf too small for the fixed kv=3 overlap to even be computed
            # (mirrors the same edge case the server-side arithmetic would
            # hit) — stop shrinking; the final clamp below still applies.
            break
        available = round(dur * chain_math.AUDIO_LATENTS_PER_SEC)
        if available >= required:
            break
        nf -= 8
    return max(9, min(481, nf))


def a2v_audio_change_handler(path, frame_rate, lang: str = _DEFAULT_LANG, scope=None):
    """``.change`` handler for the Generate-tab A2V audio ``gr.File``
    (wav-only auto Frames adjustment).

    A ``.wav`` attach ALWAYS overwrites ``num_frames`` (regardless of its
    current value) with :func:`suggest_frames_for_audio`'s result and surfaces
    a ``gr.Info`` toast naming the new value. Anything :func:`_wav_duration_seconds`
    cannot measure — a non-wav container, an unreadable/malformed wav, or a
    cleared attachment (``path is None``) — is a no-op: ``gr.update()`` with no
    value change, leaving Frames exactly as the user left it.

    ``scope`` is ``gen_scope_state``'s value. When the loaded base model takes
    single-generate A2V (``constraints.source_audio``, MiniMax H3) the value
    is instead the largest value on ITS grid (``constraints.num_frames``) the
    audio covers -- the operation panel's ``suggestFramesForSingleAudio``
    (h3_requests.single_audio_frames). Without a scope (or on LTX) it is the
    LTX suggestion above."""
    dur = _wav_duration_seconds(path)
    if dur is None:
        return gr.update()
    constraints = (scope or {}).get("constraints") if isinstance(scope, dict) else None
    if takes(constraints, "source_audio"):
        nf = single_audio_frames(dur, _resolve_fps(frame_rate), constraints)
    else:
        nf = suggest_frames_for_audio(dur, frame_rate)
    gr.Info(L("a2v_msg_frames_adjusted", lang).format(frames=nf, dur=dur))
    return gr.update(value=nf)


# JobResponse.stage -> localized phase-label key. Unknown / absent stages
# show no label (the mock backend's milestone calls never send one).
_STAGE_LABEL_KEYS = {
    "encode": "stage_encoding",
    "stage1": "stage_denoise_s1",
    "stage1_denoise": "stage_denoise_s1",
    "stage2_denoise": "stage_denoise_s2",
    "denoise": "stage_denoise",
    "tile": "stage_upsample",
    "decode": "stage_decode",
}


def _format_running_progress(job: dict, lang: str) -> str:
    """Progress line for a running job (display-only).

    * step/total known -> the classic "Generating… 42% (step 3/8)";
    * unknown -> percent only (never the literal "step None/None");
    * a recognized ``stage`` appends its localized phase label;
    * chain clip position (``clip``/``clip_count``, JobResponse
      fields) appends "clip n/N" so a chain job shows which clip it is on —
      the n -> n+1 change IS the "clip n done, clip n+1 started" signal.
    """
    progress = job.get("progress", 0.0)
    step = job.get("current_step")
    total = job.get("total_steps")
    if step is not None and total is not None:
        text = L("msg_generating", lang).format(pct=progress, step=step, total=total)
    else:
        text = L("msg_generating_pct", lang).format(pct=progress)
    stage_key = _STAGE_LABEL_KEYS.get(job.get("stage") or "")
    if stage_key:
        text = f"{text} — {L(stage_key, lang)}"
    clip = job.get("clip")
    clip_count = job.get("clip_count")
    if clip is not None and clip_count:
        text = f"{text} — {L('msg_clip_progress', lang).format(clip=clip, total=clip_count)}"
    return text


# A queued job that has waited this many seconds without starting switches its
# progress message from a plain "waiting" tick to a "stuck — cancel from Jobs"
# hint. The poll never auto-aborts; this only changes the wording.
QUEUED_WARN_SECONDS = 30


# --------------------------------------------------------------------------- #
# Shared poll loop: /generate and /generate/chain reuse the SAME
# progress/complete/fail handling. Yields (progress_text, job_id, video_path)
# tuples.
# --------------------------------------------------------------------------- #
def _poll_job_until_done(api: ApiClient, job_id: str, lang: str = _DEFAULT_LANG,
                         interval: float = 1.0, timeout_s: float = 7200.0):
    # Poll every ``interval`` seconds up to ``timeout_s`` (Settings-tab tunable;
    # defaults give a 1s cadence / 2h ceiling — long chains can run for hours).
    try:
        iterations = max(1, int(float(timeout_s) / float(interval)))
    except (TypeError, ValueError, ZeroDivisionError):
        interval, iterations = 1.0, 7200
    queued_elapsed = 0.0
    for _ in range(iterations):
        time.sleep(interval)
        try:
            job = api.get_job(job_id)
        except Exception as exc:
            yield L("msg_poll_failed", lang).format(err=exc), job_id, None
            continue

        status = job["status"]
        if status == "queued":
            # The single-job guard means a job can sit queued behind another job
            # (or wait for the worker to pick it up). Surface the wait instead of
            # a silent frozen progress box: below the threshold, a plain "waiting"
            # tick; past it, a "stuck" hint pointing at the Jobs-tab cancel. The
            # poll itself keeps going — we never auto-abort a queued job.
            queued_elapsed += interval
            secs = int(queued_elapsed)
            key = "msg_queued_stuck" if queued_elapsed >= QUEUED_WARN_SECONDS else "msg_queued"
            yield L(key, lang).format(secs=secs), job_id, None
        elif status == "running":
            yield _format_running_progress(job, lang), job_id, None
        elif status == "completed":
            yield L("msg_completing", lang), job_id, None
            try:
                video = api.fetch_video(job_id)
            except Exception:
                video = None
            done_text = L("msg_completed", lang).format(job_id=job_id)
            # Chain jobs report their clip total (JobResponse.clip_count);
            # say so on completion — "all N clips processed" answers the
            # "did every clip actually get generated?" doubt at a glance.
            clip_count = job.get("clip_count")
            if clip_count:
                done_text = f"{done_text} — {L('msg_all_clips_done', lang).format(n=clip_count)}"
            yield done_text, job_id, video
            return
        elif status in ("failed", "cancelled"):
            yield L("msg_failed", lang).format(status=status, error=job.get("error")), job_id, None
            return

    yield L("msg_timeout", lang), job_id, None


# --------------------------------------------------------------------------- #
# Prompt-embedded style/character LoRA tokens: ``<lora:name:weight:audio_weight>``.
# The video weight is optional (default 1.0) and the ``lora`` keyword is
# case-insensitive (``<LORA:...>`` allowed). Nothing is invented client-side —
# the weight range mirrors the server's ``0 < strength <= 2.0`` rule; out-of-
# range weights are clamped into [MIN, MAX] (MIN reuses the Generate-tab
# adapter-strength slider's own 0.05 floor) and a toast warns. Name resolution
# is against the GET /loras name set, case-insensitive with exact match
# preferred; an unknown name aborts the send (mirrors the existing precheck
# flow).
#
# A third, also-optional, numeric group carries the audio-side strength
# (``audio_strength``, range [0.0, 2.0] — the 0.05 video floor does NOT apply
# here since 0 is a valid "mute the audio-side delta" value). When the group is
# absent no ``audio_strength`` key is added to the parsed dict at all, so the
# HTTP body carries no ``audio_strength`` key (G-BC,
# Docs/LORA_AUDIO_STRENGTH_WORKORDER.md §6).
# Out-of-range audio weights are clamped the same non-fatal way as the video
# weight. NOTE: ``<lora:name::0>`` (empty video-strength slot) is NOT
# supported — the middle ``:`` has nothing to match against the video-weight
# pattern, so the whole token fails to match and is left untouched in the
# prompt text.
# --------------------------------------------------------------------------- #
_LORA_TOKEN_RE = re.compile(
    r"<lora:([^:>]+)(?::([0-9]*\.?[0-9]+))?(?::([0-9]*\.?[0-9]+))?>", re.IGNORECASE
)
LORA_WEIGHT_MIN = 0.05
LORA_WEIGHT_MAX = 2.0
LORA_WEIGHT_DEFAULT = 1.0
LORA_AUDIO_WEIGHT_MIN = 0.0
LORA_AUDIO_WEIGHT_MAX = 2.0


def _merge_loras(loras: list[dict]) -> list[dict]:
    """Dedup a lora list by name: the LAST occurrence's strength wins, the FIRST
    occurrence's position is kept (plain dict insertion-order semantics). A
    single-element / empty list round-trips unchanged, so the payload stays
    byte-identical on the adapter-only and no-lora paths."""
    merged: dict[str, dict] = {}
    for item in loras:
        merged[item["name"]] = item
    return list(merged.values())


def _remove_lora_spans_local_minimal(text: str, spans: list[tuple[int, int]]) -> str:
    """Algorithm β local-minimal tag removal (mirrors services/lora_tags.py
    without importing services/ so gradio_ui stays HTTP-only).

    Removes each ``[start, end)`` span from right to left while recomputing
    line boundaries from the latest string ``s``: standalone tag lines drop
    their line plus one adjacent newline (CRLF-safe), and inline tags adjust
    at most one adjacent ASCII space so unrelated spaces, tabs, blank lines
    and indentation remain byte-for-byte intact.
    """
    if not spans:
        return text
    s = text
    for start, end in reversed(spans):
        prev_nl = s.rfind("\n", 0, start)
        line_start = 0 if prev_nl == -1 else prev_nl + 1
        next_cr = s.find("\r", end)
        next_lf = s.find("\n", end)
        if next_cr == -1 and next_lf == -1:
            line_end = len(s)
        elif next_cr == -1:
            line_end = next_lf
        elif next_lf == -1:
            line_end = next_cr
        else:
            line_end = min(next_cr, next_lf)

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


def parse_prompt_loras(prompt, known_names, lang: str = _DEFAULT_LANG, *,
                       skip_dynamic_variants: bool = False):
    """Extract ``<lora:name:weight:audio_weight>`` tokens from ``prompt``.

    Returns ``(cleaned_prompt, loras, error)``:

    * ``cleaned_prompt`` — the prompt with every matched token removed via
      local-minimal boundary cleanup (Algorithm β: unrelated spaces, tabs,
      blank lines and indentation are preserved; a token-free prompt is
      returned byte-for-byte unchanged);
    * ``loras`` — ``[{"name", "strength"}]`` in first-seen order, deduped
      last-wins by resolved name. When the token carries a third (audio)
      numeric group the dict also gets an ``"audio_strength"`` key; when the
      group is absent no such key is added at all, so the payload carries no
      ``audio_strength`` key (G-BC, Docs/LORA_AUDIO_STRENGTH_WORKORDER.md §6);
    * ``error`` — a localized message (unknown token name) meaning "abort the
      send with zero generate/upload calls", else ``None``. Weight-range clamps
      (both video and audio) are non-fatal: they fire a ``gr.Warning`` toast and
      continue.

    ``known_names`` is the GET /loras name set; resolution is case-insensitive
    with an exact match preferred.

    NOTE: ``<lora:name::0>`` (empty video-strength slot) is NOT supported —
    the token simply fails to match ``_LORA_TOKEN_RE`` and is left as-is in
    the prompt text.

    ``skip_dynamic_variants`` (the Settings tab's Dynamic Prompts checkbox):
    when true, a token inside a dynamic ``{...|...}`` / ``{n$$...}`` block of
    the prompt, or whose own text holds dynamic syntax (a ``__wildcard__``),
    is not taken out -- it is neither resolved nor stripped, and stays in the
    text for the server to expand (``gradio_ui.dynamic_prompts``, the operation
    panel's ``loraTags.ts`` ``skipDynamicVariants``). False (the default) is
    the behavior from before.
    """
    exact = set(known_names)
    lower_map: dict[str, str] = {}
    for n in known_names:
        lower_map.setdefault(n.lower(), n)

    def _resolve(raw: str):
        if raw in exact:
            return raw
        return lower_map.get(raw.lower())

    collected: list[dict] = []
    unknown: list[str] = []
    spans: list[tuple[int, int]] = []
    variant_spans = find_dynamic_variant_spans(prompt or "") if skip_dynamic_variants else []
    for m in _LORA_TOKEN_RE.finditer(prompt or ""):
        if skip_dynamic_variants and is_dynamic_lora_occurrence(
                m.group(0), m.start(), m.end(), variant_spans):
            continue
        raw_name = m.group(1).strip()
        resolved = _resolve(raw_name)
        if resolved is None:
            unknown.append(raw_name)
            continue
        if m.group(2) is None:
            weight = LORA_WEIGHT_DEFAULT
        else:
            weight = float(m.group(2))
            if weight < LORA_WEIGHT_MIN or weight > LORA_WEIGHT_MAX:
                clamped = min(max(weight, LORA_WEIGHT_MIN), LORA_WEIGHT_MAX)
                gr.Warning(L("lora_warn_weight_clamp", lang).format(
                    name=resolved, given=weight, clamped=clamped))
                weight = clamped
        entry = {"name": resolved, "strength": weight}
        if m.group(3) is not None:
            audio_weight = float(m.group(3))
            if audio_weight < LORA_AUDIO_WEIGHT_MIN or audio_weight > LORA_AUDIO_WEIGHT_MAX:
                audio_clamped = min(max(audio_weight, LORA_AUDIO_WEIGHT_MIN), LORA_AUDIO_WEIGHT_MAX)
                gr.Warning(L("lora_warn_audio_weight_clamp", lang).format(
                    name=resolved, given=audio_weight, clamped=audio_clamped))
                audio_weight = audio_clamped
            entry["audio_strength"] = audio_weight
        collected.append(entry)
        spans.append((m.start(), m.end()))

    # Unknown name(s) -> abort (mirrors the "reject before any API call" flow).
    if unknown:
        return prompt, [], L("lora_msg_unknown", lang).format(names=", ".join(unknown))
    # No token matched at all -> leave the prompt byte-identical.
    if not collected:
        return prompt, [], None

    cleaned = _remove_lora_spans_local_minimal(prompt, spans)
    return cleaned, _merge_loras(collected), None


def _combine_generate_loras(use_adapter, adapter, adapter_strength, prompt_loras):
    """Merge the Generate tab's two LoRA sources into the single ``loras`` payload
    list: the reference-video CONTROL adapter from the dropdown first, then
    the prompt-embedded ``<lora:...>`` style/character adapters in prompt
    order, deduped last-wins by name (:func:`_merge_loras`). Returns ``[]`` when
    neither is present, so the caller adds the ``loras`` key ONLY when non-empty
    and the no-lora body carries no ``loras`` key.

    Shared by ``POST /generate`` and the A2V ``POST /generate/chain`` path so both
    build ``loras`` identically. A2V passes the same ``use_adapter``/``adapter``/
    ``adapter_strength`` as the single-shot path (a 1-clip chain also accepts a
    control adapter + ``reference_video_id``), so both the control adapter and
    the prompt style/character tokens are merged the same way on either path."""
    combined: list[dict] = []
    if use_adapter:
        combined.append({"name": adapter, "strength": float(adapter_strength)})
    combined.extend(prompt_loras)
    return _merge_loras(combined)


def build_a2v_chain_payload(
    *,
    audio_id,
    num_frames,
    prompt,
    negative_prompt,
    width,
    height,
    crop_output,
    frame_rate,
    seed,
    conditioning_images=None,
    loras=None,
    use_adapter=False,
    reference_video_id=None,
    control_adherence=1.0,
    reference_strength=1.0,
    nag_enabled=False,
    nag_scale=11.0,
    nag_tau=2.5,
    nag_alpha=0.25,
    neg_method="nag",
    vsf_scale=1.5,
    attention_backend="sdpa",
    block_swap_prefetch=BLOCK_SWAP_PREFETCH_DEFAULT,
    keep_resident=KEEP_RESIDENT_DEFAULT,
    fused_gguf_dequant_kernel=FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
    vae_mode="default",
    keep_resident_embeddings=KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
    chunked_upsample: bool | None = None,
    embed_mp4_metadata=EMBED_MP4_METADATA_DEFAULT,
    spark_h3=False,
    spark_h3_ratio_percent=SPARK_H3_RATIO_PERCENT_DEFAULT,
    spark_h3_full_steps=SPARK_H3_FULL_STEPS_DEFAULT,
    keep_text_conditioning=False,
    dynamic_prompts_enabled=DYNAMIC_PROMPTS_ENABLED_DEFAULT,
    dynamic_prompts_link_seed=DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
    dynamic_prompts_write_template=DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
):
    """Assemble the A2V ``POST /generate/chain`` body: a single ChainClip
    carrying ``num_frames`` + any keyframe ``conditioning_images``, the frozen
    distilled quality contract, ``overlap_frames=3``/``overlap_strength=0.5``,
    ``source_audio.audio_id`` and the ``stage2_window``. A pure function
    (primitives + ID strings in, dict out) with NO Gradio / gr.* / ApiClient
    dependency, so the batch runner can build the same payload as the
    Generate tab off the UI thread.

    ``stage2_window`` is ALWAYS ``"full_length"`` here (VERIFICATION_LOG §58):
    a2v is a one-clip chain, and the ``full_length`` window in
    ``chain_math.STAGE2_WINDOW_PRESETS`` spans the per-clip frame ceiling, so
    that window degenerates to a single stage-2 tile and the refine pass covers
    the whole timeline exactly like plain ``POST /generate``. Unlike every
    optional key below, this one is NOT the API's default ("standard"), so it is
    unconditional and always present — the exact-match tests in
    tests/test_gradio_handlers.py carry it.

    Optional keys reproduce the Generate-tab A2V branch exactly: ``conditioning_images``
    only when non-empty, ``loras`` only when the combined list is non-empty, and
    ``reference_video_id`` (+ the ``conditioning_attention_strength`` /
    ``reference_video_strength`` keys, each only below 1.0) only when an adapter is
    used -- so a token-free, adapter-free request carries none of these keys.
    NAG (non-CFG Negative) keys are ADDITIVE too: only added when ``nag_enabled``
    is true, appended after the base keys, so the default (NAG off) payload carries
    no NAG keys and keeps the key order the key-order tests lock in. ``neg_method``/
    ``vsf_scale`` are appended right after the four nag_* keys
    (still inside the same ``if nag_enabled:`` block, regardless of which
    method is actually selected) so the key-order contract stays simple.
    ``attention_backend`` follows the same discipline one step further out: the
    key is emitted ONLY when it differs from the ``"sdpa"`` default, right
    after the NAG/VSF block, so a request that keeps the default carries no
    such key and the exact-match/key-order tests locked on it hold.
    ``block_swap_prefetch`` follows immediately after ``attention_backend``,
    same "differs from default" discipline against
    ``BLOCK_SWAP_PREFETCH_DEFAULT`` (which mirrors the API's own default):
    emitted ONLY when it differs from that default, so a request that never
    touches the checkbox carries no such key whichever way the default points.
    Sending only when True would break under a True default: an explicit
    "off" would go unsent and the server's default would turn it back on
    behind the caller's back.
    ``keep_resident`` is appended after it under the SAME "differs from the
    default" rule, against ``KEEP_RESIDENT_DEFAULT`` -- which box state rides
    follows that constant's own direction (see its definition), not
    block_swap_prefetch's; do not read the two tests as one pattern.
    ``fused_gguf_dequant_kernel`` is appended after ``keep_resident`` under
    the same rule, against ``FUSED_GGUF_DEQUANT_KERNEL_DEFAULT`` (direction:
    see its definition; the default flip is recorded in VERIFICATION_LOG §51).
    ``vae_mode`` (PrunaVAED, VERIFICATION_LOG §52) is appended after it, same
    "differs from the default" rule. Its default ("default") never changes
    (owner ruling 0-11, Docs/PRUNAVAED_WORKORDER.md §0: no later default-flip
    step for this one, unlike the toggles above), so the key rides only when
    the pruned decoder ("prune_vaed") is chosen.
    ``keep_resident_embeddings`` is appended after it, same "differs from
    the default" rule, against ``KEEP_RESIDENT_EMBEDDINGS_DEFAULT``
    (direction: see its definition). It is independent of every other
    switch here, and on a base model that lists it in ``unsupported_features``
    the UI hides the control and writes it back to the default, so the key
    cannot ride into a 422.
    ``embed_mp4_metadata`` (the Settings-tab Output checkbox, VERIFICATION_LOG
    §115) is appended after it, LAST, same "differs from the default" rule,
    against ``EMBED_MP4_METADATA_DEFAULT`` (direction: see its definition).
    The Spark-H3 keys (MiniMax H3) follow it, all three only when
    ``spark_h3`` is on (:func:`spark_h3_payload`), and then
    ``keep_text_conditioning``, only when on (the Settings row "Text encoder
    conditioning cache", which LTX takes too; h3_requests.settings_rows_body).
    The Dynamic Prompts keys close the body, right after the Settings keys
    (where the plugin's builder spreads them after the acceleration fields),
    none of them while it is off (dynamic_prompts.dynamic_prompts_fields).

    ``chunked_upsample`` is the ONE key here that is neither unconditional nor
    "differs from the default": it is TRI-STATE. ``None`` (the default) emits
    nothing at all, so the Generate tab's a2v branch — which does not offer the
    option — and every caller that does not pass it send no such key; a real
    bool emits the key explicitly with that value, mirroring the plugin's
    ``buildA2vChainPayload.ts``, which always sends it because omitting it
    silently reverts to the slow one-pass upsample. The key's POSITION is fixed
    to the plugin's: immediately after ``source_audio`` and before
    ``stage2_window``, i.e. inside the base dict rather than appended with the
    conditional block above."""
    import chain_math   # same function-local import style as the helpers above

    clip_entry: dict = {"num_frames": int(num_frames)}
    if conditioning_images:
        clip_entry["conditioning_images"] = conditioning_images
    chain_payload = {
        "prompt": prompt,
        "negative_prompt": negative_prompt or "",
        "width": int(width),
        "height": int(height),
        "crop_output": crop_output,
        # fps is snapped to a whole number here (see _snap_frame_rate for why).
        # float() stays on the INSIDE: callers may hand this helper a string
        # straight off a Gradio field.
        "frame_rate": _snap_frame_rate(float(frame_rate)),
        "num_inference_steps": 8,
        "guidance_scale": 1.0,
        "seed": int(seed),
        "pipeline": "distilled",
        "overlap_frames": 3,
        "overlap_strength": 0.5,
        "clips": [clip_entry],
        "source_audio": {"audio_id": audio_id},
    }
    # chunked_upsample (tri-state, see the docstring): the key sits between
    # source_audio and stage2_window to match the plugin's builder, so the two
    # GUIs put the same bytes on the wire for the same batch.
    if chunked_upsample is not None:
        chain_payload["chunked_upsample"] = bool(chunked_upsample)
    chain_payload["stage2_window"] = chain_math.STAGE2_WINDOW_FULL_LENGTH
    if loras:
        chain_payload["loras"] = loras
    if use_adapter:
        chain_payload["reference_video_id"] = reference_video_id
        if float(control_adherence) < 1.0:
            chain_payload["conditioning_attention_strength"] = float(control_adherence)
        if float(reference_strength) < 1.0:
            chain_payload["reference_video_strength"] = float(reference_strength)
    # NAG (additive): keys appended only when enabled so the default payload
    # carries none of the NAG keys and keeps the key order the key-order
    # contract tests lock in.
    if nag_enabled:
        chain_payload["nag_enabled"] = True
        chain_payload["nag_scale"] = float(nag_scale)
        chain_payload["nag_tau"] = float(nag_tau)
        chain_payload["nag_alpha"] = float(nag_alpha)
        chain_payload["neg_method"] = neg_method
        chain_payload["vsf_scale"] = float(vsf_scale)
    # Acceleration (additive, conditional): sent ONLY for a non-default backend,
    # and appended after the NAG/VSF block so the default payload keeps its
    # frozen key order.
    if attention_backend != "sdpa":
        chain_payload["attention_backend"] = attention_backend
    # Block-swap prefetch (additive, conditional): sent ONLY when it differs
    # from BLOCK_SWAP_PREFETCH_DEFAULT (which mirrors the server's own
    # default), appended after attention_backend so the default payload keeps
    # its frozen key order.
    if block_swap_prefetch != BLOCK_SWAP_PREFETCH_DEFAULT:
        chain_payload["block_swap_prefetch"] = bool(block_swap_prefetch)
    # keep-resident (additive, conditional): same rule against
    # KEEP_RESIDENT_DEFAULT (direction: see its definition).
    if keep_resident != KEEP_RESIDENT_DEFAULT:
        chain_payload["keep_resident"] = bool(keep_resident)
    # fused GGUF dequantization kernel (additive, conditional): same rule
    # against FUSED_GGUF_DEQUANT_KERNEL_DEFAULT (direction: see its
    # definition), appended after keep_resident.
    if fused_gguf_dequant_kernel != FUSED_GGUF_DEQUANT_KERNEL_DEFAULT:
        chain_payload["fused_gguf_dequant_kernel"] = bool(fused_gguf_dequant_kernel)
    # vae_mode (additive, conditional): appended after fused_gguf_dequant_kernel,
    # same rule. Default "default" never changes (owner ruling 0-11,
    # Docs/PRUNAVAED_WORKORDER.md §0), so the key rides only when the pruned
    # decoder is selected.
    if vae_mode != "default":
        chain_payload["vae_mode"] = vae_mode
    # keep-resident embeddings (additive, conditional): appended after vae_mode,
    # same rule against KEEP_RESIDENT_EMBEDDINGS_DEFAULT (direction: see its
    # definition), and a base model that does not support it never reaches
    # here with a non-default value (the control is hidden and reset, see
    # gradio_ui/feature_scope.py).
    if keep_resident_embeddings != KEEP_RESIDENT_EMBEDDINGS_DEFAULT:
        chain_payload["keep_resident_embeddings"] = bool(keep_resident_embeddings)
    # mp4 metadata embedding (additive, conditional): appended last, same
    # rule against EMBED_MP4_METADATA_DEFAULT (direction: see its definition).
    if embed_mp4_metadata != EMBED_MP4_METADATA_DEFAULT:
        chain_payload["embed_mp4_metadata"] = bool(embed_mp4_metadata)
    # Spark-H3 (MiniMax H3, additive, conditional): appended last, the three
    # keys only when on (spark_h3_payload).
    chain_payload.update(spark_h3_payload(
        spark_h3, spark_h3_ratio_percent, spark_h3_full_steps))
    # Text encoder conditioning cache (additive, conditional): appended last,
    # only when on.
    chain_payload.update(settings_rows_body(
        keep_text_conditioning=keep_text_conditioning))
    # Dynamic Prompts (additive, conditional): right after the Settings keys,
    # none of them while it is off.
    chain_payload.update(dynamic_prompts_fields(
        dynamic_prompts_enabled, dynamic_prompts_link_seed,
        dynamic_prompts_write_template))
    return chain_payload


def build_generate_payload(
    *,
    prompt,
    negative_prompt,
    width,
    height,
    crop_output,
    num_frames,
    frame_rate,
    seed,
    conditioning_images,
    constraints=None,
    num_inference_steps=None,
    shift_video=None,
    shift_audio=None,
    loras=None,
    use_adapter=False,
    reference_video_id=None,
    control_adherence=1.0,
    reference_strength=1.0,
    nag_enabled=False,
    nag_scale=11.0,
    nag_tau=2.5,
    nag_alpha=0.25,
    neg_method="nag",
    vsf_scale=1.5,
    attention_backend="sdpa",
    block_swap_prefetch=BLOCK_SWAP_PREFETCH_DEFAULT,
    keep_resident=KEEP_RESIDENT_DEFAULT,
    fused_gguf_dequant_kernel=FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
    vae_mode="default",
    keep_resident_embeddings=KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
    embed_mp4_metadata=EMBED_MP4_METADATA_DEFAULT,
    vram16_mode=VRAM16_MODE_DEFAULT_H3,
    pi_h3=PI_H3_OFF,
    sol_vae=False,
    spark_h3=False,
    spark_h3_ratio_percent=SPARK_H3_RATIO_PERCENT_DEFAULT,
    spark_h3_full_steps=SPARK_H3_FULL_STEPS_DEFAULT,
    keep_reference_latents=False,
    keep_text_conditioning=False,
    te_combined_read=False,
    references=None,
    source_audio=None,
    dynamic_prompts_enabled=DYNAMIC_PROMPTS_ENABLED_DEFAULT,
    dynamic_prompts_link_seed=DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
    dynamic_prompts_write_template=DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
) -> dict:
    """Assemble the ``POST /generate`` body of the Generate tab: the single
    T2V / I2V request, and on a base model that takes single-generate A2V
    (``constraints.source_audio``, MiniMax H3) the A2V request too. A pure
    function (primitives + ID strings in, dict out), so the batch runner's
    MiniMax H3 rows send the same body as the Generate tab off the UI thread.

    Every key and its order up to the Spark-H3 keys is the Generate tab's
    single body as it always was (each optional key under the "differs from
    the default" rule documented at the constants above); then, each only when
    given, the three Settings rows (h3_requests.settings_rows_body), the
    Dynamic Prompts keys (none while it is off; the plugin spreads them right
    after its acceleration fields, ahead of ``loras`` / ``conditioning_images``
    / ``source_audio``), ``references`` (a non-empty list) and
    ``source_audio`` (its dict). ``conditioning_images`` entries arrive
    finished (the caller decides whether a ``strength`` rides)."""
    payload = {
        "prompt": prompt,
        "negative_prompt": negative_prompt or "",
        "width": int(width),
        "height": int(height),
        "crop_output": crop_output,
        "num_frames": int(num_frames),
        # fps is snapped to a whole number here (see _snap_frame_rate and
        # VERIFICATION_LOG §91). float() stays on the INSIDE: this
        # handler is called with string fps in tests and from Gradio fields.
        "frame_rate": _snap_frame_rate(float(frame_rate)),
        "guidance_scale": 1.0,
        "seed": int(seed),
        "pipeline": "distilled",
        "conditioning_images": conditioning_images,
    }
    # Sampling: a base model whose constraints carry ``sampling`` takes the
    # three sliders' values -- all three, always (one rule); otherwise no
    # step count is sent and the server writes the loaded family's default
    # back (LTX: 8). With a pi-H3 choice that locks the sliders (the same
    # judgment as the locked look, constraints.pi_h3_locked_values), none
    # of the three is sent: the server fills them with the choice's values
    # (an explicit other value would be a 422), and ``pi_h3`` rides last.
    pi_h3_on = pi_h3_locked_values(constraints, pi_h3) is not None
    if not pi_h3_on:
        payload.update(sampling_payload(constraints, num_inference_steps,
                                        shift_video, shift_audio))
    # loras: the adapter-dropdown control LoRA (IC-LoRA) and the prompt
    # <lora:...> style/character LoRAs, already merged by the caller. The
    # "loras" key is added ONLY when the list is non-empty, and
    # reference_video_id (+ the reference strength keys) only when an adapter
    # is selected — so the no-adapter/no-token request carries none of these
    # keys, and the adapter-only request carries a single-entry ``loras`` list.
    if loras:
        payload["loras"] = loras
    if use_adapter:
        payload["reference_video_id"] = reference_video_id
        # control-adherence + reference-strength are optional server-side
        # (default 1.0). Send each key ONLY when the slider is below 1.0 so
        # a request left at the default carries neither key.
        if float(control_adherence) < 1.0:
            payload["conditioning_attention_strength"] = float(control_adherence)
        if float(reference_strength) < 1.0:
            payload["reference_video_strength"] = float(reference_strength)
    # NAG (additive): keys appended only when enabled, mirroring
    # build_a2v_chain_payload's discipline, so a NAG-off request carries
    # none of the NAG keys.
    if nag_enabled:
        payload["nag_enabled"] = True
        payload["nag_scale"] = float(nag_scale)
        payload["nag_tau"] = float(nag_tau)
        payload["nag_alpha"] = float(nag_alpha)
        payload["neg_method"] = neg_method
        payload["vsf_scale"] = float(vsf_scale)
    # Acceleration (additive, conditional): appended AFTER the NAG/VSF block
    # and only for a non-default backend, so an sdpa request carries no
    # attention_backend key.
    if attention_backend != "sdpa":
        payload["attention_backend"] = attention_backend
    # Block-swap prefetch (additive, conditional): appended right after
    # attention_backend, only when it differs from BLOCK_SWAP_PREFETCH_DEFAULT
    # (the mirror of the API's own default), so a request that never
    # touches the checkbox carries no block_swap_prefetch key whichever
    # way that default points. Sending only when checked would silently
    # drop an explicit uncheck whenever the server's own default is on.
    if block_swap_prefetch != BLOCK_SWAP_PREFETCH_DEFAULT:
        payload["block_swap_prefetch"] = bool(block_swap_prefetch)
    # keep-resident (additive, conditional): appended right after
    # block_swap_prefetch, only when it differs from KEEP_RESIDENT_DEFAULT.
    # Despite the identical shape, which box state rides follows that
    # constant's own direction (see its definition), not the line above's.
    if keep_resident != KEEP_RESIDENT_DEFAULT:
        payload["keep_resident"] = bool(keep_resident)
    # fused GGUF dequantization kernel (additive, conditional): appended
    # after keep_resident, same rule against
    # FUSED_GGUF_DEQUANT_KERNEL_DEFAULT (direction: see its definition).
    if fused_gguf_dequant_kernel != FUSED_GGUF_DEQUANT_KERNEL_DEFAULT:
        payload["fused_gguf_dequant_kernel"] = bool(fused_gguf_dequant_kernel)
    # vae_mode (additive, conditional): appended after
    # fused_gguf_dequant_kernel, same rule. Default "default" never
    # changes (owner ruling 0-11, Docs/PRUNAVAED_WORKORDER.md §0), so the
    # key rides only when the pruned decoder (PrunaVAED, "prune_vaed") is
    # selected.
    if vae_mode != "default":
        payload["vae_mode"] = vae_mode
    # keep-resident embeddings (additive, conditional): appended after
    # vae_mode, same rule against KEEP_RESIDENT_EMBEDDINGS_DEFAULT
    # (direction: see its definition).
    if keep_resident_embeddings != KEEP_RESIDENT_EMBEDDINGS_DEFAULT:
        payload["keep_resident_embeddings"] = bool(keep_resident_embeddings)
    # mp4 metadata embedding (additive, conditional): appended last, same
    # rule against EMBED_MP4_METADATA_DEFAULT (direction: see its
    # definition).
    if embed_mp4_metadata != EMBED_MP4_METADATA_DEFAULT:
        payload["embed_mp4_metadata"] = bool(embed_mp4_metadata)
    # VRAM 16GB mode (MiniMax H3, additive, conditional): appended after the
    # mp4 metadata key, same rule against VRAM16_MODE_DEFAULT_H3 (direction:
    # see its definition), so the key rides only as ``false``.
    if bool(vram16_mode) != VRAM16_MODE_DEFAULT_H3:
        payload["vram16_mode"] = bool(vram16_mode)
    # pi-H3 (MiniMax H3, additive, conditional): appended last, only when
    # the choice locks the sliders (see the sampling block above).
    if pi_h3_on:
        payload["pi_h3"] = pi_h3
    # Sol-H3-VAE (MiniMax H3, additive, conditional): appended after
    # pi_h3, only when on (never together: one radio feeds both).
    if sol_vae:
        payload["sol_vae"] = True
    # Spark-H3 (MiniMax H3, additive, conditional): appended last, the
    # three keys only when on (spark_h3_payload).
    payload.update(spark_h3_payload(
        spark_h3, spark_h3_ratio_percent, spark_h3_full_steps))
    # The three Settings rows (additive, conditional): each only when on.
    payload.update(settings_rows_body(keep_reference_latents,
                                      keep_text_conditioning, te_combined_read))
    # Dynamic Prompts (additive, conditional): right after the Settings keys,
    # none of them while it is off.
    payload.update(dynamic_prompts_fields(
        dynamic_prompts_enabled, dynamic_prompts_link_seed,
        dynamic_prompts_write_template))
    # Reference (Ref2VA, MiniMax H3) and single-generate A2V (MiniMax H3):
    # appended last, each only when the caller has one.
    if references:
        payload["references"] = references
    if source_audio is not None:
        payload["source_audio"] = source_audio
    return payload


# --------------------------------------------------------------------------- #
# Generate flow, factored out for unit testing (mock transport). Yields
# (progress_text, job_id, video_path) tuples.
# --------------------------------------------------------------------------- #
def make_generate_handler(api: ApiClient, lang: str = _DEFAULT_LANG):
    default_lang = lang

    def generate(prompt, negative_prompt, kf_slots,
                 width, height, crop_enabled, crop_w, crop_h, num_frames, frame_rate, seed,
                 adapter=ADAPTER_NONE, adapter_strength=1.0,
                 control_adherence=1.0, reference_strength=1.0,
                 ref_video_path=None, config=None,
                 ui_lang=None, poll_interval=None, poll_timeout_min=None,
                 src_audio=None,
                 nag_enabled=False, nag_scale=11.0, nag_tau=2.5, nag_alpha=0.25,
                 neg_method="nag", vsf_scale=1.5,
                 # Acceleration (keyword): the Settings-tab attention
                 # selector. ui.py's dispatch() passes it as a KEYWORD, so it
                 # sits after every positional parameter and no positional call
                 # site shifts.
                 attention_backend="sdpa",
                 # Acceleration (keyword): the Settings-tab block-swap
                 # prefetch checkbox. Same discipline as attention_backend --
                 # keyword-only from ui.py's dispatch(), appended after it.
                 block_swap_prefetch=BLOCK_SWAP_PREFETCH_DEFAULT,
                 # Acceleration (keyword): the Settings-tab keep-resident
                 # checkbox. Same discipline again -- keyword-only from ui.py's
                 # dispatch(), appended after block_swap_prefetch.
                 keep_resident=KEEP_RESIDENT_DEFAULT,
                 # Acceleration (keyword): the Settings-tab fused GGUF
                 # dequantization kernel checkbox. Same discipline again --
                 # keyword-only from ui.py's dispatch(), appended after
                 # keep_resident.
                 fused_gguf_dequant_kernel=FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
                 # Acceleration (keyword): the Settings-tab VAE radio
                 # (PrunaVAED, VERIFICATION_LOG §52). Same discipline
                 # again -- keyword-only from ui.py's dispatch(), appended after
                 # fused_gguf_dequant_kernel.
                 vae_mode="default",
                 # Acceleration (keyword): the Settings-tab
                 # keep-resident-embeddings checkbox (hidden on a base model
                 # that lists it in unsupported_features). Same discipline
                 # again -- keyword-only from ui.py's dispatch(), appended after
                 # vae_mode.
                 keep_resident_embeddings=KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
                 # Output (keyword, last): the Settings-tab "write generation
                 # conditions into the mp4" checkbox (VERIFICATION_LOG §115).
                 # Same discipline -- keyword-only from ui.py's dispatch(),
                 # appended after keep_resident_embeddings.
                 embed_mp4_metadata=EMBED_MP4_METADATA_DEFAULT,
                 # The LOADED base model's GET /models ``constraints``
                 # (gradio_ui/constraints.py; ``None`` = the LTX rules) and the
                 # three sampling sliders, which ride only when the constraints
                 # carry ``sampling``. Keyword-only from ui.py's dispatch(),
                 # appended last.
                 constraints=None,
                 num_inference_steps=None, shift_video=None, shift_audio=None,
                 # Acceleration (keyword, last): the Settings-tab MiniMax H3
                 # "VRAM 16GB mode" checkbox (hidden on LTX). Keyword-only from
                 # ui.py's dispatch(), appended after the sampling sliders.
                 vram16_mode=VRAM16_MODE_DEFAULT_H3,
                 # Acceleration (keyword, last): the Settings-tab MiniMax H3
                 # pi-H3 radio ("off" / "4steps" / "2steps" / "v15_4steps" /
                 # "v15_2steps"; hidden and "off" on LTX). Keyword-only from
                 # ui.py's dispatch(), appended after vram16_mode. POST
                 # /generate only (T2V / I2V, and MiniMax H3's A2V): the LTX
                 # A2V branch below (POST /generate/chain) never carries it.
                 pi_h3=PI_H3_OFF,
                 # Acceleration (keyword, last): Sol-H3-VAE, the Fast VAE
                 # radio's "sol" (split off by ui.py's dispatch(); False on
                 # LTX). POST /generate only, as pi_h3.
                 sol_vae=False,
                 # Acceleration (keyword, last): the Settings-tab MiniMax H3
                 # Spark-H3 toggle and its two sliders (hidden, off and at
                 # the defaults on LTX). Unlike pi_h3 / sol_vae they ride on
                 # every path that sends attention_backend, the A2V branch
                 # below included.
                 spark_h3=False,
                 spark_h3_ratio_percent=SPARK_H3_RATIO_PERCENT_DEFAULT,
                 spark_h3_full_steps=SPARK_H3_FULL_STEPS_DEFAULT,
                 # MiniMax H3 (keyword, last): the A2V accordion's Strength
                 # slider (sent only on the /generate A2V route, i.e. when
                 # the constraints carry ``source_audio``), the loaded
                 # transformer's weight kind (``transformer_role``: FL2VA
                 # sends no references), and the Reference accordion's
                 # Enable and its three multi-file inputs (pictures, videos,
                 # audios; sent only when the constraints carry
                 # ``reference``).
                 source_audio_strength=None,
                 transformer_role=None,
                 reference_enabled=False,
                 reference_pictures=None,
                 reference_videos=None,
                 reference_audios=None,
                 # The Settings rows "Keep reference latents resident" and
                 # "Text encoder combined read" (MiniMax H3; hidden and off
                 # on LTX) and "Text encoder conditioning cache" (every
                 # family; it rides on the LTX A2V chain branch too). Each
                 # key only when on.
                 keep_reference_latents=False,
                 keep_text_conditioning=False,
                 te_combined_read=False,
                 # The Settings tab's Dynamic Prompts checkboxes (every
                 # family, every route of this handler): the keys ride only
                 # when it is on (dynamic_prompts.dynamic_prompts_fields), and
                 # while it is on the prompt's dynamic <lora:...> tags are left
                 # for the server (parse_prompt_loras' skip_dynamic_variants).
                 dynamic_prompts_enabled=DYNAMIC_PROMPTS_ENABLED_DEFAULT,
                 dynamic_prompts_link_seed=DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
                 dynamic_prompts_write_template=DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT):
        # Runtime language + polling cadence come from Settings-tab gr.State
        # inputs. They are optional, so a call that omits them (e.g. a unit
        # test) falls back to the build-time default language and
        # _resolve_poll's fallback cadence.
        # ``src_audio`` (A2V) is the LAST positional arg -- a gr.File
        # value (path str or None) that ui.py's dispatch() passes from the
        # Generate tab's A2V audio input.
        lang = ui_lang or default_lang
        interval, timeout_s = _resolve_poll(poll_interval, poll_timeout_min)
        if not prompt or not prompt.strip():
            yield L("msg_prompt_required", lang), "", None
            return

        # NAG (non-CFG Negative) precheck: enabled but no negative prompt to
        # apply -> reject with zero API calls (toast + textbox line, same
        # discipline as the dimension prechecks just below).
        if nag_enabled and not (negative_prompt or "").strip():
            yield _precheck_reject(L("nag_msg_negative_required", lang)), "", None
            return

        # 0) width/height + num_frames precheck, built from the loaded base
        # model's constraints (LTX: ÷64 and 8n+1 in [9, 481]), so a violating
        # Generate-tab request never reaches the API. Zero API calls on
        # violation -- same _precheck_reject discipline as chain.
        shape_err = single_shape_error(width, height, num_frames,
                                       constraints, lang)
        if shape_err is not None:
            yield _precheck_reject(shape_err), "", None
            return
        nf_i = int(num_frames)

        # 0b) A2V: a src_audio upload routes this SAME handler to
        # POST /generate/chain as a single-clip chain carrying a frozen
        # source_audio latent, instead of POST /generate. A2V+LoRA is allowed:
        # style/character LoRAs (prompt <lora:...> tokens) AND a
        # reference-video CONTROL adapter (the adapter dropdown) are both wired
        # into the chain payload below (``loras`` + ``reference_video_id`` /
        # reference-strength keys) and applied to the clip. The server accepts a
        # control adapter's reference_video_id on any chain clip count, so this
        # always-single-clip handler needs no clip-count reasoning here; the
        # server's clip-count restrictions (e.g. a depth-preprocess adapter on
        # >1 clip) are moot for this handler's single ChainClip.
        # A base model that takes single-generate A2V (``constraints.
        # source_audio``, MiniMax H3) takes it on POST /generate instead: the
        # usual body plus ``source_audio`` (the operation panel's route), and
        # its length rule is plain time (h3_client_math.audio_covers_frames).
        use_audio = bool(src_audio)
        audio_on_generate = use_audio and takes(constraints, "source_audio")
        if audio_on_generate:
            # Length precheck (wav only): the clip needs num_frames / fps
            # seconds of audio; a shorter wav is refused here with the seconds
            # needed (the server's 422 SOURCE_AUDIO_TOO_SHORT otherwise).
            # Non-wav and unreadable wavs defer to the server.
            audio_dur = _wav_duration_seconds(src_audio)
            if audio_dur is not None:
                fps_v = _snap_frame_rate(float(frame_rate)) if frame_rate else 24.0
                if not h3_client_math.audio_covers_frames(audio_dur, nf_i, fps_v):
                    yield _precheck_reject(L("a2v_msg_too_short", lang).format(
                        frames=nf_i, fps=fps_v, video=nf_i / fps_v,
                        need=nf_i / fps_v, have=float(audio_dur))), "", None
                    return
        elif use_audio:
            # Length precheck (wav only): the server rejects audio that
            # VAE-encodes to fewer audio-latent frames than the assembled
            # timeline (422 SOURCE_AUDIO_TOO_SHORT — the single most likely A2V
            # failure). For a .wav we measure the duration locally (stdlib wave)
            # and reject with the exact seconds needed BEFORE any upload/API
            # call, using the SAME arithmetic as the server preflight
            # (services/pipeline_manager.preflight_source_audio): required =
            # chain_math.audio_latents_required([num_frames], fps, kv=3) latent
            # frames, available = round(duration * AUDIO_LATENTS_PER_SEC). kv=3
            # mirrors the A2V chain payload's fixed overlap_frames below. fps is
            # snapped with _snap_frame_rate, the same rounding as the frame_rate
            # value build_a2v_chain_payload sends. Non-wav
            # (mp3/m4a/…) and unreadable wavs skip this and defer to the server.
            audio_dur = _wav_duration_seconds(src_audio)
            if audio_dur is not None:
                import chain_math

                fps_v = _snap_frame_rate(float(frame_rate)) if frame_rate else 24.0
                required = chain_math.audio_latents_required([nf_i], fps_v, kv=3)
                available = round(audio_dur * chain_math.AUDIO_LATENTS_PER_SEC)
                if available < required:
                    need_s = required / chain_math.AUDIO_LATENTS_PER_SEC
                    yield _precheck_reject(L("a2v_msg_too_short", lang).format(
                        frames=nf_i, fps=fps_v, video=nf_i / fps_v,
                        need=need_s, have=float(audio_dur))), "", None
                    return

        # 1) keyframe slots (I2V multi-keyframe conditioning). ``kf_slots`` is a
        # list of (enabled, image_path, frame_idx, strength) tuples in slot
        # order -- how many the caller sends is the UI's business, not this
        # handler's; disabled slots are skipped, and an enabled slot without an
        # image or a valid frame index is rejected. Pre-validate ALL enabled
        # slots before any upload starts, so a bad slot never leaves earlier
        # slots uploaded.
        to_upload: list[tuple[str, int, float]] = []
        for slot_n, (enabled, image_path, frame_idx, strength) in enumerate(kf_slots or [], start=1):
            if not enabled:
                continue
            if frame_idx is None or int(frame_idx) < 0:
                yield L("msg_kf_negative_frame", lang).format(n=slot_n), "", None
                return
            if not image_path:
                yield L("msg_kf_missing_image", lang).format(n=slot_n), "", None
                return
            to_upload.append((image_path, int(frame_idx), float(strength)))

        # 1b) IC-LoRA reference-video control. Validate the adapter's
        # reference video BEFORE any upload happens, so a violation costs zero
        # API calls. Prechecks in order: (a) video present, (b) extension
        # allowed, (c) size within limit, (d) width/height divisible by 128
        # (the ÷128 rule the server also enforces with a 422). Keyframes (I2V)
        # and an adapter can combine — the API allows both.
        use_adapter = bool(adapter) and adapter != ADAPTER_NONE
        if use_adapter:
            upload_cfg = (config or {}).get("upload") or {}
            allowed_exts = upload_cfg.get("allowed_video_extensions") or _FALLBACK_VIDEO_EXTS
            max_mb = upload_cfg.get("max_video_size_mb")
            if max_mb is None:
                max_mb = _FALLBACK_MAX_VIDEO_MB

            if not ref_video_path:
                yield L("msg_ref_video_required", lang), "", None
                return
            ext = Path(ref_video_path).suffix.lower()
            if ext not in [e.lower() for e in allowed_exts]:
                yield L("msg_ref_bad_extension", lang).format(exts=", ".join(allowed_exts)), "", None
                return
            try:
                size_mb = os.path.getsize(ref_video_path) / (1024 * 1024)
            except OSError:
                size_mb = 0.0
            if size_mb > max_mb:
                yield L("msg_ref_too_large", lang).format(limit=max_mb), "", None
                return
            if int(width) % 128 != 0 or int(height) % 128 != 0:
                yield L("msg_ref_resolution", lang), "", None
                return

        # 1c) prompt-embedded <lora:name:weight> tokens. Resolved + stripped
        # here — BEFORE any upload — so an unknown token name aborts the send
        # with zero generate/upload calls (matches the precheck discipline). The
        # GET /loras name lookup runs only when a token is actually present, so a
        # token-free prompt performs no extra call and is sent unchanged.
        send_prompt = prompt
        prompt_loras: list[dict] = []
        if _LORA_TOKEN_RE.search(prompt or ""):
            try:
                lora_list = api.list_loras()
            except Exception as exc:
                yield _precheck_reject(L("lora_msg_list_failed", lang).format(err=exc)), "", None
                return
            known = [e.get("name") for e in (lora_list or [])
                     if isinstance(e, dict) and e.get("name")]
            send_prompt, prompt_loras, lora_err = parse_prompt_loras(
                prompt, known, lang, skip_dynamic_variants=bool(dynamic_prompts_enabled))
            if lora_err is not None:
                yield _precheck_reject(lora_err), "", None
                return

        conditioning: list[dict] = []
        total = len(to_upload)
        for i, (image_path, frame_idx, strength) in enumerate(to_upload, start=1):
            yield L("msg_uploading_keyframe", lang).format(i=i, n=total), "", None
            try:
                image_id = api.upload_image(image_path)
            except Exception as exc:
                yield L("msg_upload_failed", lang).format(err=exc), "", None
                return
            entry = {"image_id": image_id, "frame_idx": frame_idx}
            # Send only when it differs from the default: the server writes
            # the LTX default back, and a base model without keyframe strength
            # (MiniMax H3; its sliders are hidden and reset to the default)
            # refuses any strength at all.
            if strength != KF_STRENGTH_DEFAULT:
                entry["strength"] = strength
            conditioning.append(entry)

        # Upload the reference video last (after keyframes), then attach the
        # lora + reference_video_id to the payload below.
        reference_video_id: str | None = None
        if use_adapter:
            yield L("msg_uploading_ref", lang), "", None
            try:
                reference_video_id = api.upload_video(ref_video_path)
            except Exception as exc:
                yield L("msg_upload_failed", lang).format(err=exc), "", None
                return

        # 1d) Reference (Ref2VA, MiniMax H3): the Reference accordion's files,
        # only while the base model takes them, Enable is on, the loaded
        # transformer is not FL2VA and no A2V is set (h3_requests.
        # references_sent). Each file is uploaded to its kind's store; the
        # body names it by kind and card number.
        references: list[dict] = []
        if references_sent(constraints, reference_enabled, transformer_role, use_audio):
            files = reference_files(reference_pictures, reference_videos,
                                    reference_audios)
            uploaders = {"picture": api.upload_image, "video": api.upload_video,
                         "audio": api.upload_audio}
            uploaded: list[tuple[str, int, str]] = []
            for i, (kind, slot, path) in enumerate(files, start=1):
                yield L("ref_msg_uploading", lang).format(i=i, n=len(files)), "", None
                try:
                    uploaded.append((kind, slot, uploaders[kind](path)))
                except Exception as exc:
                    yield L("msg_upload_failed", lang).format(err=exc), "", None
                    return
            references = build_reference_body(uploaded)

        # 2) start generation. The quality mode is distilled and CFG 1.0 (the
        # frozen contract); the step count and the shifts follow the loaded
        # base model's constraints (sampling_payload below).
        crop_output = None
        if crop_enabled and int(crop_w) > 0 and int(crop_h) > 0:
            crop_output = {"width": int(crop_w), "height": int(crop_h)}

        # --- A2V on POST /generate (MiniMax H3): upload the audio; the body
        # below is the usual one plus ``source_audio`` {audio_id, strength}. ---
        source_audio = None
        if audio_on_generate:
            yield L("a2v_msg_uploading", lang), "", None
            try:
                audio_id = api.upload_audio(str(src_audio))
            except Exception as exc:
                yield L("msg_upload_failed", lang).format(err=exc), "", None
                return
            source_audio = source_audio_body(
                audio_id, source_audio_strength_value(constraints, source_audio_strength))

        # --- A2V: upload the audio, then POST /generate/chain with a
        # single ChainClip carrying this same request's num_frames + any
        # collected keyframe conditioning, and source_audio.audio_id. Mirrors
        # make_chain_handler's A2V branch (its audio upload and source_audio
        # key) but with only ONE clip (this handler has no per-clip slots). ---
        if use_audio and not audio_on_generate:
            yield L("a2v_msg_uploading", lang), "", None
            try:
                audio_id = api.upload_audio(str(src_audio))
            except Exception as exc:
                yield L("msg_upload_failed", lang).format(err=exc), "", None
                return
            # A2V+LoRA: wire the prompt <lora:...> style/character
            # adapters AND the reference-video CONTROL adapter (adapter dropdown)
            # into the chain payload's ``loras`` -- same builder as the single
            # /generate path. The key is added ONLY when non-empty, so a
            # token-free, adapter-free A2V request carries no ``loras`` key.
            # Payload assembly (including the optional-below-1.0 send
            # discipline for the reference strengths) lives in the pure
            # build_a2v_chain_payload so the batch runner emits the same body.
            a2v_loras = _combine_generate_loras(
                use_adapter, adapter, adapter_strength, prompt_loras)
            chain_payload = build_a2v_chain_payload(
                audio_id=audio_id,
                num_frames=num_frames,
                prompt=send_prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                crop_output=crop_output,
                frame_rate=frame_rate,
                seed=seed,
                conditioning_images=conditioning,
                loras=a2v_loras,
                use_adapter=use_adapter,
                reference_video_id=reference_video_id,
                control_adherence=control_adherence,
                reference_strength=reference_strength,
                nag_enabled=nag_enabled,
                nag_scale=nag_scale,
                nag_tau=nag_tau,
                nag_alpha=nag_alpha,
                neg_method=neg_method,
                vsf_scale=vsf_scale,
                attention_backend=attention_backend,
                block_swap_prefetch=block_swap_prefetch,
                keep_resident=keep_resident,
                fused_gguf_dequant_kernel=fused_gguf_dequant_kernel,
                vae_mode=vae_mode,
                keep_resident_embeddings=keep_resident_embeddings,
                embed_mp4_metadata=embed_mp4_metadata,
                spark_h3=spark_h3,
                spark_h3_ratio_percent=spark_h3_ratio_percent,
                spark_h3_full_steps=spark_h3_full_steps,
                keep_text_conditioning=keep_text_conditioning,
                dynamic_prompts_enabled=dynamic_prompts_enabled,
                dynamic_prompts_link_seed=dynamic_prompts_link_seed,
                dynamic_prompts_write_template=dynamic_prompts_write_template,
            )
            try:
                resp = api.generate_chain(chain_payload)
            except Exception as exc:
                yield L("msg_generate_failed", lang).format(err=exc), "", None
                return
            if resp.status_code == 409:
                yield L("msg_job_busy", lang), "", None
                return
            if resp.status_code >= 400:
                try:
                    err_body: object = resp.json()
                except Exception:
                    err_body = resp.text
                yield format_api_error(err_body, lang), "", None
                return
            job_id = resp.json()["job_id"]
            yield L("msg_job_started", lang).format(mode="a2v", job_id=job_id), job_id, None
            yield from _poll_job_until_done(api, job_id, lang, interval, timeout_s)
            return

        # The body (and every rule on which key rides) is the pure
        # build_generate_payload, shared with the batch runner's MiniMax H3
        # rows. The adapter-dropdown control LoRA (IC-LoRA) and the prompt
        # <lora:...> style/character LoRAs are merged here: adapter first, then
        # prompt order; deduped last-wins by name.
        merged_loras = _combine_generate_loras(
            use_adapter, adapter, adapter_strength, prompt_loras)
        payload = build_generate_payload(
            prompt=send_prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            crop_output=crop_output,
            num_frames=num_frames,
            frame_rate=frame_rate,
            seed=seed,
            conditioning_images=conditioning,
            constraints=constraints,
            num_inference_steps=num_inference_steps,
            shift_video=shift_video,
            shift_audio=shift_audio,
            loras=merged_loras,
            use_adapter=use_adapter,
            reference_video_id=reference_video_id,
            control_adherence=control_adherence,
            reference_strength=reference_strength,
            nag_enabled=nag_enabled,
            nag_scale=nag_scale,
            nag_tau=nag_tau,
            nag_alpha=nag_alpha,
            neg_method=neg_method,
            vsf_scale=vsf_scale,
            attention_backend=attention_backend,
            block_swap_prefetch=block_swap_prefetch,
            keep_resident=keep_resident,
            fused_gguf_dequant_kernel=fused_gguf_dequant_kernel,
            vae_mode=vae_mode,
            keep_resident_embeddings=keep_resident_embeddings,
            embed_mp4_metadata=embed_mp4_metadata,
            vram16_mode=vram16_mode,
            pi_h3=pi_h3,
            sol_vae=sol_vae,
            spark_h3=spark_h3,
            spark_h3_ratio_percent=spark_h3_ratio_percent,
            spark_h3_full_steps=spark_h3_full_steps,
            keep_reference_latents=keep_reference_latents,
            keep_text_conditioning=keep_text_conditioning,
            te_combined_read=te_combined_read,
            references=references,
            source_audio=source_audio,
            dynamic_prompts_enabled=dynamic_prompts_enabled,
            dynamic_prompts_link_seed=dynamic_prompts_link_seed,
            dynamic_prompts_write_template=dynamic_prompts_write_template,
        )
        try:
            resp = api.generate(payload)
        except Exception as exc:
            yield L("msg_generate_failed", lang).format(err=exc), "", None
            return
        if resp.status_code == 409:
            yield L("msg_job_busy", lang), "", None
            return
        if resp.status_code >= 400:
            try:
                err_body: object = resp.json()
            except Exception:
                err_body = resp.text
            yield format_api_error(err_body, lang), "", None
            return
        job_id = resp.json()["job_id"]

        mode = "a2v" if audio_on_generate else ("i2v" if conditioning else "t2v")
        yield L("msg_job_started", lang).format(mode=mode, job_id=job_id), job_id, None

        # 3) poll — shared with the clip-chain flow (cadence from Settings).
        yield from _poll_job_until_done(api, job_id, lang, interval, timeout_s)

    return generate


def _precheck_reject(message: str) -> str:
    """Surface a precheck rejection (Generate and Clip Chain flows) as a Gradio
    toast (``gr.Warning``) in ADDITION to the progress textbox line. The
    textbox alone proved too easy to miss -- a real user read the silent
    early-return as "the button does nothing" and kept clicking. Returns
    ``message`` unchanged so call sites stay one-liners:
    ``yield _precheck_reject(...), "", None``.

    ``gr.Warning`` is gradio's non-raising notification API: inside a queued
    event it renders the yellow toast modal; outside one (unit tests) it
    degrades to ``warnings.warn`` (verified on gradio 6.19.0,
    ``gradio.helpers.log_message``).
    """
    gr.Warning(message)
    return message


# --------------------------------------------------------------------------- #
# Clip-chain flow, factored out for unit testing (mock transport). Mirrors
# make_generate_handler: prechecks (zero API calls on violation) -> optional
# clip-0 start-image upload -> POST /generate/chain -> shared poll loop. The 24
# FIXED clip slots are flattened into positional args; only slot 1 carries a
# start image + strength (structural guarantee that conditioning lives on clip 0
# only). ``clips`` are emitted in slot order, enabled slots only.
# --------------------------------------------------------------------------- #
def make_chain_handler(api: ApiClient, lang: str = _DEFAULT_LANG):
    default_lang = lang

    def generate_chain(prompt, negative_prompt, width, height,
                       crop_enabled, crop_w, crop_h, frame_rate, seed,
                       overlap_frames, overlap_strength,
                       c1_enabled, c1_prompt, c1_frames, c1_image, c1_strength,
                       c2_enabled, c2_prompt, c2_frames,
                       c3_enabled, c3_prompt, c3_frames,
                       c4_enabled, c4_prompt, c4_frames,
                       c5_enabled, c5_prompt, c5_frames,
                       c6_enabled, c6_prompt, c6_frames,
                       c7_enabled, c7_prompt, c7_frames,
                       c8_enabled, c8_prompt, c8_frames,
                       c9_enabled, c9_prompt, c9_frames,
                       c10_enabled, c10_prompt, c10_frames,
                       c11_enabled, c11_prompt, c11_frames,
                       c12_enabled, c12_prompt, c12_frames,
                       c13_enabled, c13_prompt, c13_frames,
                       c14_enabled, c14_prompt, c14_frames,
                       c15_enabled, c15_prompt, c15_frames,
                       c16_enabled, c16_prompt, c16_frames,
                       c17_enabled, c17_prompt, c17_frames,
                       c18_enabled, c18_prompt, c18_frames,
                       c19_enabled, c19_prompt, c19_frames,
                       c20_enabled, c20_prompt, c20_frames,
                       c21_enabled, c21_prompt, c21_frames,
                       c22_enabled, c22_prompt, c22_frames,
                       c23_enabled, c23_prompt, c23_frames,
                       c24_enabled, c24_prompt, c24_frames,
                       config=None, ui_lang=None, poll_interval=None,
                       poll_timeout_min=None,
                       mode=MODE_NONE, src_video=None, context_frames=73,
                       # Bound to ui.py's chain_chunked_upsample input
                       # (appended after v2v_context); MUST stay before src_audio,
                       # which the inputs list does not pass. Positional-order
                       # contract with ui.py's chain_generate_btn.click inputs=[...]
                       # (and tests/test_gradio_v2v_a2v.py's _chain_args helper):
                       # chunked_upsample -> nag_enabled/nag_scale/nag_tau/nag_alpha
                       # -> neg_method/vsf_scale -> src_audio.
                       chunked_upsample=False,
                       nag_enabled=False, nag_scale=11.0, nag_tau=2.5, nag_alpha=0.25,
                       neg_method="nag", vsf_scale=1.5,
                       src_audio=None,
                       # Acceleration (keyword): ``src_audio`` keeps its
                       # place as the last POSITIONAL param (the only caller that
                       # fills it is tests/test_gradio_v2v_a2v.py's _chain_args),
                       # so the attention selector goes AFTER it and ui.py's
                       # chain_dispatch forwards it as a KEYWORD.
                       attention_backend="sdpa",
                       # Acceleration (keyword): the block-swap prefetch
                       # checkbox, same discipline -- appended after
                       # attention_backend, forwarded as a KEYWORD by ui.py's
                       # chain_dispatch.
                       block_swap_prefetch=BLOCK_SWAP_PREFETCH_DEFAULT,
                       # Acceleration (keyword): the keep-resident
                       # checkbox, appended after block_swap_prefetch and
                       # forwarded as a KEYWORD by ui.py's chain_dispatch.
                       keep_resident=KEEP_RESIDENT_DEFAULT,
                       # Acceleration (keyword): the fused GGUF
                       # dequantization kernel checkbox, appended after
                       # keep_resident and forwarded as a KEYWORD by ui.py's
                       # chain_dispatch.
                       fused_gguf_dequant_kernel=FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
                       # Acceleration (keyword): the VAE radio
                       # (PrunaVAED, VERIFICATION_LOG §52), appended
                       # after fused_gguf_dequant_kernel and forwarded as a
                       # KEYWORD by ui.py's chain_dispatch.
                       vae_mode="default",
                       # Acceleration (keyword): the
                       # keep-resident-embeddings checkbox (hidden on a base
                       # model that lists it in unsupported_features), appended
                       # after vae_mode and forwarded as a KEYWORD by ui.py's
                       # chain_dispatch.
                       keep_resident_embeddings=KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
                       # Output (keyword): the "write generation
                       # conditions into the mp4" checkbox
                       # (VERIFICATION_LOG §115), appended after
                       # keep_resident_embeddings and forwarded as a KEYWORD by
                       # ui.py's chain_dispatch.
                       embed_mp4_metadata=EMBED_MP4_METADATA_DEFAULT,
                       # Stage-2 window (keyword, last; VERIFICATION_LOG §116):
                       # the chain tab's window dropdown, forwarded as a
                       # KEYWORD by ui.py's chain_dispatch. ``None`` / the
                       # default ("standard") keeps the key off the payload.
                       stage2_window=None,
                       # Acceleration (keyword, last): the Settings-tab
                       # MiniMax H3 Spark-H3 toggle and its two sliders,
                       # forwarded as KEYWORDS by ui.py's chain_dispatch
                       # (appended after the stage-2 window).
                       spark_h3=False,
                       spark_h3_ratio_percent=SPARK_H3_RATIO_PERCENT_DEFAULT,
                       spark_h3_full_steps=SPARK_H3_FULL_STEPS_DEFAULT,
                       # The Settings row "Text encoder conditioning cache"
                       # (keyword, last): every family takes it, so it rides
                       # here too, only when on.
                       keep_text_conditioning=False,
                       # The Settings tab's Dynamic Prompts checkboxes
                       # (keyword, last; forwarded by ui.py's chain_dispatch
                       # after the cache): the keys close the body, only when
                       # on, and while on the shared prompt's dynamic
                       # <lora:...> tags are left for the server.
                       dynamic_prompts_enabled=DYNAMIC_PROMPTS_ENABLED_DEFAULT,
                       dynamic_prompts_link_seed=DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
                       dynamic_prompts_write_template=DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT):
        # Runtime language + poll cadence from Settings; optional so callers
        # that stop at ``config`` keep working (None -> the factory's language
        # and _resolve_poll's fallbacks).
        # V2V/A2V: ``mode`` + the mode's source input come after the
        # Settings params so earlier positional args keep their meaning; at the
        # defaults (mode=MODE_NONE) the payload carries no source_video /
        # source_audio key.
        lang = ui_lang or default_lang
        interval, timeout_s = _resolve_poll(poll_interval, poll_timeout_min)
        mode = mode if mode in (MODE_V2V, MODE_A2V) else MODE_NONE
        # --- prechecks (localized; NO API call on any violation). Every
        # rejection ALSO fires a gr.Warning toast (_precheck_reject) so the
        # early return is visible even when the progress textbox goes
        # unnoticed. ---
        if not prompt or not prompt.strip():
            yield _precheck_reject(L("msg_prompt_required", lang)), "", None
            return

        # NAG (non-CFG Negative) precheck: enabled but no negative prompt to
        # apply -> reject with zero API calls (mirrors make_generate_handler).
        if nag_enabled and not (negative_prompt or "").strip():
            yield _precheck_reject(L("nag_msg_negative_required", lang)), "", None
            return

        try:
            w, h = int(width), int(height)
        except (TypeError, ValueError):
            yield _precheck_reject(L("msg_bad_dimension", lang)), "", None
            return
        if w % 64 != 0 or h % 64 != 0:
            yield _precheck_reject(L("msg_bad_dimension", lang)), "", None
            return
        limits = (config or {}).get("limits") or {}
        max_w = limits.get("max_width", 1920)
        max_h = limits.get("max_height", 1088)
        if w > max_w or h > max_h:
            yield _precheck_reject(L("msg_size_limit", lang).format(maxw=max_w, maxh=max_h)), "", None
            return

        if crop_enabled:
            try:
                cw, ch = int(crop_w), int(crop_h)
            except (TypeError, ValueError):
                cw = ch = 0
            if cw < 32 or ch < 32 or cw > w or ch > h:
                yield _precheck_reject(L("msg_crop_range", lang)), "", None
                return

        try:
            # Snap at the PARSE point, not just before the payload: every later
            # check has to see the same number the request will carry. In
            # particular the chain-total precheck below (check_chain_total ->
            # compute_chain_layout, the arithmetic behind the server's 422 for
            # non-integer fps, VERIFICATION_LOG §91) would otherwise
            # reject an ordinary 29.97 clip list locally, before the rounding at
            # the payload could have saved it. float() stays on the INSIDE so a
            # missing or non-numeric value lands in the except below (the Gradio
            # field is ``gr.Number(precision=0)``, which delivers an int or None).
            fps = _snap_frame_rate(float(frame_rate))
        except (TypeError, ValueError):
            yield _precheck_reject(L("msg_fps_range", lang)), "", None
            return
        if fps < 1.0 or fps > 60.0:
            yield _precheck_reject(L("msg_fps_range", lang)), "", None
            return

        # Collect enabled clips in slot order. Slot 1 additionally carries the
        # start image + strength (image conditions clip 0 only).
        raw_slots = [
            (c1_enabled, c1_prompt, c1_frames, c1_image, c1_strength),
            (c2_enabled, c2_prompt, c2_frames, None, None),
            (c3_enabled, c3_prompt, c3_frames, None, None),
            (c4_enabled, c4_prompt, c4_frames, None, None),
            (c5_enabled, c5_prompt, c5_frames, None, None),
            (c6_enabled, c6_prompt, c6_frames, None, None),
            (c7_enabled, c7_prompt, c7_frames, None, None),
            (c8_enabled, c8_prompt, c8_frames, None, None),
            (c9_enabled, c9_prompt, c9_frames, None, None),
            (c10_enabled, c10_prompt, c10_frames, None, None),
            (c11_enabled, c11_prompt, c11_frames, None, None),
            (c12_enabled, c12_prompt, c12_frames, None, None),
            (c13_enabled, c13_prompt, c13_frames, None, None),
            (c14_enabled, c14_prompt, c14_frames, None, None),
            (c15_enabled, c15_prompt, c15_frames, None, None),
            (c16_enabled, c16_prompt, c16_frames, None, None),
            (c17_enabled, c17_prompt, c17_frames, None, None),
            (c18_enabled, c18_prompt, c18_frames, None, None),
            (c19_enabled, c19_prompt, c19_frames, None, None),
            (c20_enabled, c20_prompt, c20_frames, None, None),
            (c21_enabled, c21_prompt, c21_frames, None, None),
            (c22_enabled, c22_prompt, c22_frames, None, None),
            (c23_enabled, c23_prompt, c23_frames, None, None),
            (c24_enabled, c24_prompt, c24_frames, None, None),
        ]
        enabled = [(p, nf, img, strg) for en, p, nf, img, strg in raw_slots if en]

        # Clip-count floor: plain chain needs 2-24, V2V allows 1-24 (the frozen
        # source tail IS the prior segment). A2V is capped at 1 HERE ONLY — the
        # API accepts multi-clip A2V (long A2V, VERIFICATION_LOG §56),
        # but this LTX tab has no per-clip audio timeline to show, so long A2V stays
        # with the AviUtl2 front end and Gradio keeps offering the single-clip
        # form.
        if mode == MODE_V2V:
            if not (1 <= len(enabled) <= 24):
                yield _precheck_reject(L("v2v_msg_clip_count", lang)), "", None
                return
        elif mode == MODE_A2V:
            if len(enabled) != 1:
                yield _precheck_reject(L("a2v_msg_clip_count", lang)), "", None
                return
        elif not (2 <= len(enabled) <= 24):
            yield _precheck_reject(L("msg_chain_clip_count", lang)), "", None
            return

        # Per-clip num_frames: 8n+1 within [9, 481].
        clip_frames: list[int] = []
        for n, (_p, nf, _img, _strg) in enumerate(enabled, start=1):
            try:
                nf_i = int(nf)
            except (TypeError, ValueError):
                yield _precheck_reject(L("msg_chain_bad_frames", lang).format(n=n)), "", None
                return
            if nf_i < 9 or nf_i > 481 or (nf_i - 1) % 8 != 0:
                yield _precheck_reject(L("msg_chain_bad_frames", lang).format(n=n)), "", None
                return
            clip_frames.append(nf_i)

        # overlap_frames (K_v LATENT) must be < every clip's stage-1 latent-frame
        # count = (num_frames - 1)//8 + 1 (mirrors api/models.py).
        try:
            kv = int(overlap_frames)
        except (TypeError, ValueError):
            kv = 3
        max_kv = min((nf - 1) // 8 + 1 for nf in clip_frames) - 1
        if kv < 1 or kv > max_kv:
            yield _precheck_reject(L("msg_chain_overlap_too_large", lang).format(kv=kv, maxkv=max_kv)), "", None
            return

        # --- V2V prechecks (zero API calls on violation; mirrors the API's
        # LTX checks: SourceVideoSpec's cap + validate_ltx_chain) ---
        upload_cfg = (config or {}).get("upload") or {}
        if mode == MODE_V2V:
            err = check_v2v_context(context_frames, clip_frames[0], lang, config)
            if err is not None:
                yield _precheck_reject(err), "", None
                return
            if not src_video:
                yield _precheck_reject(L("v2v_msg_video_required", lang)), "", None
                return
            allowed_exts = upload_cfg.get("allowed_video_extensions") or _FALLBACK_VIDEO_EXTS
            ext = Path(str(src_video)).suffix.lower()
            if ext not in [e.lower() for e in allowed_exts]:
                yield _precheck_reject(L("v2v_msg_bad_extension", lang).format(exts=", ".join(allowed_exts))), "", None
                return
            max_mb = upload_cfg.get("max_video_size_mb")
            if max_mb is None:
                max_mb = _FALLBACK_MAX_VIDEO_MB
            try:
                size_mb = os.path.getsize(str(src_video)) / (1024 * 1024)
            except OSError:
                size_mb = 0.0
            if size_mb > max_mb:
                yield _precheck_reject(L("v2v_msg_too_large", lang).format(limit=max_mb)), "", None
                return
            # The frozen source tail occupies clip 0's head — a start image on
            # clip 1 would conflict (server 422); reject before any upload.
            if enabled[0][2]:
                yield _precheck_reject(L("v2v_msg_image_conflict", lang)), "", None
                return

        # --- A2V prechecks (zero API calls on violation) ---
        if mode == MODE_A2V:
            if not src_audio:
                yield _precheck_reject(L("a2v_msg_audio_required", lang)), "", None
                return
            allowed_audio = upload_cfg.get("allowed_audio_extensions") or _FALLBACK_AUDIO_EXTS
            ext = Path(str(src_audio)).suffix.lower()
            if ext not in [e.lower() for e in allowed_audio]:
                yield _precheck_reject(L("a2v_msg_bad_extension", lang).format(exts=", ".join(allowed_audio))), "", None
                return
            max_audio_mb = upload_cfg.get("max_audio_size_mb")
            if max_audio_mb is None:
                max_audio_mb = _FALLBACK_MAX_AUDIO_MB
            try:
                size_mb = os.path.getsize(str(src_audio)) / (1024 * 1024)
            except OSError:
                size_mb = 0.0
            if size_mb > max_audio_mb:
                yield _precheck_reject(L("a2v_msg_too_large", lang).format(limit=max_audio_mb)), "", None
                return

        # Total-timeline geometry: same arithmetic as the API validator. For V2V
        # the frozen-head geometry (incl. the stage-2 tile-fit invariant) is
        # forwarded so the precheck matches the server's compute_chain_layout.
        err = check_chain_total(
            clip_frames, fps, kv, lang,
            source_context_px=int(context_frames) if mode == MODE_V2V else None,
            stage2_window=stage2_window or None,
        )
        if err is not None:
            yield _precheck_reject(err), "", None
            return

        # --- prompt-embedded <lora:...> tokens from the SHARED prompt (chain
        # LoRA). They resolve into GenerateChainRequest.loras, whose
        # strengths apply UNIFORMLY across the whole chain (every clip, every
        # stage — no per-clip strengths). Resolved + stripped here BEFORE any
        # upload, so an unknown token name aborts with zero upload/generate calls
        # (mirrors the Generate tab's 1c block). Only the SHARED prompt is
        # scanned — per-clip prompts are left as authored (out of scope).
        # GET /loras runs ONLY when a token is present, so a token-free prompt
        # makes no extra call and its payload carries no ``loras`` key. This
        # Chained-tab handler has no reference-video field of its own (the API
        # accepts GenerateChainRequest.reference_video_id on chains, but this
        # tab offers no upload for it), so a reference-video CONTROL token
        # (canny/pose/upscaler/depth) is left to the server's 422 (rendered via
        # format_api_error): LORA_REQUIRES_REFERENCE, or LORA_DEPTH_CHAIN_UNSUPPORTED
        # for a depth token on a >1-clip chain. ---
        send_prompt = prompt
        chain_loras: list[dict] = []
        if _LORA_TOKEN_RE.search(prompt or ""):
            try:
                lora_list = api.list_loras()
            except Exception as exc:
                yield _precheck_reject(L("lora_msg_list_failed", lang).format(err=exc)), "", None
                return
            known = [e.get("name") for e in (lora_list or [])
                     if isinstance(e, dict) and e.get("name")]
            send_prompt, chain_loras, lora_err = parse_prompt_loras(
                prompt, known, lang, skip_dynamic_variants=bool(dynamic_prompts_enabled))
            if lora_err is not None:
                yield _precheck_reject(lora_err), "", None
                return

        # --- clip-0 start image (only slot 1 can carry one) -> upload ---
        conditioning: list[dict] = []
        clip0_image = enabled[0][2]
        clip0_strength = enabled[0][3]
        if clip0_image:
            yield L("msg_uploading_keyframe", lang).format(i=1, n=1), "", None
            try:
                image_id = api.upload_image(clip0_image)
            except Exception as exc:
                yield L("msg_upload_failed", lang).format(err=exc), "", None
                return
            conditioning.append({
                "image_id": image_id, "frame_idx": 0,
                "strength": float(clip0_strength if clip0_strength is not None
                                  else KF_STRENGTH_DEFAULT),
            })

        # --- V2V/A2V source upload (after the keyframe image, mirroring the
        # generate flow's "reference video last" ordering) ---
        source_video_id: str | None = None
        source_audio_id: str | None = None
        if mode == MODE_V2V:
            yield L("v2v_msg_uploading", lang), "", None
            try:
                source_video_id = api.upload_video(str(src_video))
            except Exception as exc:
                yield L("msg_upload_failed", lang).format(err=exc), "", None
                return
        elif mode == MODE_A2V:
            yield L("a2v_msg_uploading", lang), "", None
            try:
                source_audio_id = api.upload_audio(str(src_audio))
            except Exception as exc:
                yield L("msg_upload_failed", lang).format(err=exc), "", None
                return

        # --- build payload (clips in slot order; per-clip prompt omitted when
        # blank; conditioning attached to clip 0 only) ---
        crop_output = None
        if crop_enabled and int(crop_w) > 0 and int(crop_h) > 0:
            crop_output = {"width": int(crop_w), "height": int(crop_h)}

        clips_payload: list[dict] = []
        for idx, (p, nf, _img, _strg) in enumerate(enabled):
            entry: dict = {"num_frames": int(nf)}
            if p and str(p).strip():
                entry["prompt"] = p
            if idx == 0 and conditioning:
                entry["conditioning_images"] = conditioning
            clips_payload.append(entry)

        payload = {
            "prompt": send_prompt,
            "negative_prompt": negative_prompt or "",
            "width": w,
            "height": h,
            "crop_output": crop_output,
            "frame_rate": fps,
            "num_inference_steps": 8,
            "guidance_scale": 1.0,
            "seed": int(seed),
            "pipeline": "distilled",
            "overlap_frames": kv,
            "overlap_strength": float(overlap_strength),
            "chunked_upsample": bool(chunked_upsample),
            "clips": clips_payload,
        }
        # Chain LoRA: the SHARED prompt's <lora:...> style/character
        # adapters, applied uniformly across the chain. Key added ONLY when
        # non-empty, so a token-free chain payload carries no ``loras`` key.
        if chain_loras:
            payload["loras"] = chain_loras
        # Source keys: only present in their mode, so a mode="none"
        # request carries neither source_video nor source_audio (frozen-API
        # discipline mirrored client-side).
        if mode == MODE_V2V:
            payload["source_video"] = {
                "video_id": source_video_id,
                "context_frames": int(context_frames),
            }
        elif mode == MODE_A2V:
            payload["source_audio"] = {"audio_id": source_audio_id}

        # NAG (additive): keys appended only when enabled, mirroring
        # build_a2v_chain_payload's discipline, so the NAG-off chain payload
        # carries none of the NAG/VSF keys.
        if nag_enabled:
            payload["nag_enabled"] = True
            payload["nag_scale"] = float(nag_scale)
            payload["nag_tau"] = float(nag_tau)
            payload["nag_alpha"] = float(nag_alpha)
            payload["neg_method"] = neg_method
            payload["vsf_scale"] = float(vsf_scale)

        # Acceleration (additive, conditional): appended AFTER the NAG/VSF block
        # and only for a non-default backend, mirroring the single-generate path
        # and build_a2v_chain_payload.
        if attention_backend != "sdpa":
            payload["attention_backend"] = attention_backend
        # Block-swap prefetch (additive, conditional): appended right after
        # attention_backend, only when it differs from BLOCK_SWAP_PREFETCH_DEFAULT,
        # mirroring the single-generate path and build_a2v_chain_payload (see
        # there for why "only when True" is unsafe when the server's own
        # default is on).
        if block_swap_prefetch != BLOCK_SWAP_PREFETCH_DEFAULT:
            payload["block_swap_prefetch"] = bool(block_swap_prefetch)
        # keep-resident (additive, conditional): same rule, against
        # KEEP_RESIDENT_DEFAULT.
        if keep_resident != KEEP_RESIDENT_DEFAULT:
            payload["keep_resident"] = bool(keep_resident)
        # fused GGUF dequantization kernel (additive, conditional): appended
        # after keep_resident, same rule, against
        # FUSED_GGUF_DEQUANT_KERNEL_DEFAULT.
        if fused_gguf_dequant_kernel != FUSED_GGUF_DEQUANT_KERNEL_DEFAULT:
            payload["fused_gguf_dequant_kernel"] = bool(fused_gguf_dequant_kernel)
        # vae_mode (additive, conditional): appended after
        # fused_gguf_dequant_kernel, same rule. Default "default" never
        # changes (owner ruling 0-11, Docs/PRUNAVAED_WORKORDER.md §0), so the
        # key rides only when the pruned decoder (PrunaVAED, "prune_vaed") is
        # selected.
        if vae_mode != "default":
            payload["vae_mode"] = vae_mode
        # keep-resident embeddings (additive, conditional): appended after
        # vae_mode, same rule, against KEEP_RESIDENT_EMBEDDINGS_DEFAULT.
        if keep_resident_embeddings != KEEP_RESIDENT_EMBEDDINGS_DEFAULT:
            payload["keep_resident_embeddings"] = bool(keep_resident_embeddings)
        # mp4 metadata embedding (additive, conditional): appended after
        # keep_resident_embeddings, same rule, against
        # EMBED_MP4_METADATA_DEFAULT.
        if embed_mp4_metadata != EMBED_MP4_METADATA_DEFAULT:
            payload["embed_mp4_metadata"] = bool(embed_mp4_metadata)
        # Stage-2 window (additive, conditional; VERIFICATION_LOG §116):
        # appended last and omitted at the default, like the WebUI
        # (chainUtils.ts), so a chain that never touches the dropdown carries
        # no stage2_window key.
        import chain_math   # function-local, like the other helpers here
        if stage2_window and stage2_window != chain_math.STAGE2_WINDOW_DEFAULT:
            payload["stage2_window"] = stage2_window
        # Spark-H3 (MiniMax H3, additive, conditional): appended after the
        # stage-2 window, the three keys only when on (spark_h3_payload).
        payload.update(spark_h3_payload(
            spark_h3, spark_h3_ratio_percent, spark_h3_full_steps))
        # Text encoder conditioning cache (additive, conditional): appended
        # last, only when on.
        payload.update(settings_rows_body(
            keep_text_conditioning=keep_text_conditioning))
        # Dynamic Prompts (additive, conditional): right after the Settings
        # keys, none of them while it is off.
        payload.update(dynamic_prompts_fields(
            dynamic_prompts_enabled, dynamic_prompts_link_seed,
            dynamic_prompts_write_template))

        try:
            resp = api.generate_chain(payload)
        except Exception as exc:
            yield L("msg_generate_failed", lang).format(err=exc), "", None
            return
        if resp.status_code == 409:
            yield L("msg_job_busy", lang), "", None
            return
        if resp.status_code >= 400:
            try:
                err_body: object = resp.json()
            except Exception:
                err_body = resp.text
            yield format_api_error(err_body, lang), "", None
            return
        job_id = resp.json()["job_id"]

        yield L("msg_chain_started", lang).format(n=len(clips_payload), job_id=job_id), job_id, None

        # poll — shared with the generate flow (cadence from Settings).
        yield from _poll_job_until_done(api, job_id, lang, interval, timeout_s)

    return generate_chain


# --------------------------------------------------------------------------- #
# V2V join flow ("Create joined version" button). Separate from the chain flow:
# joining is a POST-completion, GPU-free server-side ffmpeg step
# (POST /jobs/{id}/join), so it hangs off the finished job id rather than the
# generation generator. Yields (message, joined_video_path) pairs.
#
# Per the approved UI decision the checkbox is a two-way switch — "create the
# smoothed joined version" vs "don't" — so the GUI only ever calls the
# server's default smoothed join (``audio_smoothing`` left at its JoinRequest
# default); the API's hard-concat variant is never sent from here.
# --------------------------------------------------------------------------- #
def make_join_handler(api: ApiClient, lang: str = _DEFAULT_LANG):
    default_lang = lang

    def join(job_id, smoothing_enabled, crossfade_ms=None, ui_lang=None):
        lang = ui_lang or default_lang
        job_id = str(job_id).strip() if job_id else ""
        if not job_id:
            yield L("v2v_msg_no_job", lang), None
            return
        if not smoothing_enabled:
            yield L("v2v_msg_join_disabled", lang), None
            return

        # The crossfade-length Dropdown (``v2v_crossfade`` in ui.py) rides along
        # as JoinRequest.handle_crossfade_ms; None / junk falls back to the
        # server default (that field's default) by simply omitting the field.
        payload: dict = {}
        try:
            if crossfade_ms is not None:
                payload["handle_crossfade_ms"] = int(crossfade_ms)
        except (TypeError, ValueError):
            payload = {}

        yield L("v2v_msg_joining", lang), None
        try:
            resp = api.join_job(job_id, payload or None)
        except Exception as exc:
            yield L("v2v_msg_join_failed", lang).format(err=exc), None
            return
        if resp.status_code >= 400:
            try:
                err_body: object = resp.json()
            except Exception:
                err_body = resp.text
            yield format_api_error(err_body, lang), None
            return
        info = resp.json()

        try:
            video = api.fetch_joined(job_id)
        except Exception as exc:
            yield L("v2v_msg_join_failed", lang).format(err=exc), None
            return
        yield L("v2v_msg_join_done", lang).format(
            mode=info.get("join_mode", ""), job_id=job_id), video

    return join


# --------------------------------------------------------------------------- #
# Settings-tab helpers.
# --------------------------------------------------------------------------- #
def _resolve_poll(poll_interval, poll_timeout_min):
    """Resolve the (interval_s, timeout_s) pair from the Settings gr.Number
    inputs, falling back to 1s / 120min when unset or invalid."""
    try:
        interval = float(poll_interval) if poll_interval else 1.0
        if interval <= 0:
            interval = 1.0
    except (TypeError, ValueError):
        interval = 1.0
    try:
        timeout_min = float(poll_timeout_min) if poll_timeout_min else 120.0
        if timeout_min <= 0:
            timeout_min = 120.0
    except (TypeError, ValueError):
        timeout_min = 120.0
    return interval, timeout_min * 60.0


# Terminal states whose jobs "Delete all finished jobs" removes (the DELETE
# endpoint drops a terminal job + its output dir; active jobs are left alone).
_FINISHED_STATES = ("completed", "failed", "cancelled")


# --------------------------------------------------------------------------- #
# Settings tab: /config fetch + automatic retry. A failed fetch comes back as
# a warning instead of being swallowed into ``{}``: a single fetch that raced
# server startup or hit a transient error would otherwise leave the
# Settings-tab comfort-limit table (and preset/adapter choices) empty with no
# error and no retry, indistinguishable from "still loading". These two
# module-level helpers (mirroring ``delete_finished_jobs`` below: take the
# ApiClient explicitly, no Gradio runtime needed) are shared by ui.py's
# page-load handler, the manual Refresh button, and the gr.Timer armed after
# a failed page load, so all three share IDENTICAL failure semantics.
# --------------------------------------------------------------------------- #

# Automatic retry attempts (via the Settings-tab gr.Timer) before giving up and
# pointing the user at the manual Refresh button instead of retrying forever
# in the background against a persistently-dead server.
CONFIG_RETRY_MAX_ATTEMPTS = 5


def fetch_config_safe(api: ApiClient, lang: str = _DEFAULT_LANG) -> tuple[dict | None, str | None]:
    """Fetch /config; returns ``(cfg, None)`` on success or ``(None, warning)``
    on failure. Never raises and never guesses at a fallback config -- the
    caller decides what to do with a ``None`` cfg (the safe default is: keep
    whatever was already displayed, do NOT clobber it with ``{}``)."""
    try:
        return api.get_config(), None
    except Exception as exc:
        return None, L("warn_config_load_failed", lang).format(err=exc)


def on_config_retry_tick(api: ApiClient, attempt: int,
                          lang: str = _DEFAULT_LANG) -> tuple[dict | None, str | None, int, bool]:
    """One tick of the Settings-tab auto-retry timer (armed after a failed
    page-load /config fetch). Returns
    ``(cfg_or_none, warning_or_none, next_attempt, keep_retrying)``:

    * success               -> ``(cfg, None, attempt, False)`` -- stop the timer.
    * failure, budget left  -> ``(None, transient_msg, attempt + 1, True)`` --
      keep ticking (no gr.Warning here; the caller only surfaces the initial
      failure and the final exhaustion, not every silent retry).
    * failure, exhausted    -> ``(None, final_msg, attempt + 1, False)`` --
      stop and tell the user to use the manual Refresh button instead.
    """
    cfg, err = fetch_config_safe(api, lang)
    if err is None:
        return cfg, None, attempt, False
    next_attempt = attempt + 1
    if next_attempt >= CONFIG_RETRY_MAX_ATTEMPTS:
        final_msg = L("warn_config_retry_exhausted", lang).format(
            err=err, n=CONFIG_RETRY_MAX_ATTEMPTS)
        return None, final_msg, next_attempt, False
    return None, err, next_attempt, True


def delete_finished_jobs(api: ApiClient, lang: str = _DEFAULT_LANG) -> str:
    """Client-side "delete all finished jobs": list /jobs and DELETE every job in
    a terminal state (NO new endpoint). Returns a localized count message."""
    try:
        jobs = api.list_jobs()
    except Exception as exc:
        return L("msg_purge_failed", lang).format(err=exc)
    deleted = 0
    for job in jobs or []:
        if not isinstance(job, dict):
            continue
        if job.get("status") in _FINISHED_STATES:
            job_id = job.get("job_id")
            if not job_id:
                continue
            try:
                api.delete_job(job_id)
                deleted += 1
            except Exception:
                # Best-effort: a job may have been removed between list + delete.
                continue
    return L("msg_purge_done", lang).format(n=deleted)


# --------------------------------------------------------------------------- #
# Model management (Settings tab "Models" section). Standalone handlers,
# separate from the shared generate/chain flows and _poll_job_until_done
# above (model load is a synchronous POST, not a polled job).
# --------------------------------------------------------------------------- #

def fetch_models_safe(api: ApiClient, lang: str = _DEFAULT_LANG) -> tuple[dict | None, str | None]:
    """Fetch GET /models; ``(models_json, None)`` on success or
    ``(None, warning)`` on failure. Mirrors :func:`fetch_config_safe`: never
    raises and never invents a fallback — the caller keeps the dropdowns
    as-is when the fetch fails."""
    try:
        return api.get_models(), None
    except Exception as exc:
        return None, L("model_fetch_failed", lang).format(err=exc)


def load_selected_models(api: ApiClient, transformer: str | None, text_encoder: str | None,
                         video_vae: str | None, audio: str | None,
                         lang: str = _DEFAULT_LANG,
                         base_model: str | None = None) -> str:
    """POST /pipeline/load with the four dropdown selections.

    Returns a localized status line for the Models-section status box. An
    empty/None dropdown value falls back to ``"default"`` (the server-side
    always-safe entry). REST errors are rendered through
    :func:`gradio_ui.formatting.format_api_error` so the model-management
    codes (MODEL_NOT_FOUND / MODEL_FILE_MISSING / MODEL_INCOMPATIBLE /
    JOB_BUSY / PIPELINE_LOAD_FAILED) each get their actionable hint.

    ``base_model`` is the base-model dropdown's current id (multi-engine axis).
    It is passed straight through — an empty/None value simply omits the key,
    and re-sending the base model the server is already on is a no-op there."""
    models = {
        "transformer": transformer or MODEL_DEFAULT,
        "text_encoder": text_encoder or MODEL_DEFAULT,
        "video_vae": video_vae or MODEL_DEFAULT,
        "audio": audio or MODEL_DEFAULT,
    }
    try:
        resp = api.load_pipeline_models(models, base_model or None)
    except httpx.HTTPStatusError as exc:
        try:
            body: object = exc.response.json()
        except Exception:
            body = exc.response.text
        return L("model_load_failed", lang).format(err=format_api_error(body, lang))
    except Exception as exc:
        return L("model_load_failed", lang).format(err=exc)
    active = resp.get("models") or models
    summary = ", ".join(
        f"{category}={active.get(category, MODEL_DEFAULT)}" for category in MODEL_CATEGORIES
    )
    return L("model_load_ok", lang).format(models=summary)


# --------------------------------------------------------------------------- #
# MP4 Info tab: read the generation conditions back out of an mp4's
# ``comment`` tag via POST /utils/mp4-info. The gr.File component hands over a
# server-local path (Gradio's upload cache), which is what the loopback-only
# endpoint expects.
# --------------------------------------------------------------------------- #
def make_mp4_info_handler(api: ApiClient, lang: str = _DEFAULT_LANG):
    default_lang = lang

    def mp4_info(path, ui_lang=None) -> str:
        """Return the textbox content for the dropped file:

        * no file (the File component was cleared) -> ``""``
        * ``comment`` present -> the string as-is (already formatted JSON)
        * ``comment`` null -> the localized "not found" message
        * REST error -> :func:`format_api_error` (the localized ``apierr_*``
          hint for MEDIA_NOT_FOUND / MEDIA_UNREADABLE / LOCAL_ONLY, plus the
          envelope's ``detail`` when present)
        * transport error -> the exception text
        """
        lang_now = ui_lang or default_lang
        if not path:
            return ""
        try:
            body = api.mp4_info(str(path))
        except httpx.HTTPStatusError as exc:
            try:
                err_body: object = exc.response.json()
            except Exception:
                err_body = exc.response.text
            return format_api_error(err_body, lang_now)
        except Exception as exc:
            return str(exc)
        comment = body.get("comment") if isinstance(body, dict) else None
        if comment is None:
            return L("mp4info_not_found", lang_now)
        return comment

    return mp4_info

