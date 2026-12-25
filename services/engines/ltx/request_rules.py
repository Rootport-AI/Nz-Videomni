"""The per-family numeric request rules, and LTX's own table (2.3 and 2.5 share it).

WHY THIS EXISTS. ``GenerateRequest`` (api/models.py) is validated when the body
arrives, before anything knows which base model will run it. The rules that
are true of EVERY engine (shapes, the cross-field checks of IC-LoRA / NAG /
outpaint / inpaint / Alpha Gen, the schema-wide ranges) stay there. The rules
that are a fact about ONE engine family — the frame grid, the spatial
multiple, the fps, the step count, the shifts and where a keyframe may sit —
live in a table each
family's adapter declares as ``REQUEST_RULES``, and are applied once the
active family is known: ``services.engines.validate_for_family``, called from
api/generate.py right after ``reject_unsupported`` (and from
api/generate_alpha.py; Docs/MULTI_ENGINE_DESIGN.md §7).

The same table is what ``GET /models`` publishes as a base model's
``constraints`` (:meth:`RequestRules.constraints`), so the screens read the
rule from the one place the server enforces it.

ONE PLACE FOR ``None``. ``num_inference_steps`` (and the two shifts) default to
``None`` on the schema, meaning "this family's default". :meth:`RequestRules.fill_defaults`
writes the family default back into the request before it is checked, so every
later reader (the mock, the job log line, the adapters, metadata.json, the mp4
recipe) sees a number (an LTX job records ``8``).

LTX'S MESSAGES ARE THE ONES ITS CLIENTS ALREADY PARSE: "width must be a
multiple of 64", "num_frames must be 8n+1", "distilled pipeline requires
num_inference_steps=8" ..., in a 422 shaped exactly like pydantic's
(``api.errors.request_validation_failed``).

This module imports nothing from api.models at module scope, because
api.models imports the schema-wide bounds below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only
    from api.models import ConditioningImage, GenerateRequest

# --------------------------------------------------------------------------- #
# schema-wide bounds (GenerateRequest's Field reads these)
# --------------------------------------------------------------------------- #
#
# The widest range ANY family accepts. They are LTX's own numbers (LTX is the
# widest family on all four), declared here so the Field bounds and the LTX
# table below are one number each rather than two copies.

#: Smallest ``num_frames`` the schema accepts (LTX: 8*1+1).
NUM_FRAMES_MIN = 9
#: Largest ``num_frames`` the schema accepts — 20 s at 24 fps (8*60+1). MiniMax H3's
#: largest 17n+5 count happens to be the same number (17*28+5).
NUM_FRAMES_MAX = 481
#: ``frame_rate`` range the schema accepts.
FRAME_RATE_MIN = 1.0
FRAME_RATE_MAX = 60.0


@dataclass(frozen=True)
class SamplingRange:
    """One sampling knob a family exposes (a slider on the screens)."""

    min: float
    max: float
    step: float
    default: float

    def as_dict(self) -> dict:
        return {"min": self.min, "max": self.max, "step": self.step, "default": self.default}


@dataclass(frozen=True)
class ReferenceLimits:
    """Limits of the Reference (Ref2VA) inputs, published as ``constraints["reference"]``.

    ``POST /generate`` enforces the counts and the slot ranges
    (:meth:`RequestRules.violation`: at most ``max_images`` pictures,
    ``max_videos`` videos, ``max_audios`` audios and ``max_total`` in all; each
    kind's ``slot`` within 1..its own maximum). The seconds are NOT checked:
    ``video_total_sec`` / ``audio_total_sec`` are for the screens, which send the
    cut as each card's ``max_sec``, and the engine stops at them anyway.
    ``clip_min_sec`` is the recommended minimum length: below it the screens
    only warn, nothing rejects.
    """

    max_images: int
    max_videos: int
    max_audios: int
    max_total: int
    video_total_sec: float
    audio_total_sec: float
    clip_min_sec: float

    def as_dict(self) -> dict:
        return {
            "max_images": self.max_images,
            "max_videos": self.max_videos,
            "max_audios": self.max_audios,
            "max_total": self.max_total,
            "video_total_sec": self.video_total_sec,
            "audio_total_sec": self.audio_total_sec,
            "clip_min_sec": self.clip_min_sec,
        }


@dataclass(frozen=True)
class LatentAnchorLimits:
    """The latent anchor's settings (``POST /generate/chain``'s ``latent_anchor``,
    MiniMax H3, 台帳 §1-308), published as ``constraints["chain"]["latent_anchor"]``.

    ``strength`` / ``cap_contrast_pct`` / ``cap_color_pct`` are fixed ranges
    (sliders). The other two depend on the clips, so only their rule is
    published: ``ramp_end_frame`` runs from ``ramp_min`` to ``F - ramp_max_margin``
    (F = the shortest clip from ``clips[1]`` on, or ``clips[0]`` alone; never
    below ``ramp_min``), its default ``ramp_default`` clamped into that range;
    the anchor window sits on ``window_step`` frames of ``clips[0]`` (its end
    may also be the clip's last frame), is at least ``window_min_frames``
    long, and is the whole clip when ``clips[0]`` is under
    ``window_fixed_below`` frames. ``formula_version`` is the correction's
    formula (``metadata.h3.latent_anchor.formula_version``). The adapter
    builds it from ``h3_chain_math``'s constants, the rule it enforces.
    ``ramp_min`` / ``ramp_max_margin`` are the values of the default 22-frame
    overlap O; in general they are ``O + 1`` and ``O``.
    """

    strength: SamplingRange
    cap_contrast_pct: SamplingRange
    cap_color_pct: SamplingRange
    ramp_min: int
    ramp_default: int
    ramp_max_margin: int
    window_step: int
    window_min_frames: int
    window_fixed_below: int
    formula_version: int

    def as_dict(self) -> dict:
        return {
            "strength": self.strength.as_dict(),
            "cap_contrast_pct": self.cap_contrast_pct.as_dict(),
            "cap_color_pct": self.cap_color_pct.as_dict(),
            "ramp_end_frame": {
                "min": self.ramp_min,
                "default": self.ramp_default,
                "max_margin": self.ramp_max_margin,
            },
            "anchor_window": {
                "step": self.window_step,
                "min_frames": self.window_min_frames,
                "fixed_below": self.window_fixed_below,
            },
            "formula_version": self.formula_version,
        }


@dataclass(frozen=True)
class RequestRules:
    """One family's numeric rules for a single ``POST /generate``.

    ``frames_step`` / ``frames_offset``: ``num_frames`` must be
    ``frames_step * n + frames_offset``, within ``frames_min``..``frames_max``.
    ``sampling`` is ``None`` when the family exposes no sampling knob (LTX:
    the distilled schedule is fixed), otherwise the knobs by request field
    name; ``default_steps`` is what an omitted ``num_inference_steps`` becomes.
    ``extra`` is a family-specific check that does not fit the table (LTX's
    distilled pipeline), returning the message of the first violation.
    ``flag_defaults`` is this family's default for each boolean request field
    whose schema default is ``None`` ("the family's default"), written back by
    :meth:`fill_defaults`; it is not published by :meth:`constraints` (the
    screens hold their own mirror). Empty for a family that declares none.
    ``keyframe_step`` / ``keyframe_offset``: where a keyframe other than the
    start frame (``frame_idx`` 0) may sit — ``keyframe_step * n +
    keyframe_offset`` — applied by :meth:`normalize_keyframes` and published
    by :meth:`constraints` so the screens draw the same grid.
    ``keyframe_strength_default`` is what an omitted keyframe ``strength``
    becomes; ``None`` for a family without the notion (the field stays
    ``None``). Like ``flag_defaults`` it is not published.
    ``prompt_token_limit`` is the text encoder's prompt length in tokens
    (the rest is cut off without a word), published for the screens' token
    counter and never enforced here; ``None`` when not confirmed (the counter
    then shows the count alone).
    ``source_audio_strength`` is the range of a single ``POST /generate``'s
    ``source_audio.strength`` (single-generate A2V), published as
    ``constraints["source_audio"]`` so the screens know the family takes the
    field at all; ``None`` for a family that refuses it (LTX: its A2V is the
    chain's), and then the key is left out of :meth:`constraints` entirely.
    The 0..1 bound itself is the schema's.
    ``reference`` is the upper limits of the Reference (Ref2VA) inputs, published
    as ``constraints["reference"]`` for the screens; its counts and slot ranges
    are also enforced by :meth:`violation`. ``None`` for a family without them
    (LTX: its ``reject_unsupported`` refuses ``references`` first), and then the
    key is left out and nothing is checked.
    ``chain_overlap_frames`` is the default overlap (pixel frames) of a family
    whose ``POST /generate/chain`` carries the previous clip's tail over as the
    next clip's fixed head (MiniMax H3: 22, also the length of a retake's fixed
    head and tail), published as ``constraints["chain"]["overlap_frames"]`` so
    the Chained screen draws that chain (no blend controls) from the server's
    word. ``None`` for a family without it (LTX: its overlap is the request's
    ``overlap_frames``), and then ``constraints["chain"]`` is left out entirely.
    ``chain_overlap_pixel_frames`` / ``chain_context_frames`` are the choices of
    ``POST /generate/chain``'s ``overlap_pixel_frames`` and
    ``source_video.context_frames`` on that family (min, max, step, default),
    published inside the chain key as ``overlap_pixel_frames`` and
    ``source_video.context_frames``. Not applied here (the family's chain
    validation is).
    ``retake_audio_strength`` is the range of ``POST /generate/chain``'s
    ``retake.audio_strength`` (MiniMax H3), published as
    ``constraints["retake"]``; its ``default`` is what an omitted value becomes
    (written back by the family's chain validation). ``None`` for a family that
    refuses the field (LTX: its retake audio is ``regenerate_audio``), and then
    the key is left out entirely. The 0..1 bound itself is the schema's.
    ``chain_source_audio_strength`` is the range of ``POST /generate/chain``'s
    ``clips[i].source_audio.strength`` (a chain clip's own A2V, MiniMax H3,
    台帳 §1-120), published inside the chain key as
    ``constraints["chain"]["source_audio"]``. ``None`` for a family without
    it (LTX refuses the field), and then the inner key is left out.
    ``chain_latent_anchor`` is the rule of ``POST /generate/chain``'s
    ``latent_anchor`` (MiniMax H3's colour-creep correction, 台帳 §1-308;
    :class:`LatentAnchorLimits`), published inside the chain key as
    ``constraints["chain"]["latent_anchor"]``: the operation panel shows its
    accordion only when the key is there. Not applied here (the family's chain
    validation is). ``None`` for a family without it (LTX refuses the field),
    and then the inner key is left out.
    ``outpaint_audio_strength`` / ``outpaint_blend_dilation`` are the ranges of
    a single ``POST /generate``'s ``outpaint.audio_strength`` and
    ``outpaint.blend_dilation_stage1`` (MiniMax H3's Outpainting, 台帳 §1-125),
    published together as ``constraints["outpaint"]``; their ``default`` is
    what an omitted value becomes (written back by the family's
    ``validate_request``). ``None`` for a family whose Outpainting takes
    neither (LTX: its audio is ``freeze_source_audio``, its blend the 5 / 2
    pair the schema holds), and then the key is left out entirely; its
    presence is the operation panel's signal for the H3 form.
    ``inpaint_audio_strength`` / ``inpaint_blend_dilation`` are the same pair
    for a single ``POST /generate``'s ``inpaint.audio_strength`` and
    ``inpaint.blend_dilation_stage1`` (MiniMax H3's Inpainting, 台帳 §1-124),
    published together as ``constraints["inpaint"]`` by the same rule (LTX:
    ``None``, its Inpainting has no audio Strength and keeps the 5 / 2 pair;
    the key's presence is the operation panel's signal for the H3 form).
    ``pi_h3`` is, per choice of a single ``POST /generate``'s ``pi_h3`` other
    than "off", the sampling values that choice runs with
    (``{"num_inference_steps", "shift_video", "shift_audio"}``; MiniMax H3's
    pi-H3), published as ``constraints["pi_h3"]`` so the screens show and send
    nothing of their own. It is not applied here: the family's adapter fills
    and checks the three values before :meth:`fill_defaults` runs. ``None`` for
    a family without pi-H3 (LTX refuses the field), and then the key is left
    out entirely.
    """

    frames_step: int
    frames_offset: int
    frames_min: int
    frames_max: int
    dimension_multiple: int
    frame_rate_min: float
    frame_rate_max: float
    default_steps: int
    sampling: dict[str, SamplingRange] | None = None
    extra: Callable[["GenerateRequest"], str | None] | None = field(default=None, compare=False)
    flag_defaults: dict[str, bool] = field(default_factory=dict)
    keyframe_step: int = 1
    keyframe_offset: int = 0
    keyframe_strength_default: float | None = None
    prompt_token_limit: int | None = None
    source_audio_strength: SamplingRange | None = None
    reference: ReferenceLimits | None = None
    chain_overlap_frames: int | None = None
    chain_overlap_pixel_frames: SamplingRange | None = None
    chain_context_frames: SamplingRange | None = None
    retake_audio_strength: SamplingRange | None = None
    chain_source_audio_strength: SamplingRange | None = None
    chain_latent_anchor: LatentAnchorLimits | None = None
    outpaint_audio_strength: SamplingRange | None = None
    outpaint_blend_dilation: SamplingRange | None = None
    inpaint_audio_strength: SamplingRange | None = None
    inpaint_blend_dilation: SamplingRange | None = None
    pi_h3: dict[str, dict[str, float]] | None = None

    # ------------------------------------------------------------ publishing

    def constraints(self) -> dict:
        """The ``constraints`` block ``GET /models`` publishes for a base model."""
        published = {
            "num_frames": {
                "step": self.frames_step,
                "offset": self.frames_offset,
                "min": self.frames_min,
                "max": self.frames_max,
            },
            "dimension_multiple": self.dimension_multiple,
            "frame_rate": {"min": self.frame_rate_min, "max": self.frame_rate_max},
            "sampling": (
                None
                if self.sampling is None
                else {name: knob.as_dict() for name, knob in self.sampling.items()}
            ),
            "keyframes": {"step": self.keyframe_step, "offset": self.keyframe_offset},
            "prompt_token_limit": self.prompt_token_limit,
        }
        # Only a family that takes single-generate A2V publishes the key, so a
        # family that refuses it (LTX) publishes the same block as before.
        if self.source_audio_strength is not None:
            published["source_audio"] = {"strength": self.source_audio_strength.as_dict()}
        if self.reference is not None:
            published["reference"] = self.reference.as_dict()
        # Only a family whose chain carries the previous clip's tail over
        # (MiniMax H3) publishes the key.
        if self.chain_overlap_frames is not None:
            chain: dict = {"overlap_frames": self.chain_overlap_frames}
            if self.chain_overlap_pixel_frames is not None:
                chain["overlap_pixel_frames"] = self.chain_overlap_pixel_frames.as_dict()
            if self.chain_context_frames is not None:
                chain["source_video"] = {"context_frames": self.chain_context_frames.as_dict()}
            # Only a family whose chain clips take their own A2V (MiniMax H3)
            # adds the inner key: the operation panel opens its distribution on it.
            if self.chain_source_audio_strength is not None:
                chain["source_audio"] = {"strength": self.chain_source_audio_strength.as_dict()}
            # Only a family with the latent anchor (MiniMax H3) adds this inner
            # key: the operation panel shows its accordion on it.
            if self.chain_latent_anchor is not None:
                chain["latent_anchor"] = self.chain_latent_anchor.as_dict()
            published["chain"] = chain
        # Only a family whose retake takes an audio Strength (MiniMax H3)
        # publishes the key, so LTX publishes the same block as before.
        if self.retake_audio_strength is not None:
            published["retake"] = {"audio_strength": self.retake_audio_strength.as_dict()}
        # Only a family whose Outpainting takes an audio Strength and a
        # published feather default (MiniMax H3) publishes the key, so LTX
        # publishes the same block as before.
        if self.outpaint_audio_strength is not None and self.outpaint_blend_dilation is not None:
            published["outpaint"] = {
                "audio_strength": self.outpaint_audio_strength.as_dict(),
                "blend_dilation_stage1": self.outpaint_blend_dilation.as_dict(),
            }
        # Inpainting, by the same rule (MiniMax H3 only; LTX publishes the
        # same block as before).
        if self.inpaint_audio_strength is not None and self.inpaint_blend_dilation is not None:
            published["inpaint"] = {
                "audio_strength": self.inpaint_audio_strength.as_dict(),
                "blend_dilation_stage1": self.inpaint_blend_dilation.as_dict(),
            }
        # Only a family with pi-H3 (MiniMax H3) publishes the key, so LTX
        # publishes the same block as before.
        if self.pi_h3 is not None:
            published["pi_h3"] = {choice: dict(values) for choice, values in self.pi_h3.items()}
        return published

    # ------------------------------------------------------------ enforcing

    def fill_defaults(self, request: "GenerateRequest") -> None:
        """Write this family's defaults over every ``None`` the rules own.

        The keyframes' ``strength`` is NOT filled here but by
        :meth:`normalize_keyframes`, which runs after :meth:`violation`
        (snapping needs a ``num_frames`` already known to be valid) and also
        serves LTX's chain rules (services/engines/ltx/chain_rules.py), which
        do not call this method. MiniMax H3's chain does call it
        (``validate_chain`` in its adapter, after marking an omitted
        ``num_inference_steps`` as ``None``), for the steps, the shifts and
        VRAM 16GB mode.
        """
        if request.num_inference_steps is None:
            request.num_inference_steps = self.default_steps
        for name, knob in (self.sampling or {}).items():
            if getattr(request, name) is None:
                default = knob.default
                setattr(request, name, int(default) if name == "num_inference_steps" else float(default))
        for name, default in self.flag_defaults.items():
            if getattr(request, name) is None:
                setattr(request, name, bool(default))

    def violation(self, request: "GenerateRequest") -> str | None:
        """The message of the first rule ``request`` breaks, or ``None``.

        First offender wins (as in the adapters' reject tables), in a fixed
        order: width, height, the frame grid, the frame range, the frame rate,
        the sampling knobs, the reference counts and slots, then the family's
        own extra check.
        """
        m = self.dimension_multiple
        if request.width % m != 0:
            return f"width must be a multiple of {m}"
        if request.height % m != 0:
            return f"height must be a multiple of {m}"
        if (request.num_frames - self.frames_offset) % self.frames_step != 0:
            return f"num_frames must be {self.frames_step}n+{self.frames_offset}"
        if not self.frames_min <= request.num_frames <= self.frames_max:
            return f"num_frames must be between {self.frames_min} and {self.frames_max}"
        if not self.frame_rate_min <= request.frame_rate <= self.frame_rate_max:
            if self.frame_rate_min == self.frame_rate_max:
                return f"frame_rate must be {self.frame_rate_min:g}"
            return (
                f"frame_rate must be between {self.frame_rate_min:g} "
                f"and {self.frame_rate_max:g}"
            )
        for name, knob in (self.sampling or {}).items():
            value = getattr(request, name)
            if value is not None and not knob.min <= value <= knob.max:
                return f"{name} must be between {knob.min:g} and {knob.max:g}"
        if self.reference is not None:
            message = self._reference_violation(request)
            if message is not None:
                return message
        if self.extra is not None:
            return self.extra(request)
        return None

    def _reference_violation(self, request: "GenerateRequest") -> str | None:
        """The first count or slot-range violation of ``request.references``.

        Per kind first (pictures, videos, audios), then the total. The seconds
        are not checked (see :class:`ReferenceLimits`).
        """
        limits = self.reference
        assert limits is not None
        per_kind = (
            ("picture", limits.max_images),
            ("video", limits.max_videos),
            ("audio", limits.max_audios),
        )
        for kind, most in per_kind:
            refs = [ref for ref in request.references if ref.kind == kind]
            if len(refs) > most:
                return f"at most {most} {kind} references are supported"
            for ref in refs:
                if ref.slot > most:
                    return f"the {kind} reference slot must be between 1 and {most}"
        if len(request.references) > limits.max_total:
            return f"at most {limits.max_total} references are supported in all"
        return None

    def normalize_keyframes(
        self,
        images: Sequence["ConditioningImage"],
        num_frames: int,
        *,
        where: str = "",
        lower: int = 0,
    ) -> str | None:
        """Snap one request's keyframes onto this family's grid, in place.

        Returns the message of the first violation (two keyframes on one
        position), or ``None``. ``where`` is the prefix the chain request puts
        on its messages (``clips[i]: ``).

        ``lower`` (0, or a grid point no later than the last placeable one) is
        the first position a keyframe may take: a chain's clip 1 and later
        start with the frames carried over from the previous clip, and any
        position among those, 0 included, moves up to ``lower``.

        With ``lower`` 0, ``frame_idx`` 0 is the start frame and stays 0. Any
        other position snaps DOWN onto ``keyframe_step * n + keyframe_offset``
        and is clamped into the smallest grid point above 0 (or ``lower``) ..
        the last grid point that still has a full step before ``num_frames``
        (the screens' last placeable position). LTX (8, 1): ``(f-1)//8*8+1``
        clamped to ``1..num_frames-8`` — frame_idx is LTX's RAW PIXEL RoPE
        offset into the guide path, so it must be a latent-frame START pixel
        (ComfyUI's LTXVAddGuide convention). MiniMax H3 (1, 0): every frame
        ``1..num_frames-1`` stays as it is, and a larger one becomes
        ``num_frames-1``.

        The snapped ``frame_idx`` is written back, and so is the family's
        ``keyframe_strength_default`` over a ``None`` strength. The count cap
        (``MAX_CONDITIONING_IMAGES``) is not a family fact and stays on the
        schema.
        """
        step, offset = self.keyframe_step, self.keyframe_offset
        first = max(lower, offset if offset > 0 else step)
        last = (num_frames - offset) // step * step + offset - step

        claimed_by: dict[int, int] = {}  # snapped position -> the raw frame_idx that took it first
        for image in images:
            raw = image.frame_idx
            if raw == 0 and lower == 0:
                snapped = 0
            else:
                snapped = max(first, min((raw - offset) // step * step + offset, last))

            if snapped in claimed_by:
                if snapped == 0:
                    return (
                        f"{where}two conditioning images at frame_idx 0 "
                        "(the start frame can only be set once)"
                    )
                return (
                    f"{where}conditioning_images: frame_idx {claimed_by[snapped]} and "
                    f"{raw} both snap to frame {snapped} (positions must be distinct)"
                )

            claimed_by[snapped] = raw
            image.frame_idx = snapped
            if image.strength is None and self.keyframe_strength_default is not None:
                image.strength = self.keyframe_strength_default
        return None


# --------------------------------------------------------------------------- #
# LTX (2.3 and 2.5)
# --------------------------------------------------------------------------- #

#: The distilled schedule's fixed step count (and LTX's default for an omitted
#: ``num_inference_steps``).
LTX_DISTILLED_STEPS = 8


def _ltx_distilled(request: "GenerateRequest") -> str | None:
    """The distilled pipeline runs exactly 8 steps without CFG."""
    if request.pipeline == "distilled":
        if request.num_inference_steps != LTX_DISTILLED_STEPS:
            return f"distilled pipeline requires num_inference_steps={LTX_DISTILLED_STEPS}"
        if request.guidance_scale != 1.0:
            return "distilled pipeline requires guidance_scale=1.0"
    return None


def _ltx_outpaint_fields(request: "GenerateRequest") -> str | None:
    """MiniMax H3's two Outpainting fields are not LTX's (台帳 §1-125).

    Refused here rather than in the reject table: a reject-table name is
    always published in ``unsupported_features``, and the Outpainting feature
    itself runs on LTX (the same reasoning as a retake's ``audio_strength``,
    services/engines/ltx/chain_rules.py).
    """
    op = request.outpaint
    if op is None:
        return None
    if op.source_video_id is not None:
        return (
            "outpaint.source_video_id is only accepted by MiniMax H3; "
            "on this family send the source video as reference_video_id"
        )
    if op.audio_strength is not None:
        return (
            "outpaint.audio_strength is only accepted by MiniMax H3; "
            "on this family the source audio is set with outpaint.freeze_source_audio"
        )
    return None


def _ltx_inpaint_fields(request: "GenerateRequest") -> str | None:
    """MiniMax H3's two Inpainting fields are not LTX's (台帳 §1-124), refused
    here for the reason :func:`_ltx_outpaint_fields` gives (the Inpainting
    feature itself runs on LTX)."""
    ipx = request.inpaint
    if ipx is None:
        return None
    if ipx.source_video_id is not None:
        return (
            "inpaint.source_video_id is only accepted by MiniMax H3; "
            "on this family send the source video as reference_video_id"
        )
    if ipx.audio_strength is not None:
        return (
            "inpaint.audio_strength is only accepted by MiniMax H3; "
            "on this family Inpainting takes no audio Strength"
        )
    return None


def _ltx_extra(request: "GenerateRequest") -> str | None:
    """LTX's family checks that do not fit the table: the Outpainting fields
    first, then the Inpainting fields, then the distilled pipeline."""
    return _ltx_outpaint_fields(request) or _ltx_inpaint_fields(request) or _ltx_distilled(request)


#: LTX's rules. 64 is the two-stage distilled pipeline's spatial multiple
#: (stage 1 at half size through a 32px VAE); a non-64 display size is
#: ``crop_output``'s job. 8n+1 is the causal VAE's frame grid, and a keyframe
#: other than the start frame sits on a latent-frame start pixel (8n+1 too).
#: The prompt token limit 1024 (BOS included) is the pinned ltx-core's own:
#: 2.3 ``LTXVGemmaTokenizer(tokenizer_root, 1024)`` in encoders/base_encoder.py,
#: 2.5 ``TOKENIZER_MAX_LENGTH`` in gemma_assets.py (both truncate silently;
#: Docs/TOKEN_COUNTER_RESEARCH_NOTES.md).
LTX_REQUEST_RULES = RequestRules(
    frames_step=8,
    frames_offset=1,
    frames_min=NUM_FRAMES_MIN,
    frames_max=NUM_FRAMES_MAX,
    dimension_multiple=64,
    frame_rate_min=FRAME_RATE_MIN,
    frame_rate_max=FRAME_RATE_MAX,
    default_steps=LTX_DISTILLED_STEPS,
    sampling=None,
    extra=_ltx_extra,
    keyframe_step=8,
    keyframe_offset=1,
    keyframe_strength_default=0.8,
    prompt_token_limit=1024,
)
