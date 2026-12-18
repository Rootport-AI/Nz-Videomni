"""Custom API errors and error codes (spec §6.8).

All domain errors raise :class:`APIError`, which is translated to the spec's
error envelope by an exception handler registered in ``main.py``::

    {"error": {"code": ..., "message": ..., "job_id": ..., "detail": ...}}
"""

from __future__ import annotations

from collections.abc import Sequence


class APIError(Exception):
    """A domain error carrying an HTTP status and a stable error ``code``."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int,
        *,
        job_id: str | None = None,
        detail: str | list[dict] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.job_id = job_id
        self.detail = detail

    def to_envelope(self) -> dict:
        error: dict = {"code": self.code, "message": self.message}
        if self.job_id is not None:
            error["job_id"] = self.job_id
        if self.detail is not None:
            error["detail"] = self.detail
        return {"error": error}


# --- factory helpers for the named error codes (spec §6.8) ---


def job_busy(detail: str | None = None) -> APIError:
    return APIError(
        "JOB_BUSY",
        "A job is already running (the server runs one job at a time)",
        409,
        detail=detail,
    )


def upload_invalid_type(detail: str | None = None) -> APIError:
    return APIError("UPLOAD_INVALID_TYPE", "Unsupported file format", 400, detail=detail)


def upload_too_large(detail: str | None = None) -> APIError:
    return APIError("UPLOAD_TOO_LARGE", "File size exceeds the limit", 400, detail=detail)


def image_not_found(image_id: str) -> APIError:
    return APIError("IMAGE_NOT_FOUND", f"image_id not found: {image_id}", 404)


def reference_video_not_found(video_id: str) -> APIError:
    return APIError("REFERENCE_VIDEO_NOT_FOUND", f"reference_video_id not found: {video_id}", 404)


def source_video_not_found(video_id: str) -> APIError:
    """V2V continuation: the ``source_video.video_id`` does not resolve to a
    stored upload. Mirrors :func:`reference_video_not_found` (404) with its own
    stable code so a client can distinguish the continuation source from an
    IC-LoRA reference video."""
    return APIError("SOURCE_VIDEO_NOT_FOUND", f"source_video.video_id not found: {video_id}", 404)


def source_video_too_short(detail: str | None = None) -> APIError:
    """V2V continuation: the stored source video has fewer frames (after any fps
    resample) than the requested ``context_frames``, so there is no full context
    tail to freeze. Rejected up front (422) before any GPU work."""
    return APIError(
        "SOURCE_VIDEO_TOO_SHORT",
        "source video has fewer frames than the requested context_frames",
        422,
        detail=detail,
    )


def source_audio_not_found(audio_id: str, clip_index: int | None = None) -> APIError:
    """A2V: the ``source_audio.audio_id`` does not resolve to a stored upload.
    Mirrors :func:`source_video_not_found` (404) with its own stable code so a
    client can distinguish the audio-to-video source from a continuation video.

    ``clip_index`` (``/generate/chain``'s per-clip A2V, MiniMax H3) names the
    clip: the message then reads ``clips[i].source_audio.audio_id not found: …``
    (the :func:`reference_not_found` precedent). Left out, it is unchanged."""
    field = "source_audio" if clip_index is None else f"clips[{clip_index}].source_audio"
    return APIError("SOURCE_AUDIO_NOT_FOUND", f"{field}.audio_id not found: {audio_id}", 404)


def reference_not_found(
    index: int, ref_id: str, kind: str, slot: int, clip_index: int | None = None
) -> APIError:
    """Reference (Ref2VA, MiniMax H3): ``references[index].id`` does not resolve
    to an upload of its own kind's store. The stores' own 404s name other
    fields (image_id, reference_video_id, source_audio), so the miss gets its
    own stable code naming the entry.

    ``clip_index`` (``/generate/chain`` only) names the clip whose entry
    missed: the message then reads ``clips[i].references[j].id not found: …``.
    Left out (single ``/generate``), the message is unchanged."""
    field = "references" if clip_index is None else f"clips[{clip_index}].references"
    return APIError(
        "REFERENCE_NOT_FOUND",
        f"{field}[{index}].id not found: {ref_id} ({kind} slot {slot})",
        404,
    )


def reference_audio_no_stream(
    index: int, ref_id: str, clip_index: int | None = None
) -> APIError:
    """Reference (Ref2VA, MiniMax H3): the ``kind == "audio"`` entry resolves to
    an upload (POST /upload/audio also takes a video container) that holds no
    decodable audio stream. Rejected up front (422) instead of failing late
    inside the engine. ``clip_index`` is as in :func:`reference_not_found`."""
    field = "references" if clip_index is None else f"clips[{clip_index}].references"
    return APIError(
        "REFERENCE_AUDIO_NO_STREAM",
        f"reference audio has no decodable audio stream: {ref_id}",
        422,
        detail=f"{field}[{index}]",
    )


def reference_audio_silent(
    index: int, ref_id: str, clip_index: int | None = None
) -> APIError:
    """Reference (Ref2VA, MiniMax H3): the ``kind == "audio"`` entry has an
    audio stream, but it is digitally silent (every sample is zero; see
    ``video_io.audio_is_digitally_silent``). Rejected up front (422), checked
    right after :func:`reference_audio_no_stream`. ``clip_index`` is as in
    :func:`reference_not_found`."""
    field = "references" if clip_index is None else f"clips[{clip_index}].references"
    return APIError(
        "REFERENCE_AUDIO_SILENT",
        f"reference audio track is digitally silent (all samples are zero): {ref_id}",
        422,
        detail=f"{field}[{index}]",
    )


def source_audio_silent(detail: str | None = None) -> APIError:
    """A2V: the uploaded source audio has an audio stream, but it is digitally
    silent (every sample is zero; see ``video_io.audio_is_digitally_silent``),
    so it would drive a silent video. Rejected up front (422) before any GPU
    work, checked after the no-stream case and before the length check."""
    return APIError(
        "SOURCE_AUDIO_SILENT",
        "source audio track is digitally silent (all samples are zero)",
        422,
        detail=detail,
    )


def source_audio_too_short(detail: str | None = None) -> APIError:
    """A2V: the uploaded source audio is shorter than the video it must drive —
    the chain timeline (``/generate/chain``) or the single clip (MiniMax H3's
    ``/generate``) — or has no decodable audio stream at all (that case still
    uses this code; a stream that is present but digitally silent is
    :func:`source_audio_silent`). Video length is authoritative; audio is
    truncated, never padded. Rejected up front (422) before any GPU work —
    mirrors :func:`source_video_too_short`."""
    return APIError(
        "SOURCE_AUDIO_TOO_SHORT",
        "source audio is shorter than the requested video length",
        422,
        detail=detail,
    )


def retake_video_not_found(video_id: str) -> APIError:
    """Retake: the ``retake.video_id`` does not resolve to a stored upload.
    Mirrors :func:`source_video_not_found` (404) with its own stable code so a
    client can tell a missing retake source from a missing continuation video."""
    return APIError("RETAKE_VIDEO_NOT_FOUND", f"retake.video_id not found: {video_id}", 404)


def retake_window_out_of_range(detail: str | None = None) -> APIError:
    """Retake: the requested window does not fit the uploaded video.

    ``window_start_sec + clips[0].num_frames`` runs past the end of the upload
    (at the request frame rate). Rejected up front (422) before any GPU work —
    mirrors :func:`source_video_too_short`. An upload with no audio stream when
    the window's original audio is needed is :func:`retake_video_no_audio`.
    The window's own geometry is the family's chain validation's 422 (LTX:
    ``chain_math``; MiniMax H3: ``h3_chain_math`` / the adapter) and never
    reaches here."""
    return APIError(
        "RETAKE_WINDOW_OUT_OF_RANGE",
        "the requested retake window does not fit the uploaded video",
        422,
        detail=detail,
    )


def retake_video_no_audio(video_id: str, detail: str | None = None) -> APIError:
    """Retake: the request asks for the window's ORIGINAL audio
    (``regenerate_audio=False`` on LTX, ``audio_strength > 0`` on MiniMax H3)
    but the upload has no audio stream to read. Rejected up front (422) before
    any GPU work. A window that runs past the upload is
    :func:`retake_window_out_of_range`; the two are separate codes because the
    user fixes them differently (move/shorten the window vs. regenerate the audio)."""
    return APIError(
        "RETAKE_VIDEO_NO_AUDIO",
        f"the retake uses the window's original audio, but retake.video_id has no audio stream: {video_id}",
        422,
        detail=detail,
    )


def end_source_not_found(source_id: str) -> APIError:
    """End source: the ``end_source.video_id`` / ``image_id`` does not resolve to
    a stored upload. ONE code for both stores — from a client's point of view the
    end source is one slot that happens to accept either kind, and the id it sent
    is echoed in the message, so splitting this into two codes would only add a
    branch nobody can act on differently."""
    return APIError("END_SOURCE_NOT_FOUND", f"end_source id not found: {source_id}", 404)


def end_source_too_short(detail: str | None = None) -> APIError:
    """End source: the stored video has fewer frames (after any fps resample)
    than the requested ``context_frames`` PLUS the one primer frame the causal
    VAE spends on its lone keyframe latent, so there is no full tail band to
    freeze. Rejected up front (422) before any GPU work — mirrors
    :func:`source_video_too_short`. Never raised for an image end source: a still
    is looped to whatever length is asked for."""
    return APIError(
        "END_SOURCE_TOO_SHORT",
        "end source video has fewer frames than context_frames + 1",
        422,
        detail=detail,
    )


def job_not_joinable(job_id: str, detail: str | None = None) -> APIError:
    """V2V join: the target job is not a V2V continuation job (its metadata has
    no ``v2v`` block — a plain chain / A2V / single generate), so there is no
    source video + continuation pair to join. Rejected up front (422)."""
    return APIError(
        "JOB_NOT_JOINABLE",
        "job is not a V2V continuation job (nothing to join)",
        422,
        job_id=job_id,
        detail=detail,
    )


def join_failed(job_id: str | None = None, detail: str | None = None) -> APIError:
    """V2V join: the server-side ffmpeg join (normalize / crossfade / concat)
    failed. Mirrors :func:`generation_failed` (503) with its own stable code."""
    return APIError("JOIN_FAILED", "V2V join failed", 503, job_id=job_id, detail=detail)


def joined_not_ready(job_id: str) -> APIError:
    """V2V join: GET /jobs/{id}/joined was called before a successful
    POST /jobs/{id}/join produced ``joined.mp4``."""
    return APIError(
        "JOINED_NOT_READY",
        "joined video has not been created yet (POST /jobs/{job_id}/join first)",
        404,
        job_id=job_id,
    )


def job_not_alpha(job_id: str, detail: str | None = None) -> APIError:
    """Alpha Gen exit: the target job is not an Alpha Gen job (no readable
    metadata.json, or no ``alpha_gen`` block / ``output_fps`` in it), so there
    is no window + matte pair to composite.
    Rejected up front (422), like :func:`job_not_joinable`."""
    return APIError(
        "JOB_NOT_ALPHA",
        "job is not an Alpha Gen job (nothing to composite)",
        422,
        job_id=job_id,
        detail=detail,
    )


def alpha_output_not_ready(job_id: str, detail: str | None = None) -> APIError:
    """Alpha Gen exit: GET /jobs/{id}/alpha/rgba | preview | chroma/{color} was
    called before a successful POST /jobs/{id}/alpha/rgba | chroma produced
    that file. Mirrors :func:`joined_not_ready` (404)."""
    return APIError(
        "ALPHA_OUTPUT_NOT_READY",
        "alpha output has not been created yet "
        "(POST /jobs/{job_id}/alpha/rgba or /alpha/chroma first)",
        404,
        job_id=job_id,
        detail=detail,
    )


def alpha_output_failed(job_id: str | None = None, detail: str | None = None) -> APIError:
    """Alpha Gen exit: the server-side ffmpeg composite (or writing
    ``alpha_outputs.json`` / moving the result into place) failed. Mirrors
    :func:`join_failed` (503) with its own code."""
    return APIError(
        "ALPHA_OUTPUT_FAILED", "Alpha Gen output failed", 503, job_id=job_id, detail=detail
    )


def lora_not_found(name: str, detail: str | None = None) -> APIError:
    return APIError("LORA_NOT_FOUND", f"unknown IC-LoRA adapter name: {name}", 404, detail=detail)


def model_not_found(category: str, name: str, detail: str | None = None) -> APIError:
    """Model management: an unknown model NAME (or unknown category) was
    requested. Mirrors :func:`lora_not_found` (404) — names come from the
    category registry (GET /models); arbitrary filesystem paths are never
    accepted."""
    return APIError(
        "MODEL_NOT_FOUND",
        f"unknown model name '{name}' in category '{category}'",
        404,
        detail=detail,
    )


def model_file_missing(category: str, name: str, detail: str | None = None) -> APIError:
    """Model management: the NAME is registered but its weight file is gone
    from disk (deleted/moved after registration or scan). 422 — the request is
    well-formed; the server-side artifact is what is unusable."""
    return APIError(
        "MODEL_FILE_MISSING",
        f"registered model file for '{category}/{name}' is missing on disk",
        422,
        detail=detail,
    )


def model_incompatible(category: str, name: str, detail: str | None = None) -> APIError:
    """Model management: the selected file failed the cheap compatibility
    precheck that runs BEFORE the worker is restarted — guarding against a
    native loader crash deep in the engine. Either the file itself is
    unusable (wrong extension / not a GGUF / broken safetensors header / a
    safetensors transformer that fails the acceptance check / unreadable),
    or it is a healthy transformer that does not belong here (made for a
    different LTX version than the selected base model, or not an LTX model
    at all). 422."""
    return APIError(
        "MODEL_INCOMPATIBLE",
        f"selected model '{category}/{name}' failed the compatibility precheck",
        422,
        detail=detail,
    )


def lora_requires_reference(names: list[str]) -> APIError:
    """A CONTROL-type IC-LoRA (union-control / pixel-spatial-upscaler — it
    derives its conditioning from a reference video) was requested without a
    ``reference_video_id``. Style/character LoRAs need no reference, so this
    endpoint check looks at each adapter's kind. 422 — the request is
    well-formed; the required companion input (a reference video) is what is
    missing."""
    return APIError(
        "LORA_REQUIRES_REFERENCE",
        "a control-type IC-LoRA requires a reference_video_id",
        422,
        detail=f"control loras needing a reference video: {sorted(names)}",
    )


def reference_requires_control_lora(names: list[str]) -> APIError:
    """The reverse of :func:`lora_requires_reference`: a ``reference_video_id``
    was supplied but not one requested adapter is CONTROL-type. A reference
    video is only ever consumed through a control adapter (the reference
    downscale factor is read from that adapter's metadata), so a
    reference + style-only request has nothing to feed the video to. 422 — the
    request is well-formed; the required companion input (a control adapter) is
    what is missing."""
    return APIError(
        "REFERENCE_REQUIRES_CONTROL_LORA",
        "a reference_video_id requires at least one control-type IC-LoRA",
        422,
        detail=f"requested loras, none of them control-type: {sorted(names)}",
    )


def lora_format_unsupported(name: str, detail: str) -> APIError:
    """The adapter file is a real safetensors, but its weight layout is
    one the engine loader cannot read — DoRA, LoHa, LoKr, kohya keys joined by
    underscores instead of dots (they resolve to no ``named_modules()`` name),
    or no LoRA weight keys at all. Only ``.lora_A``/``.lora_B`` (A/B) and
    ``.lora_down``/``.lora_up`` (+ ``.alpha``, kohya) are supported. Refusing
    here turns what would otherwise be a silent no-op (0 pairs -> a video
    identical to the LoRA-free one) into a loud rejection. 422 — the request is
    well-formed; the server-side artifact is what is unusable."""
    return APIError(
        "LORA_FORMAT_UNSUPPORTED",
        f"LoRA '{name}' uses an unsupported weight layout",
        422,
        detail=detail,
    )


def lora_depth_chain_unsupported(names: list[str]) -> APIError:
    """Chain LoRA: a depth-preprocess CONTROL IC-LoRA (Video-Depth-Anything)
    was requested on a chain with clips > 1. Multi-clip reference-video
    conditioning is otherwise supported (chain_math.video_segment_windows
    slices one long reference into per-clip windows), but the depth
    preprocessor is a whole-clip, all-frames-in-memory design (sliding windows
    + full-clip min-max normalization, engine/preprocess/depth.py) that cannot
    be chunked to a chain-length reference without OOM or breaking its
    normalization — so it is accepted on single-clip chains and single-shot
    /generate, and rejected here on multi-clip chains. Mirrors
    :func:`lora_requires_reference` (422) — the request is well-formed but the
    adapter kind is unsupported on this route."""
    return APIError(
        "LORA_DEPTH_CHAIN_UNSUPPORTED",
        "depth-type IC-LoRA is not supported on a multi-clip chain (the "
        "depth preprocessor cannot process a chain-length "
        "reference); use pose/canny/deblur, or a single clip.",
        422,
        detail=f"depth loras rejected on multi-clip chain: {sorted(names)}",
    )


def lora_thumbnail_not_found(name: str) -> APIError:
    """GET /loras/{name}/thumbnail for a registered adapter that has no
    sibling ``<stem>.png``. An unknown adapter name gets :func:`lora_not_found`
    instead. Mirrors :func:`lora_not_found` (404)."""
    return APIError(
        "LORA_THUMBNAIL_NOT_FOUND",
        f"no thumbnail for IC-LoRA adapter: {name}",
        404,
    )


def lora_preprocess_conflict(kinds: list[str]) -> APIError:
    """The requested loras imply more than one control preprocess kind
    (e.g. one canny-control + one pose-control adapter) for a single reference
    video. Only one control signal can be derived from the one uploaded video."""
    return APIError(
        "LORA_PREPROCESS_CONFLICT",
        "loras request more than one control preprocess kind for a single reference video",
        400,
        detail=f"conflicting preprocess kinds: {sorted(kinds)}",
    )


def outpaint_preprocess_conflict(kinds: list[str]) -> APIError:
    """Outpainting hands the engine a green-padded CANVAS as the reference
    video, so a control adapter that would first run it through a preprocessor
    (canny / dwpose / depth) is incoherent — the edge map or depth map of a
    sentinel-green border is meaningless, and the In-Outpainting IC-LoRA expects
    the raw pixels. Only ``preprocess: none`` control adapters can outpaint."""
    return APIError(
        "OUTPAINT_PREPROCESS_CONFLICT",
        "outpaint requires a control lora with no reference preprocessing "
        "(the green canvas must reach the model as raw pixels)",
        422,
        detail=f"requested preprocess kinds: {sorted(kinds)}",
    )


def outpaint_source_mismatch(
    expected: tuple[int, int], actual: tuple[int, int] | None
) -> APIError:
    """Outpainting: ``width``/``height`` are the final canvas and the four pads
    are cut out of it, so the keep rectangle is fully determined by the request.
    If the reference video's own resolution differs, the source would be silently
    rescaled and centre-cropped into the canvas (``resize_and_center_crop``),
    quietly breaking outpainting's one invariant — that the original pixels come
    through untouched. Reject instead of rescaling."""
    got = "unreadable (ffprobe unavailable or failed)" if actual is None else f"{actual[0]}x{actual[1]}"
    return APIError(
        "OUTPAINT_SOURCE_MISMATCH",
        "the reference video's resolution must equal the outpaint keep region "
        "(width/height minus the pads)",
        422,
        detail=f"keep region {expected[0]}x{expected[1]}, reference video {got}",
    )


def outpaint_source_too_short(available: int, required: int) -> APIError:
    """Outpainting: the two blends pair frame *i* of the generation with
    frame *i* of the green canvas, and stage 2 asserts its initial latent
    matches the target shape, so a source shorter than ``num_frames`` cannot be
    honoured — the tail would be a frozen clone of the last frame while the
    request claims real footage. Reject up front instead of failing deep inside
    the denoiser."""
    return APIError(
        "OUTPAINT_SOURCE_TOO_SHORT",
        "num_frames exceeds the reference video's own frame count",
        422,
        detail=f"reference video has {available} frames, request needs {required}",
    )


def outpaint_source_not_found(video_id: str) -> APIError:
    """Outpainting（MiniMax H3）: ``outpaint.source_video_id`` が保存済みの
    アップロードを指していない。:func:`retake_video_not_found` と同じ形（404）。
    LTX の経路の元動画（``reference_video_id``）の 404 とは欄が違うので、
    クライアントが欄の名前で見分けられるよう専用のコードにする。"""
    return APIError(
        "OUTPAINT_SOURCE_NOT_FOUND", f"outpaint.source_video_id not found: {video_id}", 404
    )


def outpaint_source_odd_size(actual: tuple[int, int]) -> APIError:
    """Outpainting（MiniMax H3）: 元動画の幅か高さが奇数。アプリ層は元動画を
    要求の fps・ちょうど ``num_frames`` 枚の mp4 に切り出し
    （``video_io.cut_window_mp4``。libx264・yuv420p）、yuv420p は奇数の寸法を
    符号化できないため、受付を通すとジョブの途中で失敗する。ジョブを作る前に
    422 で断る。LTX の経路（``reference_video_id``）は緑のキャンバス（偶数）を
    書くので、この検査を通らない。"""
    return APIError(
        "OUTPAINT_SOURCE_ODD_SIZE",
        "the outpaint source video's width and height must both be even",
        422,
        detail=f"outpaint.source_video_id is {actual[0]}x{actual[1]}",
    )


def outpaint_video_no_audio(video_id: str, detail: str | None = None) -> APIError:
    """Outpainting（MiniMax H3）: 要求が元動画の音声を使う
    （``outpaint.audio_strength`` > 0。省略時は系統の既定 0.5 が書き戻された後）
    のに、元動画に音声の流れが無い。GPU の作業の前に 422 で断る。
    :func:`retake_video_no_audio` と同じ形。利用者の直し方は Strength を 0 に
    するか、音声のある素材に替えること。"""
    return APIError(
        "OUTPAINT_VIDEO_NO_AUDIO",
        f"the outpaint uses the source video's audio, but outpaint.source_video_id has no audio stream: {video_id}",
        422,
        detail=detail,
    )


def inpaint_preprocess_conflict(kinds: list[str]) -> APIError:
    """Inpainting（マスクによる部分再生成）: 塗り潰したキャンバスを
    参照動画として渡す方式なので、参照を前処理（輪郭抽出・姿勢推定・深度）へ
    通す制御アダプタとは併用できない——センチネル緑の輪郭線には意味が無く、
    In-Outpainting用のアダプタは生の画素を受け取る前提で学習されている。
    画角拡張の :func:`outpaint_preprocess_conflict` と同じ理由・同じ判定。"""
    return APIError(
        "INPAINT_PREPROCESS_CONFLICT",
        "inpaint requires a control lora with no reference preprocessing "
        "(the green-filled canvas must reach the model as raw pixels)",
        422,
        detail=f"requested preprocess kinds: {sorted(kinds)}",
    )


def inpaint_source_not_found(video_id: str) -> APIError:
    """Inpainting（MiniMax H3）: ``inpaint.source_video_id`` が保存済みの
    アップロードを指していない。:func:`outpaint_source_not_found` と同じ形（404）。
    LTX の経路の元動画（``reference_video_id``）の 404 とは欄が違うので、
    クライアントが欄の名前で見分けられるよう専用のコードにする。"""
    return APIError(
        "INPAINT_SOURCE_NOT_FOUND", f"inpaint.source_video_id not found: {video_id}", 404
    )


def inpaint_video_no_audio(video_id: str, detail: str | None = None) -> APIError:
    """Inpainting（MiniMax H3）: 要求が元動画の音声を使う
    （``inpaint.audio_strength`` > 0。省略時は系統の既定 0.5 が適用される）
    のに、元動画に音声の流れが無い。GPU の作業の前に 422 で断る。
    :func:`outpaint_video_no_audio` と同じ形。利用者の直し方は Strength を 0 に
    するか、音声のある素材に替えること。"""
    return APIError(
        "INPAINT_VIDEO_NO_AUDIO",
        "audio_strength > 0 requires an audio track, but "
        f"inpaint.source_video_id has no audio stream: {video_id}",
        422,
        detail=detail,
    )


def inpaint_source_mismatch(
    expected: tuple[int, int],
    actual: tuple[int, int] | None,
    *,
    reason: str | None = None,
    multiple: int = 128,
) -> APIError:
    """Inpainting: 要求の ``width``/``height`` は**キャンバス**（素材の実寸を系統の格子で
    切り上げた値。LTX は ``round_up_128``、MiniMax H3 は ``round_up_32``。``multiple`` で渡す）でなければならない。素材の実寸から導いた値と違えば、
    余白の位置が実際とずれたまま生成され、最後の切り落としが別の場所を切る。
    素材の辺が ``INPAINT_MIN_SOURCE_SIDE`` 未満のときも同じ符号で断る
    ——理由は違うが、どちらも「この素材ではキャンバスを作れない」という同じ
    結論で、利用者が直す先も同じ（素材を差し替える）。

    ``actual`` が ``None``（素材の寸法を読めなかった）ときは、**比較そのものが
    成立していない**。この場合 ``expected`` には**要求された**キャンバス寸を
    渡すこと——「素材から導いたキャンバスは○○です」と書くと、読めなかった値
    から導いた数字が実在するかのように読めてしまう。

    ``multiple`` はキャンバスの格子。LTX の形は 128（既定）、MiniMax H3 の形
    （``inpaint.source_video_id``）は 32（``round_up_32``）。"""
    if actual is None:
        detail = (
            f"the source video's resolution could not be probed "
            f"(ffprobe unavailable or failed); the request asked for a "
            f"{expected[0]}x{expected[1]} canvas"
        )
    else:
        detail = (
            f"canvas from the source would be {expected[0]}x{expected[1]}, "
            f"source {actual[0]}x{actual[1]}"
        )
    if reason:
        detail = f"{detail} ({reason})"
    return APIError(
        "INPAINT_SOURCE_MISMATCH",
        "width/height must equal the source video's resolution rounded up to a "
        f"multiple of {multiple}",
        422,
        detail=detail,
    )


def inpaint_mask_not_found(mask_video_id: str) -> APIError:
    """Inpainting: ``inpaint.mask_video_id`` が保管庫に無い。アップロードが
    失敗していたか、保管庫（``uploads/``）から消されている。"""
    return APIError(
        "INPAINT_MASK_NOT_FOUND",
        f"mask video not found: {mask_video_id}",
        404,
        detail="upload the mask with POST /upload/video first",
    )


def inpaint_mask_resolution_mismatch(
    expected: tuple[int, int], actual: tuple[int, int] | None
) -> APIError:
    """Inpainting: マスク動画の解像度は素材の実寸と**完全に一致**していなければ
    ならない。**引き伸ばしは行わない**——マスクは「この絵のこの画素を描き替える」
    という指定であって、拡大縮小すれば境界が利用者の見ていない量だけ動く
    （``Docs/INPAINTING_DESIGN.md`` §14）。"""
    got = (
        "unreadable (ffprobe unavailable or failed)"
        if actual is None
        else f"{actual[0]}x{actual[1]}"
    )
    return APIError(
        "INPAINT_MASK_RESOLUTION_MISMATCH",
        "the mask video's resolution must equal the source video's resolution "
        "(the mask is never resized)",
        422,
        detail=f"source {expected[0]}x{expected[1]}, mask {got}",
    )


def inpaint_mask_frame_mismatch(
    available: int, required: int, *, rule: str = "exact"
) -> APIError:
    """Inpainting: マスクの枚数は ``num_frames`` と一致していなければならない。
    足りない場合、ffmpegの既定の同期規則では**最終フレームが繰り返されて**
    枚数だけ揃ってしまい、窓の後半が「何も描き替えない」まま静かに通る
    （このffmpegの ``maskedmerge`` は ``shortest`` を受け付けない——実測。
    ``services/video_io.py`` の :func:`fill_mask_green_mp4` 参照）。多い場合も
    余りの意味が決まらないので断る。

    ``rule="at_least"`` は MiniMax H3 の形（``inpaint.source_video_id``）。
    アプリがマスクを 24fps・ちょうど ``num_frames`` 枚に切り出して先頭を使う
    ので、24fps 換算の枚数が ``num_frames`` 以上あればよい。``available`` には
    換算後の枚数を渡す。"""
    if rule == "at_least":
        message = (
            "the mask video must have at least num_frames frames "
            "(counted at 24 fps)"
        )
    else:
        message = "the mask video must have exactly num_frames frames"
    return APIError(
        "INPAINT_MASK_FRAME_MISMATCH",
        message,
        422,
        detail=f"mask has {available} frames, request needs {required}",
    )


def inpaint_window_out_of_range(detail: str | None = None) -> APIError:
    """Inpainting: 要求された窓が素材に収まらない。撮り直しの
    :func:`retake_window_out_of_range` の鏡で、GPUを使う前（422）に断る。"""
    return APIError(
        "INPAINT_WINDOW_OUT_OF_RANGE",
        "the requested inpaint window does not fit the uploaded video",
        422,
        detail=detail,
    )


def inpaint_lora_invalid(names: list[str]) -> APIError:
    """Inpainting: 制御アダプタ（control LoRA）は**ちょうど1本**でなければ
    ならない。緑で塗ったキャンバスは制御アダプタ1本を通してモデルへ届き、
    参照動画から作れる制御信号は1つだけだからである。

    **この符号が実際に出るのは「制御アダプタが2本以上」のときだけ**である。
    0本の場合はここへ来ない——参照動画が必須で、参照動画があって制御アダプタが
    無い要求は、LoRAが空ならリクエストの検証（``GenerateRequest.validate_ltx_constraints``）が、
    スタイル系のLoRAだけなら既存の :func:`reference_requires_control_lora` が先に断る。
    重複した検査を置かず、到達する場合だけをこの文面が説明する。"""
    return APIError(
        "INPAINT_LORA_INVALID",
        "inpaint accepts exactly one control lora (the one that consumes the "
        "green canvas)",
        422,
        detail=f"requested loras: {sorted(names)}",
    )


def alpha_gen_invalid(detail: str) -> APIError:
    """Alpha Gen（RGB 動画から白黒のマット動画を作る。LTX 2.5 専用）: 要求を
    この素材・この窓・この寸法では組み立てられない。例: 素材の寸法や fps が
    測れない、窓が素材に収まらない、作業寸法かキャンバスが ``GenerateRequest``
    の範囲を外れる、``POST /generate`` に内部用の ``alpha_gen`` ブロックが
    付いてきた。こうした場合をまとめてこの 1 つの符号で断る（どの検査で断るかは
    api/generate_alpha.py の検査の順を参照）。
    利用者が直す先は ``detail`` が名指しする。"""
    return APIError(
        "ALPHA_GEN_INVALID",
        "the alpha matte request cannot be built from this input",
        422,
        detail=detail,
    )


#: ``POST /generate/alpha`` を断るときの ``detail``。符号は既存の
#: ``FEATURE_UNSUPPORTED``（:func:`alpha_gen_unsupported` が組み立てる）。
ALPHA_GEN_UNSUPPORTED_DETAIL = (
    "選択中のベースモデルは Alpha Gen に対応していません。"
    "ベースモデルに「LTX 2.5」を選んでください。"
)


def alpha_gen_unsupported() -> APIError:
    """``POST /generate/alpha`` 向けの 422 ``FEATURE_UNSUPPORTED``。有効な
    ベースモデルの ``unsupported_features`` に ``alpha_gen`` があるとき
    （＝LTX 2.5 以外のベースモデル）に使う。文言だけをこのエンドポイント
    向けにした :func:`feature_unsupported` で、新しい符号は作らない。"""
    return feature_unsupported("alpha_gen", detail=ALPHA_GEN_UNSUPPORTED_DETAIL)


def reference_resolution_invalid(width: int, height: int) -> APIError:
    """The reference video is consumed on the VAE's 64-grid, at the size set by
    the control adapter's ``reference_downscale_factor`` metadata. Under a
    factor of 2 a width/height not divisible by 128 puts the reference off the
    64-grid and the worker's VAE encode fails with an unfriendly einops error
    deep in the job -- reject it up front instead. The check applies to every
    reference-video request, whatever the factor."""
    return APIError(
        "REFERENCE_RESOLUTION_INVALID",
        "reference-video jobs require width/height divisible by 128",
        422,
        detail=f"width={width}, height={height}",
    )


def job_not_found(job_id: str) -> APIError:
    return APIError("JOB_NOT_FOUND", f"job not found: {job_id}", 404, job_id=job_id)


def video_not_ready(job_id: str) -> APIError:
    return APIError("VIDEO_NOT_READY", "Video is not ready yet", 409, job_id=job_id)


def pipeline_load_failed(detail: str | None = None) -> APIError:
    return APIError("PIPELINE_LOAD_FAILED", "Failed to load the pipeline", 503, detail=detail)


def pipeline_loading(detail: str | None = None) -> APIError:
    """A load, reload or unload arrived while a load is already in flight (a
    generation request gets it too, through
    ``PipelineManager.reject_if_loading``).

    409, the same "you are asking at the wrong moment" family as
    :func:`job_busy` — nothing is wrong with the request, it just has to wait.
    A model load takes minutes, so a double-click on the frontend's Load button
    is the ordinary way to reach this, not an exotic race.

    THE MESSAGE IS BILINGUAL ON PURPOSE. Auto-load-on-generate calls the same
    load path from inside a job, where this error is re-wrapped as
    ``generation_failed(detail=str(exc))`` — and ``str(APIError)`` is the
    MESSAGE, not the detail. The Japanese half is therefore the only part that
    survives into what the operator reads on a failed job.
    """
    return APIError(
        "PIPELINE_LOADING",
        "The pipeline is already loading (モデルの読み込み中です)",
        409,
        detail=detail,
    )


def request_validation_failed(message: str, loc: tuple[str, ...] = ("body",)) -> APIError:
    """A request breaks a numeric rule of the ACTIVE engine family.

    THE SAME 422 A PYDANTIC VALIDATOR WOULD HAVE PRODUCED, field for field —
    ``main.py``'s ``RequestValidationError`` handler shapes those as
    ``{"code": "VALIDATION_ERROR", "message": "Request validation failed",
    "detail": [{"loc", "msg", "type"}]}``, and a ``ValueError`` raised in a
    model validator arrives as ``loc ["body"]``, ``msg "Value error, <text>"``,
    ``type "value_error"``. The family rules (``REQUEST_RULES`` in each engine
    adapter, applied by ``services.engines.validate_for_family``) are checked
    outside the schema because which family runs a request is only known at
    the endpoint; the shape is the pydantic one so that every client parses
    them the same way as any other 422 (Gradio's ``format_api_error``, the MCP
    server, the AviUtl2 panel).

    ``loc`` defaults to the request body. A rule moved out of a NESTED model's
    validator passes that model's location (e.g. ``("body", "source_video")``)
    so its 422 keeps the ``loc`` pydantic gave it.
    """
    return APIError(
        "VALIDATION_ERROR",
        "Request validation failed",
        422,
        detail=[{"loc": list(loc), "msg": f"Value error, {message}", "type": "value_error"}],
    )


def feature_unsupported(feature: str, detail: str | None = None) -> APIError:
    """The request asks for something THIS base model's engine cannot do.

    422, not 400: the request is perfectly well-formed and would have been
    accepted by another base model — what makes it unrunnable is the engine
    currently selected. That is also why the code is stable and the feature is
    NAMED: the frontend disables the controls it knows about up front
    (``unsupported_features`` on GET /models), and this is the server-side
    backstop for everything that still slips through — a stale page, a script,
    the MCP server, a base-model switch between page load and submit.

    THE MESSAGE IS BILINGUAL for the same reason as :func:`pipeline_loading`:
    when a job path re-wraps this as ``generation_failed(detail=str(exc))``,
    only the MESSAGE survives into what the operator reads.
    """
    return APIError(
        "FEATURE_UNSUPPORTED",
        f"'{feature}' is not supported by the selected base model "
        f"(選択中のベースモデルでは使えない機能です)",
        422,
        detail=detail,
    )


def gpu_oom(job_id: str | None = None, detail: str | None = None) -> APIError:
    return APIError(
        "GPU_OOM",
        "CUDA out of memory during generation",
        503,
        job_id=job_id,
        detail=detail or "Try smaller resolution or fewer frames.",
    )


def generation_failed(job_id: str | None = None, detail: str | None = None) -> APIError:
    return APIError("GENERATION_FAILED", "Generation failed", 503, job_id=job_id, detail=detail)


# --- object tracking (Docs/OBJECT_TRACKING_DESIGN.md §4.3) ------------------
#
# Five codes, one per state the plugin has to tell apart. They are their own
# family rather than reuses of the generation codes because tracking shares
# nothing with a job: no queue, no GPU, no stored artefact.


def track_busy(detail: str | None = None) -> APIError:
    """A second tracking session was requested while one is open.

    409, the ``job_busy`` family: nothing is wrong with the request, it just
    arrived at the wrong moment. One session at a time is the design (one
    resident tracker, one object), and the plugin's own re-entry guard should
    have caught this first — reaching here means two callers, or a session the
    previous run failed to close.
    """
    return APIError(
        "TRACK_BUSY",
        "A tracking session is already open (one at a time)",
        409,
        detail=detail,
    )


def track_unavailable(detail: str | None = None) -> APIError:
    """Tracking is not installed, or its worker will not start.

    503, like :func:`pipeline_load_failed`, and for the same reason: the request
    is valid and will succeed once the server side is in order. NOT 422
    ``feature_unsupported`` — that code means "the selected base model cannot do
    this", and tracking has nothing to do with the selected base model.
    """
    return APIError(
        "TRACK_UNAVAILABLE",
        "Object tracking is not available (install-UETrack.bat)",
        503,
        detail=detail,
    )


def track_session_not_found(session_id: str) -> APIError:
    """No open session with that id. 404, exactly like :func:`job_not_found`.

    Also what a caller sees after the idle expiry (``IDLE_TIMEOUT_S`` in
    services/tracking_manager.py), and on a second DELETE of the same session
    — the id genuinely does not exist any more, and inventing a softer answer
    for those two cases would hide a plugin that lost track of its own session.
    """
    return APIError(
        "TRACK_SESSION_NOT_FOUND", f"tracking session not found: {session_id}", 404
    )


def track_frame_invalid(detail: str | None = None) -> APIError:
    """The frame body is not the size this session was opened for.

    400: the body is malformed, and no retry of the SAME bytes can succeed. The
    byte length is the only thing checked about a frame — raw RGBA carries no
    header to disagree with — so this is also what an impossible width x height
    at session open produces.
    """
    return APIError(
        "TRACK_FRAME_INVALID", "Frame body length does not match the session", 400, detail=detail
    )


def track_failed(detail: str | None = None) -> APIError:
    """The worker died or raised while tracking. The session is gone.

    503 rather than 500: the fault is a subprocess this server supervises, in
    the same bucket as :func:`generation_failed`. The plugin's recovery is to
    open a new session — which is why the session is dropped server-side before
    this is raised.
    """
    return APIError("TRACK_FAILED", "Object tracking failed", 503, detail=detail)


# --- mp4 recipe read-out (POST /utils/mp4-info) --------------------------


def local_only(detail: str | None = None) -> APIError:
    """The endpoint reads a path on the SERVER's disk, so it answers only
    requests from the same machine (loopback). 403 even when the server was
    started with ``--listen``: a LAN client must not be able to probe the
    server's files by path.
    """
    return APIError(
        "LOCAL_ONLY", "This endpoint accepts requests from this machine only", 403, detail=detail
    )


def media_not_found(path: str) -> APIError:
    """The given path does not exist or is not a regular file. 404."""
    return APIError("MEDIA_NOT_FOUND", f"media file not found: {path}", 404)


def media_unreadable(detail: str | None = None) -> APIError:
    """ffprobe could not read the file, or the path is a UNC network path
    (refused before any filesystem access). 422."""
    return APIError("MEDIA_UNREADABLE", "The media file could not be read", 422, detail=detail)


# --- Dynamic Prompts -----------------------------------------------------


def dynamic_prompt_cycle(cycle: Sequence[str]) -> APIError:
    """Circular wildcard reference detected during Dynamic Prompts expansion. 422."""
    chain = " -> ".join(cycle)
    return APIError(
        "DYNAMIC_PROMPT_CYCLE",
        f"Circular wildcard reference detected: {chain}",
        422,
        detail=f"wildcard cycle: {chain}",
    )


def dynamic_prompt_empty(field: str) -> APIError:
    """Dynamic Prompts expansion produced an empty prompt where non-empty text
    is required. 422."""
    return APIError(
        "DYNAMIC_PROMPT_EMPTY",
        f"Dynamic prompt expanded to empty text for '{field}'",
        422,
        detail=f"field '{field}' became empty after dynamic prompt expansion",
    )
