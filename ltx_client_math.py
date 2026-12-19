"""LTX arithmetic on the client side (the Gradio UI and the MCP server) -- pure, standard library only.

The client-side counterparts of the operation panel's LTX constants and helpers
(``webui/src/`` = ``AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/webui/src/``):

* the control LoRA LTX Outpainting and Inpainting pin, and its strength;
* the blend dilation defaults and Outpainting's stage-2 rule
  (:func:`outpaint_stage2_from_stage1`);
* the end source's anchor length;
* the Inpainting canvas (:func:`round_up_128`, a copy of ``api.models.round_up_128``
  for the Gradio UI, which does not import ``api``).

``tests/test_ltx_client_math.py`` pins the values to the panel's and
:func:`round_up_128` to ``api.models.round_up_128``. Imports: the standard
library only, so neither client pulls in ``gradio`` or the server through it.
Nothing here refuses a request: the server's 422 decides.
"""

from __future__ import annotations

#: The control LoRA LTX Outpainting and Inpainting pin (``lora/controlLoras.ts``'s
#: ``OUTPAINT_LORA_NAME``). The server fixes no name; it requires a preprocess-free
#: control adapter beside ``outpaint`` / ``inpaint`` (exactly one for ``inpaint``.
#: ``api/generate.py``).
OUTPAINT_LORA_NAME = "in-outpainting"
#: Its strength: the panel's ``OUTPAINT_LORA_STRENGTH`` (``modes/edit/useOutpaintForm.ts``)
#: and ``INPAINT_LORA_STRENGTH`` (``modes/edit/useInpaintForm.ts``), both 1.0.
OUTPAINT_LORA_STRENGTH = 1.0

#: The blend dilation defaults (``modes/edit/outpaintGeometry.ts``'s
#: ``DEFAULT_BLEND_DILATION_STAGE1`` / ``_STAGE2``; the same 5 / 2 as the server's
#: ``OutpaintSpec`` and ``InpaintSpec``).
DEFAULT_BLEND_DILATION_STAGE1 = 5
DEFAULT_BLEND_DILATION_STAGE2 = 2

#: The end source's anchor length the panel always sends (``timeline/tailAlign.ts``'s
#: ``END_SOURCE_CONTEXT_FRAMES``).
END_SOURCE_CONTEXT_FRAMES = 8

#: The Inpainting canvas grid (``api/models.py``'s ``INPAINT_CANVAS_MULTIPLE``).
INPAINT_CANVAS_MULTIPLE = 128


def outpaint_stage2_from_stage1(r: int) -> int:
    """Outpainting's stage-2 dilation from stage 1 (the official workflow's 5:2).

    Port of ``modes/edit/outpaintGeometry.ts``'s ``stage2FromStage1``: ``r <= 0``
    alone gives 0 (so "no dilation" does not dilate stage 2), otherwise
    ``max(1, round(r * 2 / 5))``.

    Python's ``round`` rounds half to even and JavaScript's ``Math.round`` rounds
    half up, but no integer ``r`` puts ``r * 2 / 5`` on a .5 (its fraction is
    0, .2, .4, .6 or .8), so the two agree.
    """
    if r <= 0:
        return 0
    return max(1, round(r * 2 / 5))


def round_up_128(value: int) -> int:
    """Smallest multiple of :data:`INPAINT_CANVAS_MULTIPLE` that is >= ``value``: the
    LTX Inpainting canvas. A copy of ``api.models.round_up_128``, raising the same
    ``ValueError`` for a non-positive size.

    >>> round_up_128(1280), round_up_128(1920), round_up_128(1080)
    (1280, 1920, 1152)
    """
    if value <= 0:
        raise ValueError(f"round_up_128 needs a positive size, got {value}")
    return -(-int(value) // INPAINT_CANVAS_MULTIPLE) * INPAINT_CANVAS_MULTIPLE
