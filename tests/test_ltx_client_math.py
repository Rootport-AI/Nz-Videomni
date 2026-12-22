"""ltx_client_math: the client-side LTX constants and arithmetic.

The values copy the operation panel's
(``webui/src/`` = ``AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/webui/src/``):

* ``lora/controlLoras.ts`` (``OUTPAINT_LORA_NAME``), ``modes/edit/useOutpaintForm.ts``
  (``OUTPAINT_LORA_STRENGTH``) and ``modes/edit/useInpaintForm.ts``
  (``INPAINT_LORA_STRENGTH``);
* ``modes/edit/outpaintGeometry.ts`` (``DEFAULT_BLEND_DILATION_STAGE1`` / ``_STAGE2``)
  and its test's ``stage2FromStage1`` expectations (``outpaintGeometry.test.ts``
  as of b485f614, before the panel's test cleanup of 2026-12-22);
* ``timeline/tailAlign.ts`` (``END_SOURCE_CONTEXT_FRAMES``).

``round_up_128`` is swept against ``api.models.round_up_128``.
Pure arithmetic: no client, no server, no worker.
"""

from __future__ import annotations

import pytest

from api import models as api_models
from ltx_client_math import (
    DEFAULT_BLEND_DILATION_STAGE1,
    DEFAULT_BLEND_DILATION_STAGE2,
    END_SOURCE_CONTEXT_FRAMES,
    INPAINT_CANVAS_MULTIPLE,
    OUTPAINT_LORA_NAME,
    OUTPAINT_LORA_STRENGTH,
    outpaint_stage2_from_stage1,
    round_up_128,
)


def test_constants_are_the_panels():
    assert OUTPAINT_LORA_NAME == "in-outpainting"  # controlLoras.ts
    assert OUTPAINT_LORA_STRENGTH == 1.0  # useOutpaintForm.ts / useInpaintForm.ts
    assert (DEFAULT_BLEND_DILATION_STAGE1, DEFAULT_BLEND_DILATION_STAGE2) == (5, 2)  # outpaintGeometry.ts
    assert END_SOURCE_CONTEXT_FRAMES == 8  # tailAlign.ts


def test_blend_defaults_are_the_servers_too():
    for spec in (api_models.OutpaintSpec, api_models.InpaintSpec):
        fields = spec.model_fields
        assert fields["blend_dilation_stage1"].default == DEFAULT_BLEND_DILATION_STAGE1, spec
        assert fields["blend_dilation_stage2"].default == DEFAULT_BLEND_DILATION_STAGE2, spec


@pytest.mark.parametrize(
    ("stage1", "expected"),
    [
        # outpaintGeometry.test.ts: "stage 2 は公式の 5:2 で stage 1 に連動する"
        (DEFAULT_BLEND_DILATION_STAGE1, DEFAULT_BLEND_DILATION_STAGE2),
        (10, 4),
        (15, 6),
        # ...and "stage 1 が 0 のときだけ stage 2 も 0、それ以外は下限 1"
        (0, 0),
        (1, 1),
        (2, 1),
        (-3, 0),
    ],
)
def test_outpaint_stage2_from_stage1_matches_the_panel(stage1, expected):
    assert outpaint_stage2_from_stage1(stage1) == expected


def test_outpaint_stage2_never_exceeds_stage1():
    # outpaintGeometry.test.ts: "stage 2 は常に stage 1 以下" over the API's 0..15.
    for r in range(0, 16):
        assert outpaint_stage2_from_stage1(r) <= r


def test_round_up_128_is_the_servers():
    assert INPAINT_CANVAS_MULTIPLE == api_models.INPAINT_CANVAS_MULTIPLE
    for value in range(1, 8193):
        assert round_up_128(value) == api_models.round_up_128(value), value


@pytest.mark.parametrize("value", [0, -1, -128])
def test_round_up_128_refuses_a_non_positive_size_like_the_server(value):
    with pytest.raises(ValueError):
        api_models.round_up_128(value)
    with pytest.raises(ValueError):
        round_up_128(value)
