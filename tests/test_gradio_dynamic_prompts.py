"""Gradio catch-up, stage 6: Dynamic Prompts on every Gradio send.

* the request keys (``gradio_ui/dynamic_prompts.dynamic_prompts_fields``) -- the
  operation panel's ``shell/dynamicPromptsSettings.ts`` ``dynamicPromptsRequestFields``,
  its test table copied;
* the ``<lora:...>`` tag rule (``handlers.parse_prompt_loras``'
  ``skip_dynamic_variants``, ``generation_shared.strip_prompt_loras``,
  ``batch.prepare_batch_rows``) -- ``lora/loraTags.ts``' ``skipDynamicVariants``,
  its test table copied;
* off: every send's bytes are those of the call made without the three values
  (the call each screen made before); on: the keys ride right after the
  Settings keys, on every send (single, A2V and the A2V batch on both families,
  the LTX Clip Chain, the MiniMax H3 chain, Retake / Outpainting / Inpainting
  and the batch chain);
* the server (mock backend) takes it and records ``dynamic_prompts`` in
  ``metadata.json``: LTX on ``client``, MiniMax H3 on ``three_family_client``;
* the Settings tab's three checkboxes, their wiring and the language switch.

MockTransport for the bodies; the mock backend for the acceptance. No GPU.
The TS lines each table is copied from are written next to it (paths under
``AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/webui/src/``). The panel's tests
and line numbers named here are as of b485f614, before their cleanup of
2026-12-22.
"""

from __future__ import annotations

import itertools
import json

import gradio as gr
import httpx
import pytest
from PIL import Image

import api.models as api_models
from gradio_ui import build_ui
from gradio_ui import ui as ui_mod
from gradio_ui.adapters import ADAPTER_NONE
from gradio_ui.api_client import ApiClient
from gradio_ui.batch import BatchRunner, BatchSnapshot, prepare_batch_rows
from gradio_ui.constraints import scope_constraints
from gradio_ui.dynamic_prompts import (
    DYNAMIC_PROMPTS_ENABLED_DEFAULT,
    DYNAMIC_PROMPTS_FIELDS,
    DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
    DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
    dynamic_prompts_fields,
    find_dynamic_variant_spans,
    has_dynamic_prompt_syntax,
)
from gradio_ui.feature_scope import GATED_CONTROLS
from gradio_ui.generation_shared import (
    GENERATION_SETTINGS_FIELDS,
    generation_settings_fields,
    h3_sampling_fields,
    strip_prompt_loras,
)
from gradio_ui.h3_chain import make_h3_chain_handler
from gradio_ui.h3_edit import make_h3_edit_handler
from gradio_ui.handlers import build_generate_payload, make_chain_handler, make_generate_handler
from gradio_ui.handlers import parse_prompt_loras
from gradio_ui.i18n import LABELS
from gradio_ui.ltx_chain import CHAIN_EXTRA_DEFAULTS
from gradio_ui.manifest import STAT_DONE, STAT_WAITING, BatchRow
from gradio_ui.presets import KF_MAX_SLOTS

import test_gradio_h3_batch_chain as h3bc
import test_gradio_h3_chain as h3c
import test_gradio_h3_edit as h3e
from test_dynamic_prompts_api import _read_metadata, _setup_loras, _setup_wildcards
from test_engine_h3_adapter import _activate
from test_gradio_h3_single import _chain_args_ui, _wav

_BASE = "http://testserver"
EN, JA = LABELS["en"], LABELS["ja"]

#: The LoRA names GET /loras answers in the MockTransport backends.
KNOWN = ("A", "B", "Static", "DynA", "DynB", "foo__bar")

#: The three values, by the Settings controls' names (= the request keys).
OFF = {"dynamic_prompts_enabled": False, "dynamic_prompts_link_seed": False,
       "dynamic_prompts_write_template": True}
#: Off, with the other two moved off their defaults: still nothing is sent
#: (dynamicPromptsSettings.test.ts "returns {} when settings is undefined or
#: disabled (even with non-default sub-options)").
OFF_MOVED = {"dynamic_prompts_enabled": False, "dynamic_prompts_link_seed": True,
             "dynamic_prompts_write_template": False}
ON = {"dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": False,
      "dynamic_prompts_write_template": True}
ON_ALL = {"dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": True,
          "dynamic_prompts_write_template": False}

#: Dynamic syntax with a plain tag outside it: the tag is taken out on and off.
PROMPT = "a {red|blue} cat <lora:A:0.8>"
#: The prompt of useGenerationForm.test.ts "omits dynamic_prompts_* when disabled
#: and sends them while preserving dynamic LoRA tags when enabled": two tags
#: inside a variant block and one outside it.
PROMPT_DYN = "a cat {<lora:A:0.8>|<lora:B:0.6>} <lora:Static:1.0>"


# ===================================================== 1. the request keys ===


def test_1_the_defaults_are_the_servers_and_the_panels():
    # dynamicPromptsSettings.ts DYNAMIC_PROMPTS_DEFAULTS (false / false / true)
    # and the canonical constants these mirror (api/models.py).
    assert (DYNAMIC_PROMPTS_ENABLED_DEFAULT, DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
            DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT) == (False, False, True)
    assert DYNAMIC_PROMPTS_ENABLED_DEFAULT == api_models.DYNAMIC_PROMPTS_ENABLED_DEFAULT
    assert DYNAMIC_PROMPTS_LINK_SEED_DEFAULT == api_models.DYNAMIC_PROMPTS_LINK_SEED_DEFAULT
    assert (DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT
            == api_models.DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT)
    assert DYNAMIC_PROMPTS_FIELDS == tuple(OFF)
    # The request keys are the server's own field names.
    assert set(DYNAMIC_PROMPTS_FIELDS) <= set(api_models.GenerateRequest.model_fields)
    assert set(DYNAMIC_PROMPTS_FIELDS) <= set(api_models.GenerateChainRequest.model_fields)


@pytest.mark.parametrize("values, expected", [
    # The rule is dynamicPromptsSettings.ts dynamicPromptsRequestFields.
    # Disabled -> {}, even with the other two moved (dynamicPromptsSettings.test.ts
    # "returns {} when settings is undefined or disabled (even with non-default
    # sub-options)").
    ((False, False, True), {}),
    ((False, True, False), {}),
    # Only the switch when the other two are at the server defaults.
    ((True, False, True), {"dynamic_prompts_enabled": True}),
    # Each of the other two only when it is off its default.
    ((True, True, True), {"dynamic_prompts_enabled": True,
                          "dynamic_prompts_link_seed": True}),
    ((True, False, False), {"dynamic_prompts_enabled": True,
                            "dynamic_prompts_write_template": False}),
    # dynamicPromptsSettings.test.ts "sends all three fields when enabled with
    # both non-default sub-options".
    ((True, True, False), {"dynamic_prompts_enabled": True,
                           "dynamic_prompts_link_seed": True,
                           "dynamic_prompts_write_template": False}),
])
def test_1_the_request_keys_are_the_panels(values, expected):
    fields = dynamic_prompts_fields(*values)
    assert fields == expected
    assert list(fields) == list(expected)          # the key order too


# ===================================================== 2. the LoRA tag rule ===


@pytest.mark.parametrize("text", [
    # loraTags.test.ts "hasDynamicPromptSyntax distinguishes real
    # variants/wildcards from JSON and double-underscore names": the true cases.
    "{red|blue} sky", "{2$$__colors__}", "__sky__", "(__foo__)", "青い__sky__",
    "<lora:__my_lora__:0.8>", "<lora:A:{0.5|0.8}>", '{"scene": "{rain|snow}"}', "__a __b__",
])
def test_2_dynamic_syntax_is_found(text):
    assert has_dynamic_prompt_syntax(text) is True


@pytest.mark.parametrize("text", [
    # loraTags.test.ts
    "plain prompt text", '{"scene": "rain", "caption": "a|b"}', "<lora:foo__bar:1>",
    "___bar___", "foo___bar__", "____", "\\{red|blue\\}", "{red\\|blue}", "{unclosed|blue",
    "\\__not_a_wildcard__",
])
def test_2_no_dynamic_syntax_is_found(text):
    assert has_dynamic_prompt_syntax(text) is False


def _parse(prompt, on):
    cleaned, loras, err = parse_prompt_loras(prompt, KNOWN, "en", skip_dynamic_variants=on)
    assert err is None
    return cleaned, loras


def test_2_tags_inside_a_variant_block_are_left_only_while_on():
    # loraTags.test.ts
    _cleaned, loras = _parse(PROMPT_DYN, False)
    assert loras == [{"name": "A", "strength": 0.8}, {"name": "B", "strength": 0.6},
                     {"name": "Static", "strength": 1.0}]
    cleaned, loras = _parse(PROMPT_DYN, True)
    assert loras == [{"name": "Static", "strength": 1.0}]
    assert cleaned == "a cat {<lora:A:0.8>|<lora:B:0.6>}"
    cleaned, loras = _parse("{2$$<lora:A:0.8>|<lora:B:0.6>}", True)
    assert (cleaned, loras) == ("{2$$<lora:A:0.8>|<lora:B:0.6>}", [])


def test_2_tags_holding_dynamic_syntax_are_left_and_a_double_underscore_name_is_not():
    # loraTags.test.ts. Gradio's tag pattern takes numeric strengths
    # only, so <lora:A:{0.5|0.8}> was never a tag here; the result is the same.
    prompt = "<lora:__my_lora__:0.8> <lora:A:{0.5|0.8}> <lora:foo__bar:1> a cat"
    cleaned, loras = _parse(prompt, True)
    assert loras == [{"name": "foo__bar", "strength": 1.0}]
    assert cleaned == "<lora:__my_lora__:0.8> <lora:A:{0.5|0.8}> a cat"


def test_2_a_json_objects_braces_are_not_a_variant_block():
    # loraTags.test.ts
    prompt = '{"caption": "a|b", "style": "<lora:Static:1.0> {<lora:DynA:0.5>|<lora:DynB:0.8>}"}'
    cleaned, loras = _parse(prompt, True)
    assert loras == [{"name": "Static", "strength": 1.0}]
    assert cleaned == '{"caption": "a|b", "style": " {<lora:DynA:0.5>|<lora:DynB:0.8>}"}'


def test_2_escaped_braces_are_not_a_variant_block():
    # loraTags.test.ts
    _cleaned, loras = _parse("\\{<lora:A:0.8>|<lora:B:0.6>\\}", True)
    assert loras == [{"name": "A", "strength": 0.8}, {"name": "B", "strength": 0.6}]
    assert find_dynamic_variant_spans("\\{<lora:A:0.8>|<lora:B:0.6>\\}") == []
    # loraTags.test.ts (stripLoraTagsByName) has no Gradio twin: the
    # Gradio UI holds no control-LoRA tag migration.


def test_2_a_left_tag_is_not_looked_up_and_off_is_as_before():
    # A left tag is the server's: its name is not checked against GET /loras
    # (an unknown one inside a variant block no longer stops the send).
    prompt = "{<lora:Nope:0.5>|x} <lora:A:1>"
    _c, _l, err = parse_prompt_loras(prompt, KNOWN, "en", skip_dynamic_variants=False)
    assert err == EN["lora_msg_unknown"].format(names="Nope")
    assert _parse(prompt, True) == ("{<lora:Nope:0.5>|x}", [{"name": "A", "strength": 1.0}])
    # Off is the call without the keyword, for every prompt of the tables above.
    for p in (PROMPT, PROMPT_DYN, "{2$$<lora:A:0.8>|<lora:B:0.6>}",
              '{"caption": "a|b", "style": "<lora:Static:1.0> {<lora:DynA:0.5>|<lora:DynB:0.8>}"}',
              "\\{<lora:A:0.8>|<lora:B:0.6>\\}"):
        assert parse_prompt_loras(p, KNOWN, "en") == parse_prompt_loras(
            p, KNOWN, "en", skip_dynamic_variants=False)


def test_2_strip_prompt_loras_reads_the_switch_from_the_settings():
    reads = []

    def handler(request: httpx.Request) -> httpx.Response:
        reads.append(request.url.path)
        return httpx.Response(200, json={"loras": [{"name": n} for n in KNOWN]})

    api = ApiClient(_BASE, client=httpx.Client(transport=httpx.MockTransport(handler)))
    off = {**h3c.SETTINGS, **OFF}
    on = {**h3c.SETTINGS, **ON}
    assert strip_prompt_loras(api, PROMPT_DYN, "en", off) == (
        "a cat {|}", [{"name": "A", "strength": 0.8}, {"name": "B", "strength": 0.6},
                      {"name": "Static", "strength": 1.0}], None)
    assert strip_prompt_loras(api, PROMPT_DYN, "en", on) == (
        "a cat {<lora:A:0.8>|<lora:B:0.6>}", [{"name": "Static", "strength": 1.0}], None)
    # A tag-free prompt reads no list either way.
    n = len(reads)
    assert strip_prompt_loras(api, "a {red|blue} cat", "en", on) == ("a {red|blue} cat", [], None)
    assert len(reads) == n


def test_2_the_batch_rows_keep_their_dynamic_tags_while_on():
    def frozen(**kw):
        rows = [BatchRow(queue=1, wav="a.wav", stat=STAT_WAITING, prompt="{<lora:B:0.6>|dog}"),
                BatchRow(queue=2, wav="b.wav", stat=STAT_WAITING)]
        assert prepare_batch_rows(rows, "a cat <lora:A:0.8>", "add", KNOWN, **kw) is None
        return [(r.send_prompt, r.loras) for r in rows]

    assert frozen() == frozen(skip_dynamic_variants=False) == [
        ("a cat {|dog}", [{"name": "A", "strength": 0.8}, {"name": "B", "strength": 0.6}]),
        ("a cat", [{"name": "A", "strength": 0.8}])]
    assert frozen(skip_dynamic_variants=True) == [
        ("a cat {<lora:B:0.6>|dog}", [{"name": "A", "strength": 0.8}]),
        ("a cat", [{"name": "A", "strength": 0.8}])]


# ============================================== 3-5. every send, off and on ===


class _Wire:
    """Uploads answer ids numbered per store, GET /loras answers :data:`KNOWN`;
    every generate send is recorded raw (``(path, bytes)``) and answered
    ``status`` (409: a single handler stops before polling; 202: a batch row
    runs on, its job polls completed and its video is a few bytes)."""

    def __init__(self, status: int = 409):
        self.status = status
        self.sends: list[tuple[str, bytes]] = []
        self.counters = {"image": 0, "video": 0, "audio": 0}

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        for kind in self.counters:
            if path.endswith(f"/upload/{kind}"):
                self.counters[kind] += 1
                return httpx.Response(200, json={f"{kind}_id": f"{kind[:3]}-{self.counters[kind]}"})
        if path.endswith("/loras"):
            return httpx.Response(200, json={"loras": [{"name": n} for n in KNOWN]})
        if path.endswith("/generate") or path.endswith("/generate/chain"):
            self.sends.append((path, request.read()))
            return httpx.Response(self.status, json={"job_id": f"job-{len(self.sends)}"})
        if path.endswith("/video"):
            return httpx.Response(200, content=b"mp4")
        if "/jobs/" in path:
            return httpx.Response(200, json={"status": "completed"})
        return httpx.Response(404, json={})

    def api(self) -> ApiClient:
        return ApiClient(_BASE, client=httpx.Client(transport=httpx.MockTransport(self.handler)))

    def one(self) -> tuple[str, bytes]:
        (send,) = self.sends
        return send


class _RawServer(h3bc._Server):
    """The batch chain test's backend, keeping each chain send's raw bytes."""

    def __init__(self):
        super().__init__(loras=KNOWN)
        self.raw: list[tuple[str, bytes]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/generate/chain"):
            self.raw.append((request.url.path, request.read()))
        return super().handler(request)


def _kf_args():
    return [(False, None, 0, 0.8)] * KF_MAX_SLOTS


def _png(path):
    Image.new("RGB", (64, 48), (40, 120, 200)).save(path)
    return str(path)


_H3_SAMPLING = {"num_inference_steps": 20, "shift_video": 12.0, "shift_audio": 3.0}


def _generate(tmp, dp, prompt, ktc, *, h3=False, audio=False, references=False):
    """The Generate tab's handler (``dispatch()`` hands it the values as
    keywords): ``dp=None`` is the call made before the three values existed."""
    wire = _Wire()
    kw = dict(dp or {})
    if ktc:
        kw["keep_text_conditioning"] = True
    if h3:
        kw.update(constraints=h3c.H3, **_H3_SAMPLING)
    if references:
        kw.update(reference_enabled=True, reference_pictures=[_png(tmp / "ref.png")])
    src_audio = _wav(tmp / "v.wav", 6.0) if audio else None
    frames = 124 if h3 else 49
    list(make_generate_handler(wire.api())(
        prompt, "", _kf_args(), 640, 384, False, 0, 0, frames, 24, 42, ADAPTER_NONE, 1.0,
        1.0, 1.0, None, {}, "en", 0.01, 1, src_audio, **kw))
    return wire.one()


def _ltx_chain(tmp, dp, prompt, ktc):
    """The Clip Chain handler (``chain_dispatch()`` hands it the values as
    keywords)."""
    wire = _Wire()
    args = _chain_args_ui()
    args[0] = prompt
    kw = dict(dp or {})
    if ktc:
        kw["keep_text_conditioning"] = True
    list(make_chain_handler(wire.api())(*args, **kw))
    return wire.one()


def _batch(tmp, dp, prompt, ktc, *, h3):
    """One A2V batch row, run to its end by the runner (``sync``). ``dp=None``:
    the snapshot and the row freeze made before the three values existed."""
    wav_dir = tmp / "wavs"
    wav_dir.mkdir()
    _wav(wav_dir / "a.wav", 6.0)
    kw = dict(dp or {})
    if h3:
        kw.update(constraints=h3c.H3, source_audio_strength=0.65, **_H3_SAMPLING)
    snap = BatchSnapshot(wav_dir=str(wav_dir), out_dir=str(tmp / "out"), prompt_common=prompt,
                         negative="", prompt_mode="add", width=640, height=384,
                         frame_rate=24.0, seed=1, poll_interval=0.0, poll_timeout_s=30.0,
                         keep_text_conditioning=ktc, **kw)
    rows = [BatchRow(queue=1, wav="a.wav", duration_s=6.0, image="", stat=STAT_WAITING,
                     frames=124 if h3 else 49)]
    freeze = ({} if dp is None
              else {"skip_dynamic_variants": dp["dynamic_prompts_enabled"]})
    assert prepare_batch_rows(rows, snap.prompt_common, snap.prompt_mode, KNOWN,
                              **freeze) is None
    wire = _Wire(status=202)
    started, _ = BatchRunner().start(snap, rows, wire.api(), sync=True)
    assert started is True and rows[0].stat == STAT_DONE
    return wire.one()


def _settings(dp, ktc) -> dict:
    """An H3 screen's Settings values: the screen's defaults (Dynamic Prompts
    off) when ``dp`` is None."""
    return {**(dp or {}), **({"keep_text_conditioning": True} if ktc else {})}


def _h3_chain(tmp, dp, prompt, ktc):
    wire = _Wire()
    list(make_h3_chain_handler(wire.api())(
        *h3c._values(head={"prompt": prompt}, settings=_settings(dp, ktc))))
    return wire.one()


def _h3_edit(tmp, dp, prompt, ktc, *, kind):
    wire = _Wire()
    list(make_h3_edit_handler(wire.api(), kind)(
        *h3e._values(kind, common={"prompt": prompt}, area=h3e._files(kind, tmp),
                     settings=_settings(dp, ktc))))
    return wire.one()


def _h3_batch_chain(tmp, dp, prompt, ktc):
    start = h3bc._dir(tmp / "src", "a.png")
    server = _RawServer()
    h3bc._start(server, h3bc._batch(start, out_dir=tmp / "out", joined=False),
                head={"prompt": prompt}, settings=_settings(dp, ktc))
    (send,) = server.raw
    return send


#: Every Gradio send: name -> (sender, the route).
SENDS = {
    "ltx_single": (lambda t, d, p, k: _generate(t, d, p, k), "/api/v1/generate"),
    "ltx_a2v": (lambda t, d, p, k: _generate(t, d, p, k, audio=True), "/api/v1/generate/chain"),
    "h3_single_references": (lambda t, d, p, k: _generate(t, d, p, k, h3=True, references=True),
                             "/api/v1/generate"),
    "h3_a2v": (lambda t, d, p, k: _generate(t, d, p, k, h3=True, audio=True), "/api/v1/generate"),
    "ltx_batch_a2v": (lambda t, d, p, k: _batch(t, d, p, k, h3=False), "/api/v1/generate/chain"),
    "h3_batch_a2v": (lambda t, d, p, k: _batch(t, d, p, k, h3=True), "/api/v1/generate"),
    "ltx_clip_chain": (_ltx_chain, "/api/v1/generate/chain"),
    "h3_chain": (_h3_chain, "/api/v1/generate/chain"),
    "h3_retake": (lambda t, d, p, k: _h3_edit(t, d, p, k, kind="retake"),
                  "/api/v1/generate/chain"),
    "h3_outpaint": (lambda t, d, p, k: _h3_edit(t, d, p, k, kind="outpaint"), "/api/v1/generate"),
    "h3_inpaint": (lambda t, d, p, k: _h3_edit(t, d, p, k, kind="inpaint"), "/api/v1/generate"),
    "h3_batch_chain": (_h3_batch_chain, "/api/v1/generate/chain"),
}

_counter = itertools.count()


def _send(name, tmp_path, dp, *, prompt=PROMPT, ktc=False) -> tuple[str, bytes]:
    sender, route = SENDS[name]
    tmp = tmp_path / f"s{next(_counter)}"
    tmp.mkdir()
    path, raw = sender(tmp, dp, prompt, ktc)
    assert path == route
    return path, raw


@pytest.mark.parametrize("name", SENDS)
def test_3_off_every_send_is_byte_identical_to_the_call_before(name, tmp_path):
    """buildA2vChainPayload.test.ts / chainUtils.test.ts's
    rule on every Gradio send: off, the bytes are those of the call without the
    three values (the H3 screens read every Settings value by name, so there
    their defaults are that call), whatever the other two say."""
    _path, before = _send(name, tmp_path, None)
    assert _send(name, tmp_path, OFF)[1] == before
    assert _send(name, tmp_path, OFF_MOVED)[1] == before
    assert b"dynamic_prompts" not in before
    # The same holds next to a Settings key that is on.
    _path, before = _send(name, tmp_path, None, ktc=True)
    assert _send(name, tmp_path, OFF_MOVED, ktc=True)[1] == before
    assert b"dynamic_prompts" not in before


@pytest.mark.parametrize("name", SENDS)
def test_4_on_the_keys_ride_right_after_the_settings_keys(name, tmp_path):
    """The panel spreads ``dynamicPromptsRequestFields`` right after its
    acceleration fields on every builder; here they follow the send's last
    Settings key (the conditioning cache, which every family takes) and
    nothing else in the body moves."""
    off = json.loads(_send(name, tmp_path, OFF, ktc=True)[1])
    on = json.loads(_send(name, tmp_path, ON_ALL, ktc=True)[1])
    assert {k: v for k, v in on.items() if k not in DYNAMIC_PROMPTS_FIELDS} == off
    assert [k for k in on if k not in DYNAMIC_PROMPTS_FIELDS] == list(off)
    keys = list(on)
    i = keys.index("keep_text_conditioning")
    assert keys[i + 1:i + 4] == list(DYNAMIC_PROMPTS_FIELDS)
    assert [on[k] for k in DYNAMIC_PROMPTS_FIELDS] == [True, True, False]
    # The other two at the server's defaults: the switch alone
    # (dynamicPromptsSettings.test.ts).
    on = json.loads(_send(name, tmp_path, ON)[1])
    assert [k for k in on if k.startswith("dynamic_prompts")] == ["dynamic_prompts_enabled"]
    assert on["dynamic_prompts_enabled"] is True


@pytest.mark.parametrize("name", SENDS)
def test_5_on_every_send_leaves_the_dynamic_tags_for_the_server(name, tmp_path):
    # useGenerationForm.test.ts: off, all three tags are taken out;
    # on, the two inside the variant block stay in the prompt.
    off = json.loads(_send(name, tmp_path, OFF, prompt=PROMPT_DYN)[1])
    assert off["loras"] == [{"name": "A", "strength": 0.8}, {"name": "B", "strength": 0.6},
                            {"name": "Static", "strength": 1.0}]
    assert off["prompt"] == "a cat {|}"                     # as it always was
    on = json.loads(_send(name, tmp_path, ON_ALL, prompt=PROMPT_DYN)[1])
    assert on["prompt"] == "a cat {<lora:A:0.8>|<lora:B:0.6>}"
    assert on["loras"] == [{"name": "Static", "strength": 1.0}]


@pytest.mark.parametrize("dp", [OFF, OFF_MOVED, ON, ON_ALL])
def test_5_the_generation_settings_keys_do_not_drift_from_build_generate_payload(dp):
    """``generation_settings_fields`` (every screen using GenerationShared)
    against the Generate tab's builder, the Dynamic Prompts keys included
    (test_gradio_h3_chain.py's test 9, with the three values)."""
    s = {**h3c.SETTINGS, **dp, "keep_text_conditioning": True}
    ours = {**h3_sampling_fields(h3c.H3, s, 8, 12.0, 3.0),
            **generation_settings_fields(h3c.H3, s)}
    gp = build_generate_payload(
        prompt="p", negative_prompt="", width=640, height=384, crop_output=None,
        num_frames=124, frame_rate=24, seed=1, conditioning_images=[], constraints=h3c.H3,
        num_inference_steps=8, shift_video=12.0, shift_audio=3.0,
        keep_text_conditioning=True, **dp)
    tail = list(gp)[list(gp).index("num_inference_steps"):]
    assert [k for k in tail if k in ours or k.startswith("dynamic_prompts")] == list(ours)
    assert {k: gp[k] for k in ours} == ours


# ================================================ 6. the screen's wiring ===


def _box(demo, key):
    (box,) = [c for c in demo.blocks.values() if isinstance(c, gr.Checkbox) and c.label == EN[key]]
    return box


def _dp_boxes(demo) -> list:
    return [_box(demo, key) for key in ("dp_lbl_enabled", "dp_lbl_link_seed",
                                        "dp_lbl_write_template")]


#: The screens that read GenerationShared's tail by name: the H3 ones, then LTX's Edit
#: tab (gradio_ui/ltx_edit_ui.py, with its Alpha Gen area), the Clip Chain
#: tab's Batch i2v-long Start and the Generate tab's Batch i2v Start
#: (gradio_ui/ltx_batch_i2v_ui.py), in sorted order. "together" is the H3 chain
#: tab's live lines (generation_shared.wire_together).
_H3_FLOWS = ["h3_batch_chain_start", "h3_chain_generate",
             "h3_edit_inpaint_generate", "h3_edit_on_inpaint_guide",
             "h3_edit_on_outpaint_guide", "h3_edit_outpaint_generate",
             "h3_edit_retake_generate", "ltx_alpha_generate", "ltx_batch_i2v_long_start",
             "ltx_batch_i2v_start",
             "ltx_edit_inpaint_generate", "ltx_edit_on_inpaint_guide",
             "ltx_edit_on_outpaint_guide", "ltx_edit_outpaint_generate",
             "ltx_edit_retake_generate", "together"]


def test_6_the_settings_tab_has_the_three_checkboxes_at_the_servers_defaults():
    demo = build_ui(_BASE, api_key=None)
    boxes = _dp_boxes(demo)
    assert [b.value for b in boxes] == [False, False, True]
    assert [b.info for b in boxes] == [None, EN["dp_info_link_seed"],
                                       EN["dp_info_write_template"]]
    # The syntax note: its own Markdown block, "$$" not read as a formula.
    (note,) = [c for c, k, a in demo.label_registry if (k, a) == ("dp_note", "value")]
    assert isinstance(note, gr.Markdown)
    assert (note.value, note.latex_delimiters) == (EN["dp_note"], [])
    assert all(b.visible is not False and b.interactive is not False for b in boxes)
    (settings_tab,) = [b for b in demo.blocks.values()
                       if isinstance(b, gr.Tab) and b.label == EN["tab_settings"]]
    under = h3c._components_under(settings_tab)
    assert all(b in under for b in boxes)
    # Under their own heading, right after the Output section.
    keys = [k for c, k, a in demo.label_registry
            if a == "value" and c in under and k.endswith("section_title")]
    assert keys[keys.index("output_section_title") + 1] == "dp_section_title"
    heading = {k: under.index(c) for c, k, a in demo.label_registry
               if a == "value" and c in under and k in ("dp_section_title", "h_server")}
    at = [under.index(b) for b in boxes]
    assert (heading["dp_section_title"] < at[0] < under.index(note) < at[1] < at[2]
            < heading["h_server"])
    # Not closed by any base model (every family takes them) and not saved:
    # no gate, no page-load hook (ui.py's four page-load events).
    assert not [c for c in GATED_CONTROLS if c.startswith("dp")]
    assert sum(1 for d in demo.fns.values() if any(t[1] == "load" for t in d.targets)) == 4


def test_6_every_send_takes_the_three_after_the_last_settings_row():
    demo = build_ui(_BASE, api_key=None)
    boxes = _dp_boxes(demo)
    for box in boxes:
        names = sorted(getattr(d.fn, "__name__", "") for d in demo.fns.values()
                       if box in getattr(d, "inputs", []))
        assert names == ["chain_dispatch", "dispatch", *_H3_FLOWS], names
    te_read = _box(demo, "accel_lbl_te_combined_read")
    cache = _box(demo, "accel_lbl_keep_text_conditioning")
    seen = set()
    for dep in demo.fns.values():
        name = getattr(dep.fn, "__name__", "")
        ins = list(getattr(dep, "inputs", []))
        if name == "chain_dispatch":
            # Appended after the conditioning cache, last before the tab's
            # extras block and keyframe rows.
            ins = ins[:-len(CHAIN_EXTRA_DEFAULTS) - len(h3c.LTX_KEYFRAME_DEFAULTS)]
            assert ins[-4] is cache and ins[-3:] == boxes
            seen.add(name)
        elif name in ("dispatch", *_H3_FLOWS) and (name != "together" or te_read in ins):
            # dispatch(): ahead of the NAG block; the shared screens: the end of
            # GenerationShared.settings (GENERATION_SETTINGS_FIELDS).
            i = ins.index(te_read)
            assert ins[i + 1:i + 4] == boxes, name
            seen.add(name)
    assert seen == {"chain_dispatch", "dispatch", *_H3_FLOWS}
    assert GENERATION_SETTINGS_FIELDS[-3:] == DYNAMIC_PROMPTS_FIELDS


def _dispatch_args(dp, prompt, *, batch_rows=None, wav_dir=""):
    """ui.py dispatch()'s 62 scalar positionals (no keyframe tail), LTX."""
    return [
        prompt, "", 640, 384, False, 0, 0, 49, 24.0, -1, ADAPTER_NONE, 1.0, 1.0, 1.0, None, {},
        "en", 0.01, 1, None, batch_rows is not None, batch_rows or [], wav_dir,
        "same", "", "add", "", True, {}, 20, 12.0, 3.0, True, "off", False, 20, 2,
        0.5, {"transformer_role": None, "transformer_quant_class": None},
        False, None, None, None, False, False, False,
        *[dp[k] for k in DYNAMIC_PROMPTS_FIELDS],
        False, 11.0, 2.5, 0.25, "nag", 1.0, "sage", True, False, True, "default",
        False, True,
    ]


def _dispatch(demo):
    (dep,) = [d for d in demo.fns.values() if getattr(d.fn, "__name__", "") == "dispatch"]
    return dep.fn


def test_6_dispatch_hands_the_three_to_the_single_send():
    demo = build_ui(_BASE, api_key=None)
    wire = _Wire()
    demo.api._client = wire.api()._client
    args = _dispatch_args(ON_ALL, PROMPT_DYN)
    assert len(args) == 62
    list(_dispatch(demo)(*args))
    body = json.loads(wire.one()[1])
    assert [body[k] for k in DYNAMIC_PROMPTS_FIELDS] == [True, True, False]
    assert body["prompt"] == "a cat {<lora:A:0.8>|<lora:B:0.6>}"
    # Off: the bytes of the handler called as dispatch() called it before.
    wire.sends.clear()
    list(_dispatch(demo)(*_dispatch_args(OFF_MOVED, PROMPT_DYN)))
    _path, raw = wire.one()
    before = _Wire()
    list(make_generate_handler(before.api())(
        PROMPT_DYN, "", [], 640, 384, False, 0, 0, 49, 24.0, -1, ADAPTER_NONE, 1.0, 1.0, 1.0,
        None, {}, "en", 0.01, 1, None, nag_enabled=False, nag_scale=11.0, nag_tau=2.5,
        nag_alpha=0.25, neg_method="nag", vsf_scale=1.0, attention_backend="sage",
        block_swap_prefetch=True, keep_resident=False, fused_gguf_dequant_kernel=True,
        vae_mode="default", keep_resident_embeddings=False, embed_mp4_metadata=True,
        constraints=scope_constraints({}), num_inference_steps=20, shift_video=12.0,
        shift_audio=3.0, vram16_mode=True, pi_h3="off", sol_vae=False, spark_h3=False,
        spark_h3_ratio_percent=20, spark_h3_full_steps=2, source_audio_strength=0.5,
        transformer_role=None, reference_enabled=False, reference_pictures=None,
        reference_videos=None, reference_audios=None, keep_reference_latents=False,
        keep_text_conditioning=False, te_combined_read=False))
    assert raw == before.one()[1]


def test_6_dispatch_freezes_the_three_into_the_batch(monkeypatch, tmp_path):
    started = {}

    class _Runner:
        def start(self, snapshot, rows, api):
            started["snapshot"], started["rows"] = snapshot, rows
            return True, ""

    monkeypatch.setattr(ui_mod, "get_runner", lambda: _Runner())
    demo = build_ui(_BASE, api_key=None)
    demo.api._client = _Wire().api()._client
    for dp, send_prompt in ((ON_ALL, "a cat {<lora:A:0.8>|<lora:B:0.6>}"),
                            (OFF_MOVED, "a cat {|}")):
        rows = [BatchRow(queue=1, wav="a.wav", stat=STAT_WAITING, frames=49)]
        out = list(_dispatch(demo)(*_dispatch_args(dp, PROMPT_DYN, batch_rows=rows,
                                                   wav_dir=str(tmp_path))))
        assert out == [(EN["batch_msg_started"].format(n=1), "", None)]
        snap = started["snapshot"]
        assert [getattr(snap, k) for k in DYNAMIC_PROMPTS_FIELDS] == [
            dp[k] for k in DYNAMIC_PROMPTS_FIELDS]
        assert started["rows"][0].send_prompt == send_prompt


def _chain_tab_body(demo, dp, ktc=False) -> bytes:
    wire = _Wire()
    demo.api._client = wire.api()._client
    trailing = ["sage", True, False, True, "default", False, True, "standard",
                False, 20, 2, ktc, *[dp[k] for k in DYNAMIC_PROMPTS_FIELDS],
                *CHAIN_EXTRA_DEFAULTS.values(), *h3c.LTX_KEYFRAME_DEFAULTS]
    args = _chain_args_ui()
    args[0] = PROMPT_DYN
    list(demo.chain_dispatch(*args, *trailing))
    return wire.one()[1]


def test_6_the_clip_chain_tab_hands_the_three_to_the_chain_send():
    demo = build_ui(_BASE, api_key=None)
    # Off: the bytes of the handler called as the tab called it before.
    before = _Wire()
    args = _chain_args_ui()
    args[0] = PROMPT_DYN
    list(make_chain_handler(before.api())(
        *args, attention_backend="sage", block_swap_prefetch=True, keep_resident=False,
        fused_gguf_dequant_kernel=True, vae_mode="default", keep_resident_embeddings=False,
        embed_mp4_metadata=True, stage2_window="standard", spark_h3=False,
        spark_h3_ratio_percent=20, spark_h3_full_steps=2, keep_text_conditioning=False))
    assert _chain_tab_body(demo, OFF_MOVED) == before.one()[1]
    on = json.loads(_chain_tab_body(demo, ON_ALL, ktc=True))
    assert list(on)[-4:] == ["keep_text_conditioning", *DYNAMIC_PROMPTS_FIELDS]
    assert [on[k] for k in DYNAMIC_PROMPTS_FIELDS] == [True, True, False]
    assert on["prompt"] == "a cat {<lora:A:0.8>|<lora:B:0.6>}"
    assert on["loras"] == [{"name": "Static", "strength": 1.0}]


# ============================================= 7. the language switch ===

#: The operation panel's Toolbox > Prompts wording (i18n/strings.ts, English
#: and Japanese).
PANEL = {
    "en": {"dp_section_title": "Dynamic prompts", "dp_lbl_enabled": "Dynamic prompts",
           "dp_lbl_link_seed": "Link to generation seed",
           "dp_info_link_seed": ("When on, the same generation seed reproduces the same prompt "
                                 "expansion. When off, each run expands independently even "
                                 "with a fixed seed."),
           "dp_lbl_write_template": "Also record the original prompt in metadata",
           "dp_info_write_template": ("Records the pre-expansion template alongside the "
                                      "expanded prompt in metadata.json and mp4 metadata.")},
    "ja": {"dp_section_title": "Dynamic prompts", "dp_lbl_enabled": "Dynamic prompts",
           "dp_lbl_link_seed": "シード連動",
           "dp_info_link_seed": ("オンにすると同じシードで同じ展開結果を再現します。オフのときは"
                                 "シード固定でも生成ごとに別の展開になります。"),
           "dp_lbl_write_template": "メタデータに元のプロンプトも記録",
           "dp_info_write_template": ("展開後のプロンプトとあわせて、展開前のテンプレートも "
                                      "metadata.json と mp4 メタデータに記録します。")},
}


def test_7_the_texts_are_the_panels_in_both_languages():
    for lang in ("en", "ja"):
        for key, text in PANEL[lang].items():
            assert LABELS[lang][key] == text, (lang, key)
    # The switch's note: the panel's syntax and wildcards notes
    # (strings.ts), the syntax in Markdown code spans.
    for lang, words in (("en", ("Syntax:", "wildcards/", "`__name__`", "`{a|b|c}`")),
                        ("ja", ("基本記法:", "wildcards/", "`__name__`", "`{a|b|c}`"))):
        assert all(w in LABELS[lang]["dp_note"] for w in words), lang


def test_7_the_three_switch_language():
    demo = build_ui(_BASE, api_key=None)
    registry = demo.label_registry
    updates = demo.switch_language("ja", {}, None)
    assert len(updates) == len(registry) + 2
    for key, attr in (("dp_section_title", "value"), ("dp_lbl_enabled", "label"),
                      ("dp_note", "value"), ("dp_lbl_link_seed", "label"),
                      ("dp_info_link_seed", "info"), ("dp_lbl_write_template", "label"),
                      ("dp_info_write_template", "info")):
        (idx,) = [i for i, (_c, k, a) in enumerate(registry) if k == key and a == attr]
        assert updates[idx][attr] in (JA[key], f"### {JA[key]}"), (key, updates[idx])
    for key in ("dp_lbl_link_seed", "dp_info_link_seed", "dp_lbl_write_template",
                "dp_info_write_template", "dp_note"):
        assert EN[key] != JA[key], key


# ===================================== 8. accepted and recorded by the server ===


def _done(out) -> str:
    assert out[-1][0].startswith("Completed"), out[-1]
    return next(job for _msg, job, _v in reversed(out) if job)


def test_8_ltx_single_the_server_expands_and_records_it(client, tmp_path):
    _setup_wildcards(client, tmp_path)
    _setup_loras(client, tmp_path)
    api = ApiClient(_BASE, client=client)
    prompt = "a {red|blue} harbour {<lora:styleA:0.8>|<lora:styleA:0.8>} <lora:styleB:0.5>"
    out = list(make_generate_handler(api)(
        prompt, "", _kf_args(), 512, 384, False, 0, 0, 25, 24, 42, ADAPTER_NONE, 1.0, 1.0,
        1.0, None, {}, "en", 0.01, 1, None, dynamic_prompts_enabled=True,
        dynamic_prompts_link_seed=True))
    meta = _read_metadata(client, _done(out))
    # The screen took the plain tag out and left the one in the block.
    template = "a {red|blue} harbour {<lora:styleA:0.8>|<lora:styleA:0.8>}"
    assert meta["dynamic_prompts"] == {"enabled": True, "seed_linked": True,
                                       "prompt_seed": meta["seed_used"],
                                       "prompt_template": template}
    assert meta["request"]["prompt"] in ("a red harbour", "a blue harbour")
    assert [(lo["name"], lo["strength"]) for lo in meta["request"]["loras"]] == [
        ("styleB", 0.5), ("styleA", 0.8)]
    # Without the template: the server records no dynamic_prompts.
    out = list(make_generate_handler(api)(
        "a {red|blue} harbour", "", _kf_args(), 512, 384, False, 0, 0, 25, 24, 42,
        ADAPTER_NONE, 1.0, 1.0, 1.0, None, {}, "en", 0.01, 1, None,
        dynamic_prompts_enabled=True, dynamic_prompts_write_template=False))
    meta = _read_metadata(client, _done(out))
    assert "dynamic_prompts" not in meta
    assert meta["request"]["prompt"] in ("a red harbour", "a blue harbour")


def test_8_ltx_clip_chain_the_server_records_it(client, tmp_path):
    _setup_wildcards(client, tmp_path)
    api = ApiClient(_BASE, client=client)
    slots = [True, "", 25, True, "{waves|gulls}", 25] + [False, "", 25] * 22
    out = list(make_chain_handler(api)(
        "a {red|blue} coast", "", 512, 384, False, 0, 0, 24, 42, 3, 0.5, *slots,
        {}, "en", 0.01, 1, dynamic_prompts_enabled=True))
    meta = _read_metadata(client, _done(out))
    dp = meta["dynamic_prompts"]
    assert (dp["enabled"], dp["seed_linked"], dp["prompt_template"]) == (
        True, False, "a {red|blue} coast")
    assert dp["clip_prompt_templates"] == [None, "{waves|gulls}"]
    assert meta["request"]["prompt"] in ("a red coast", "a blue coast")
    assert meta["request"]["clips"][1]["prompt"] in ("waves", "gulls")


def test_8_h3_single_the_server_records_it(three_family_client, tmp_path):
    _activate(three_family_client, "MiniMaxH3")
    _setup_wildcards(three_family_client, tmp_path)
    api = ApiClient(_BASE, client=three_family_client)
    scope = h3c._h3_scope(three_family_client)
    out = list(make_generate_handler(api)(
        "a {red|blue} cat", "", _kf_args(), 512, 320, False, 0, 0, 22, 24, 42, ADAPTER_NONE,
        1.0, 1.0, 1.0, None, {}, "en", 0.01, 1, None, constraints=scope["constraints"],
        num_inference_steps=20, shift_video=12.0, shift_audio=3.0,
        dynamic_prompts_enabled=True, dynamic_prompts_link_seed=True))
    meta = _read_metadata(three_family_client, _done(out))
    assert meta["dynamic_prompts"] == {"enabled": True, "seed_linked": True,
                                       "prompt_seed": meta["seed_used"],
                                       "prompt_template": "a {red|blue} cat"}
    assert meta["request"]["prompt"] in ("a red cat", "a blue cat")


def test_8_h3_chain_the_server_records_it(three_family_client, tmp_path):
    _activate(three_family_client, "MiniMaxH3")
    _setup_wildcards(three_family_client, tmp_path)
    _api, _job, meta = h3c._accepted(
        three_family_client, head={"prompt": "a {red|blue} cat"},
        slots=[{"frames": 22}, {"frames": 39, "prompt": "{runs|sits}"}], settings=ON)
    dp = meta["dynamic_prompts"]
    assert (dp["enabled"], dp["seed_linked"], dp["prompt_template"]) == (
        True, False, "a {red|blue} cat")
    assert dp["clip_prompt_templates"] == [None, "{runs|sits}"]
    assert meta["request"]["prompt"] in ("a red cat", "a blue cat")
