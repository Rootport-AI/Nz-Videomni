"""Unit tests for ``services/dynamic_prompts.py``."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import pytest

from services import dynamic_prompts as dp
from services.dynamic_prompts import (
    WildcardCycleError,
    WildcardStore,
    choose_without_replacement,
    expand_dynamic_prompt,
    strip_comments,
)


# --------------------------------------------------------------------------- #
# Inline variants, weights, multi-select & fallbacks
# --------------------------------------------------------------------------- #


def test_basic_variant_empty_option_and_opt_ws_trim():
    rng = random.Random(42)
    seen = {expand_dynamic_prompt("{ red | blue | green }", rng=rng) for _ in range(40)}
    assert seen == {"red", "blue", "green"}

    seen_empty = {expand_dynamic_prompt("{|hot,}tea", rng=random.Random(i)) for i in range(30)}
    assert seen_empty == {"tea", "hot,tea"}

    assert expand_dynamic_prompt("{|}", rng=random.Random(1)) == ""


def test_nested_variants_and_determinism():
    tpl = "a {{red|crimson}|{blue|navy}} {car|truck}"
    r1 = expand_dynamic_prompt(tpl, rng=random.Random(12345))
    r2 = expand_dynamic_prompt(tpl, rng=random.Random(12345))
    assert r1 == r2
    assert r1.split()[1] in {"red", "crimson", "blue", "navy"}
    assert r1.split()[2] in {"car", "truck"}


def test_weights_zero_excluded_and_all_zero_fallback(caplog):
    # Weight 0 candidate must never be picked while a positive candidate exists.
    results = {
        expand_dynamic_prompt("{0::never|2::always}", rng=random.Random(i))
        for i in range(50)
    }
    assert results == {"always"}

    # All-zero weights fall back to uniform selection with a warning (no 500).
    with caplog.at_level(logging.WARNING, logger="ltx.dynamic_prompts"):
        val = expand_dynamic_prompt("{0::alpha|0::beta}", rng=random.Random(7))
    assert val in {"alpha", "beta"}
    assert any("non-positive weight" in rec.getMessage() for rec in caplog.records)

    # Invalid weight forms (-1, underscore numeric, nan/inf) are NOT parsed as weights.
    invalid = {
        expand_dynamic_prompt("{-1::a|1_0::b|nan::c}", rng=random.Random(i))
        for i in range(50)
    }
    assert invalid == {"-1::a", "1_0::b", "nan::c"}


def test_multi_select_ranges_separators_and_without_replacement():
    # Exact N with default comma separator
    out = expand_dynamic_prompt("{2$$a|b|c}", rng=random.Random(1))
    parts = out.split(",")
    assert len(parts) == 2 and len(set(parts)) == 2 and set(parts) <= {"a", "b", "c"}

    # Custom separator (including pipe inside separator)
    out_and = expand_dynamic_prompt("{2$$ and $$a|b}", rng=random.Random(2))
    assert out_and in {"a and b", "b and a"}

    out_pipe = expand_dynamic_prompt("{2$$ | $$a|b}", rng=random.Random(3))
    assert out_pipe in {"a | b", "b | a"}

    # Range N-M, -M, N-, 0$$, reversed M-N
    counts_nm = {
        len(expand_dynamic_prompt("{1-3$$a|b|c}", rng=random.Random(i)).split(","))
        for i in range(40)
    }
    assert counts_nm == {1, 2, 3}

    counts_to_m = {
        len(expand_dynamic_prompt("{-2$$a|b|c}", rng=random.Random(i)).split(","))
        for i in range(40)
    }
    assert counts_to_m == {1, 2}

    counts_from_n = {
        len(expand_dynamic_prompt("{2-$$a|b|c}", rng=random.Random(i)).split(","))
        for i in range(40)
    }
    assert counts_from_n == {2, 3}

    assert expand_dynamic_prompt("{0$$a|b}", rng=random.Random(1)) == ""
    assert expand_dynamic_prompt("{-0$$a|b}", rng=random.Random(1)) == ""

    out_rev = expand_dynamic_prompt("{3-1$$a|b|c}", rng=random.Random(5))
    assert 1 <= len(out_rev.split(",")) <= 3


def test_malformed_bound_expr_and_unbalanced_braces_fallback():
    # Invalid $$ with '|' falls back to range-less variant; without '|' stays literal.
    res = {expand_dynamic_prompt("{-$$a|b}", rng=random.Random(i)) for i in range(30)}
    assert res == {"-$$a", "b"}

    assert expand_dynamic_prompt("{foo$$bar}", rng=random.Random(1)) == "{foo$$bar}"

    # Unclosed '{' and isolated '}' stay literal without crashing.
    assert expand_dynamic_prompt("{a|b", rng=random.Random(1)) == "{a|b"
    assert expand_dynamic_prompt("a}b", rng=random.Random(1)) == "a}b"
    out = expand_dynamic_prompt("{a|{b|c}", rng=random.Random(1))
    assert out in {"{a|b", "{a|c"}


def test_choose_without_replacement_excludes_zero_and_handles_edge_cases():
    rng = random.Random(0)
    picked = choose_without_replacement(["zero", "a", "b"], [0.0, 1.0, 2.0], 5, rng)
    assert set(picked) == {"a", "b"}
    assert choose_without_replacement(["a", "b"], [1.0, 1.0], 0, rng) == []
    assert choose_without_replacement([], [], 2, rng) == []


# --------------------------------------------------------------------------- #
# Comments, escapes & JSON protection
# --------------------------------------------------------------------------- #


def test_strip_comments_full_line_inline_and_json_protection():
    # Full-line comment removed with its newline (no blank line injected)
    assert strip_comments("line1\n# comment\nline2") == "line1\nline2"
    assert strip_comments("line1\r\n  # indented\r\nline2") == "line1\r\nline2"
    assert strip_comments("# leading\nline1") == "line1"
    assert strip_comments("line1\n# trailing") == "line1"
    assert strip_comments("line1\r\n# trailing") == "line1"
    assert strip_comments("# only") == ""

    # Inline comment outside JSON strings, preserving newline, hex colors, escaped \#
    assert strip_comments("cat # inline comment\ndog") == "cat\ndog"
    assert strip_comments("cat\t#\tdog") == "cat"
    assert strip_comments("cat #") == "cat"
    assert strip_comments("color #ff0000") == "color #ff0000"
    assert strip_comments(r"keep \# hash # strip this") == r"keep \# hash"

    # Inside JSON strings (including escaped \"), '#' is never stripped
    json_line = '{"note": "item # 1 \\" # still inside", "hex": "#ff0000"} # real comment'
    assert strip_comments(json_line) == '{"note": "item # 1 \\" # still inside", "hex": "#ff0000"}'


def test_escapes_only_reserved_characters():
    assert expand_dynamic_prompt(r"\{a|b\}", rng=random.Random(1)) == "{a|b}"
    assert expand_dynamic_prompt(r"{a\|b|c}", rng=random.Random(1)) in {"a|b", "c"}
    assert expand_dynamic_prompt(r"\\{a|a}", rng=random.Random(1)) == r"\a"
    assert expand_dynamic_prompt(r"\# not comment", rng=random.Random(1)) == "# not comment"
    assert expand_dynamic_prompt(r"\_\_not_wc\_\_", rng=random.Random(1)) == "__not_wc__"
    # Non-reserved backslashes are preserved verbatim (e.g. Windows paths)
    assert expand_dynamic_prompt(r"C:\path\new\file", rng=random.Random(1)) == r"C:\path\new\file"


def test_json_prompt_protection(tmp_path):
    (tmp_path / "weather.txt").write_text("rain\n", encoding="utf-8")
    tpl = (
        '{\n'
        '  "scene": "{sunny|cloudy}",\n'
        '  "caption": "a|b",\n'
        '  "price": "10$$",\n'
        '  "weather": "__weather__",\n'
        '  "nested": {"mood": "{calm|calm}", "pipe": "x|y"}\n'
        '}'
    )
    out = expand_dynamic_prompt(tpl, wildcards_dir=tmp_path, rng=random.Random(1))
    assert out.startswith("{\n") and out.endswith("\n}")
    assert '"caption": "a|b"' in out
    assert '"price": "10$$"' in out
    assert '"weather": "rain"' in out
    assert '"nested": {"mood": "calm", "pipe": "x|y"}' in out
    assert '"scene": "sunny"' in out or '"scene": "cloudy"' in out

    # Empty braces and single literal braced word preserved
    assert expand_dynamic_prompt("{}", rng=random.Random(1)) == "{}"
    assert expand_dynamic_prompt("{literal}", rng=random.Random(1)) == "{literal}"


# --------------------------------------------------------------------------- #
# Wildcard boundary rules
# --------------------------------------------------------------------------- #


def test_wildcard_boundary_rules(tmp_path):
    (tmp_path / "my_lora.txt").write_text("anime_v1\n", encoding="utf-8")
    (tmp_path / "foo.txt").write_text("FOO\n", encoding="utf-8")
    (tmp_path / "bar.txt").write_text("BAR\n", encoding="utf-8")
    (tmp_path / "sky.txt").write_text("空\n", encoding="utf-8")

    # Recognized when bounded by non-[A-Za-z0-9_]
    assert (
        expand_dynamic_prompt("<lora:__my_lora__:0.8>", wildcards_dir=tmp_path)
        == "<lora:anime_v1:0.8>"
    )
    assert expand_dynamic_prompt("(__foo__)", wildcards_dir=tmp_path) == "(FOO)"
    assert expand_dynamic_prompt("青い__sky__", wildcards_dir=tmp_path) == "青い空"

    # NOT recognized when adjacent to [A-Za-z0-9_] or malformed underscores
    for literal in (
        "<lora:foo__bar:1>",
        "___bar___",
        "foo___bar__",
        "____",
        "__foo__bar__",
        "__ foo__",
        "__foo __",
    ):
        assert expand_dynamic_prompt(literal, wildcards_dir=tmp_path) == literal


# --------------------------------------------------------------------------- #
# WildcardStore: .txt, .yaml/.yml, glob, collisions, on-demand & security
# --------------------------------------------------------------------------- #


def test_wildcards_txt_yaml_glob_fallback_and_collision(tmp_path, caplog):
    # .txt with blank lines, comments, weights, and invalid UTF-8 byte tolerance
    (tmp_path / "colors.txt").write_bytes(
        b"# comment\n\n2::red\n0::never\nblue\n\xffbadutf8\n"
    )
    # Same-name collision with .yaml root list -> merged in ascending file path order
    (tmp_path / "colors.yaml").write_text("- green\n", encoding="utf-8")

    # Nested directory + root dict YAML (filename NOT included in key path)
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "palette.yml").write_text(
        "themes:\n"
        "  warm:\n"
        "    - text: amber\n"
        "      weight: 2\n"
        "    - content: gold\n"
        "      weight: 1.5\n"
        "  empty_node: null\n",
        encoding="utf-8",
    )
    (sub / "leaf.txt").write_text("deep_value\n", encoding="utf-8")

    # Empty YAML and broken YAML (warn & skip)
    (tmp_path / "empty.yaml").write_text("# only comment\n", encoding="utf-8")
    (tmp_path / "broken.yaml").write_text("a: [unclosed\n", encoding="utf-8")

    # Invalid YAML entries (bool weight, negative, NaN, inf, non-string)
    (tmp_path / "guarded.yaml").write_text(
        "- text: ok_item\n"
        "  weight: 1\n"
        "- text: bool_weight\n"
        "  weight: true\n"
        "- text: neg_weight\n"
        "  weight: -1\n"
        "- text: nan_weight\n"
        "  weight: .nan\n"
        "- text: inf_weight\n"
        "  weight: .inf\n"
        "- text: 123\n"
        "- 999\n"
        "- true\n",
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING, logger="ltx.dynamic_prompts"):
        store = WildcardStore(tmp_path)

    # Same-name collision merged colors.txt then colors.yaml
    color_texts = [opt.text for opt in store.resolve("colors")]
    assert color_texts[0] == "red"
    assert color_texts[-1] == "green"

    # Root dict YAML flattened without filename
    warm_texts = [opt.text for opt in store.resolve("themes/warm")]
    assert warm_texts == ["amber", "gold"]

    # Fallback **/{pattern} finds sub/leaf via __leaf__
    assert [opt.text for opt in store.resolve("leaf")] == ["deep_value"]
    # Windows backslash normalization
    assert [opt.text for opt in store.resolve(r"sub\leaf")] == ["deep_value"]

    # Guarded YAML kept ONLY ok_item
    assert [opt.text for opt in store.resolve("guarded")] == ["ok_item"]

    # Unmatched wildcard warns and stays literal
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ltx.dynamic_prompts"):
        assert expand_dynamic_prompt("__does_not_exist__", wildcards_dir=tmp_path) == "__does_not_exist__"
    assert any("Wildcard not found" in rec.getMessage() for rec in caplog.records)

    # '..' pattern is rejected as unmatched
    assert expand_dynamic_prompt("__../secret__", wildcards_dir=tmp_path) == "__../secret__"


def test_wildcards_on_demand_refresh_and_zero_io_without_double_underscore(tmp_path, monkeypatch):
    # No '__' in template -> WildcardStore must never be constructed
    called = False

    def fail_init(self, root_dir):  # pragma: no cover - must not be called
        nonlocal called
        called = True
        raise AssertionError("WildcardStore should not scan disk when no wildcard is used")

    monkeypatch.setattr(WildcardStore, "__init__", fail_init)
    assert expand_dynamic_prompt("{a|a}", wildcards_dir=tmp_path, rng=random.Random(1)) == "a"
    assert called is False
    monkeypatch.undo()

    # On-demand scan immediately picks up file edits
    f = tmp_path / "mood.txt"
    f.write_text("calm\n", encoding="utf-8")
    assert expand_dynamic_prompt("__mood__", wildcards_dir=tmp_path) == "calm"
    f.write_text("energetic\n", encoding="utf-8")
    assert expand_dynamic_prompt("__mood__", wildcards_dir=tmp_path) == "energetic"


def test_wildcards_missing_dir_and_security_guards(tmp_path, monkeypatch):
    # Missing directory -> empty store, no crash
    missing = tmp_path / "nonexistent"
    assert WildcardStore(missing).collections == {}

    # Hidden files / directories are ignored
    wc_root = tmp_path / "wildcards"
    wc_root.mkdir()
    (wc_root / ".secret.txt").write_text("hidden_file\n", encoding="utf-8")
    hidden_dir = wc_root / ".hidden"
    hidden_dir.mkdir()
    (hidden_dir / "inside.txt").write_text("hidden_dir\n", encoding="utf-8")
    (wc_root / "safe.txt").write_text("safe_val\n", encoding="utf-8")

    # Outside file for escape/symlink test
    outside = tmp_path / "outside.txt"
    outside.write_text("LEAKED\n", encoding="utf-8")

    # Try creating an OS symlink when privileges permit; also test guard directly
    link_path = wc_root / "evil.txt"
    try:
        link_path.symlink_to(outside)
    except OSError:
        # Unprivileged Windows environment: simulate symlink detection directly
        (wc_root / "evil.txt").write_text("LEAKED\n", encoding="utf-8")
        orig_check = dp._is_link_or_junction
        monkeypatch.setattr(
            dp,
            "_is_link_or_junction",
            lambda p: True if p.name == "evil.txt" else orig_check(p),
        )

    store = WildcardStore(wc_root)
    assert sorted(store.collections.keys()) == ["safe"]
    assert store.resolve("evil") == []
    assert store.resolve(".secret") == []
    assert store.resolve(".hidden/inside") == []

    # Also verify the resolve().is_relative_to(root_resolved) escape guard directly
    escape_file = wc_root / "escaped.txt"
    escape_file.write_text("ESCAPED\n", encoding="utf-8")
    orig_resolve = Path.resolve

    def fake_resolve(self, *args, **kwargs):
        if self.name == "escaped.txt":
            return outside.resolve()
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    store2 = WildcardStore(wc_root)
    assert sorted(store2.collections.keys()) == ["safe"]
    assert store2.resolve("escaped") == []


# --------------------------------------------------------------------------- #
# Cycle detection (ancestor stack only, including {N$$__a__}, no depth cap)
# --------------------------------------------------------------------------- #


def test_direct_and_indirect_wildcard_cycles_raise(tmp_path):
    (tmp_path / "self_loop.txt").write_text("__self_loop__\n", encoding="utf-8")
    with pytest.raises(WildcardCycleError) as exc_direct:
        expand_dynamic_prompt("__self_loop__", wildcards_dir=tmp_path)
    assert exc_direct.value.cycle == ("self_loop", "self_loop")

    (tmp_path / "a.txt").write_text("__b__\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("__c__\n", encoding="utf-8")
    (tmp_path / "c.txt").write_text("__a__\n", encoding="utf-8")
    with pytest.raises(WildcardCycleError) as exc_indirect:
        expand_dynamic_prompt("__a__", wildcards_dir=tmp_path)
    assert exc_indirect.value.cycle == ("a", "b", "c", "a")


def test_single_wildcard_multiselect_cycle_and_parallel_ok(tmp_path):
    # {2$$__loop__} where loop.txt references __loop__
    (tmp_path / "loop.txt").write_text("__loop__\nok\n", encoding="utf-8")
    with pytest.raises(WildcardCycleError) as exc_ms:
        expand_dynamic_prompt("{2$$__loop__}", wildcards_dir=tmp_path, rng=random.Random(1))
    assert exc_ms.value.cycle == ("loop", "loop")

    # Indirect via {2$$__x__}
    (tmp_path / "x.txt").write_text("{2$$__y__}\n", encoding="utf-8")
    (tmp_path / "y.txt").write_text("__x__\nblue\n", encoding="utf-8")
    with pytest.raises(WildcardCycleError) as exc_ind:
        expand_dynamic_prompt("__x__", wildcards_dir=tmp_path, rng=random.Random(1))
    assert exc_ind.value.cycle == ("x", "y", "x")

    # Non-cyclic {2$$__colors__} and parallel __colors__ __colors__ must succeed
    (tmp_path / "colors.txt").write_text("red\nblue\ngreen\n", encoding="utf-8")
    pair = expand_dynamic_prompt("{2$$ and $$__colors__}", wildcards_dir=tmp_path, rng=random.Random(3))
    parts = pair.split(" and ")
    assert len(parts) == 2 and len(set(parts)) == 2 and set(parts) <= {"red", "blue", "green"}

    parallel = expand_dynamic_prompt("__colors__ and __colors__", wildcards_dir=tmp_path, rng=random.Random(4))
    p1, p2 = parallel.split(" and ")
    assert p1 in {"red", "blue", "green"} and p2 in {"red", "blue", "green"}


def test_deep_legitimate_nesting_has_no_depth_cap(tmp_path):
    depth = 25
    for i in range(depth - 1):
        (tmp_path / f"w{i}.txt").write_text(f"__w{i + 1}__\n", encoding="utf-8")
    (tmp_path / f"w{depth - 1}.txt").write_text("leaf_reached\n", encoding="utf-8")
    assert expand_dynamic_prompt("__w0__", wildcards_dir=tmp_path) == "leaf_reached"
