"""Unit tests for ``services/lora_tags.py`` (Algorithm β local-minimal stripping
and ``<lora:name[:strength[:audio_strength]]>`` parsing)."""

from __future__ import annotations

import pytest

from api.models import LoraSpec
from services.lora_tags import (
    merge_and_dedupe_loras,
    parse_lora_prompt,
    strip_lora_tags_only,
)


# --------------------------------------------------------------------------- #
# Tag syntax, bounds clamping & invalid names
# --------------------------------------------------------------------------- #


def test_parse_basic_video_and_audio_strengths():
    res = parse_lora_prompt(
        "cat <lora:styleA> <LORA:StyleB:0.75> <lora:styleC:1.2:0> <lora:styleD::0.4>"
    )
    assert res.stripped_prompt == "cat"
    assert res.loras == [
        LoraSpec(name="styleA", strength=1.0, audio_strength=None),
        LoraSpec(name="StyleB", strength=0.75, audio_strength=None),
        LoraSpec(name="styleC", strength=1.2, audio_strength=0.0),
        LoraSpec(name="styleD", strength=1.0, audio_strength=0.4),
    ]


@pytest.mark.parametrize(
    "tag, expected_strength, expected_audio",
    [
        ("<lora:a:0>", 0.05, None),
        ("<lora:a:-2.5>", 0.05, None),
        ("<lora:a:5.0>", 2.0, None),
        ("<lora:a:>", 1.0, None),
        ("<lora:a:abc>", 1.0, None),
        ("<lora:a:nan>", 1.0, None),
        ("<lora:a:inf>", 1.0, None),
        ("<lora:a:1_0>", 1.0, None),
        ("<lora:a:0.8:>", 0.8, None),
        ("<lora:a:0.8:abc>", 0.8, None),
        ("<lora:a:0.8:nan>", 0.8, None),
        ("<lora:a:0.8:inf>", 0.8, None),
        ("<lora:a:0.8:1_0>", 0.8, None),
        ("<lora:a:0.8:-0.5>", 0.8, 0.0),
        ("<lora:a:0.8:3.5>", 0.8, 2.0),
    ],
)
def test_strength_clamping_and_invalid_number_fallbacks(tag, expected_strength, expected_audio):
    res = parse_lora_prompt(f"hello {tag}")
    assert res.stripped_prompt == "hello"
    assert res.loras == [
        LoraSpec(name="a", strength=expected_strength, audio_strength=expected_audio)
    ]


@pytest.mark.parametrize(
    "bad_tag",
    [
        "<lora:   >",
        "<lora:../evil:1.0>",
        "<lora:a/b:1.0>",
        r"<lora:a\b:1.0>",
        "<lora:foo..bar:1.0>",
        f"<lora:{'x' * 201}:1.0>",
    ],
)
def test_invalid_lora_names_are_ignored_and_left_in_prompt(bad_tag):
    prompt = f"keep {bad_tag} here"
    res = parse_lora_prompt(prompt)
    assert res.loras == []
    assert res.stripped_prompt == prompt
    assert strip_lora_tags_only(prompt) == prompt


# --------------------------------------------------------------------------- #
# Deduplication (first position kept, last occurrence wins, case-sensitive)
# --------------------------------------------------------------------------- #


def test_parse_dedupes_first_position_last_wins_case_sensitive():
    res = parse_lora_prompt(
        "<lora:Alpha:0.5:0.2> <lora:Beta:1.0> <lora:alpha:0.9> <lora:Alpha:1.4>"
    )
    assert res.stripped_prompt == ""
    assert res.loras == [
        LoraSpec(name="Alpha", strength=1.4, audio_strength=None),
        LoraSpec(name="Beta", strength=1.0, audio_strength=None),
        LoraSpec(name="alpha", strength=0.9, audio_strength=None),
    ]


def test_merge_and_dedupe_loras_preserves_existing_order_and_last_wins():
    existing = [
        LoraSpec(name="A", strength=0.5, audio_strength=0.3),
        LoraSpec(name="B", strength=0.8),
    ]
    extracted = [
        LoraSpec(name="a", strength=0.7),
        LoraSpec(name="A", strength=1.2, audio_strength=None),
        LoraSpec(name="C", strength=0.6),
    ]
    merged = merge_and_dedupe_loras(existing, extracted)
    assert merged == [
        LoraSpec(name="A", strength=1.2, audio_strength=None),
        LoraSpec(name="B", strength=0.8),
        LoraSpec(name="a", strength=0.7),
        LoraSpec(name="C", strength=0.6),
    ]


# --------------------------------------------------------------------------- #
# Algorithm β: local-minimal removal
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "prompt, expected",
    [
        # Inline boundary adjustments
        ("a <lora:A> b", "a b"),
        ("a  <lora:A>  b", "a   b"),
        ("<lora:A> text", "text"),
        ("  <lora:A> text", "  text"),
        ("\t<lora:A> text", "\ttext"),
        ("  \t<lora:A> text", "  \ttext"),
        ("a cat <lora:A>", "a cat"),
        ("a cat <lora:A>, smiling", "a cat, smiling"),
        ("a<lora:A>b", "ab"),
        ("  <lora:A>, text", "  , text"),
        ("a\t<lora:A>\tb", "a\t\tb"),
        # Standalone tag lines (LF)
        ("line1\n<lora:A>\nline2", "line1\nline2"),
        ("line1\n  \t<lora:A>  \nline2", "line1\nline2"),
        ("line1\n<lora:A>", "line1"),
        ("<lora:A>\nline2", "line2"),
        ("  <lora:A>  ", ""),
        # Standalone tag lines (CRLF - never leaves orphaned \r)
        ("line1\r\n<lora:A>\r\nline2", "line1\r\nline2"),
        ("line1\r\n  <lora:A>  \r\nline2", "line1\r\nline2"),
        ("line1\r\n<lora:A>", "line1"),
        ("<lora:A>\r\nline2", "line2"),
        # Dynamic recomputation across multiple tags
        ("a\n<lora:A>\n<lora:B>", "a"),
        ("a\r\n<lora:A>\r\n<lora:B>", "a"),
        ("a\n<lora:A> <lora:B>\nb", "a\nb"),
        ("a\n  <lora:A> <lora:B>  \nb", "a\nb"),
        # Surrounding blank lines preserved
        ("a\n\n<lora:A>\n\nb", "a\n\n\nb"),
    ],
)
def test_algorithm_beta_local_minimal_removal(prompt, expected):
    res = parse_lora_prompt(prompt)
    assert res.stripped_prompt == expected
    assert strip_lora_tags_only(prompt) == expected
    if "\r\n" in prompt and expected == "line1":
        assert "\r" not in res.stripped_prompt


def test_structured_multiline_and_json_prompt_preserved_verbatim():
    prompt = (
        '{\n'
        '  "scene": "harbour at dawn",\n'
        '  <lora:cinematic:0.8>\n'
        '  "camera": "slow push-in   with   extra spaces"\n'
        '}\n'
        '\n'
        '\tAudio: gentle waves <lora:ambient:0.6:0.0>'
    )
    expected = (
        '{\n'
        '  "scene": "harbour at dawn",\n'
        '  "camera": "slow push-in   with   extra spaces"\n'
        '}\n'
        '\n'
        '\tAudio: gentle waves'
    )
    res = parse_lora_prompt(prompt)
    assert res.stripped_prompt == expected
    assert res.loras == [
        LoraSpec(name="cinematic", strength=0.8),
        LoraSpec(name="ambient", strength=0.6, audio_strength=0.0),
    ]
