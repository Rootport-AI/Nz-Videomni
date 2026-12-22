import { describe, expect, it } from "vitest";
import {
  formatLoraStrength,
  hasDynamicPromptSyntax,
  omitLoraAudioStrength,
  parseLoraPrompt,
  removeLoraTag,
  setLoraTagAudioStrength,
  setLoraTagStrength,
  stripLoraTagsByName,
} from "./loraTags";
import type { ParsedLoraTag } from "./loraTags";

/** `tags` is a plain array, so TS sees `tags[0]` as possibly-undefined
 * (`noUncheckedIndexedAccess`) even though every call site here parses a
 * prompt it just wrote and knows has exactly the tag(s) it's asking for. */
function firstTag(prompt: string): ParsedLoraTag {
  const tag = parseLoraPrompt(prompt).tags[0];
  if (!tag) throw new Error(`expected at least one tag in "${prompt}"`);
  return tag;
}

describe("parseLoraPrompt", () => {
  it("defaults strength to 1.0 when omitted", () => {
    const parsed = parseLoraPrompt("<lora:Pixar_Toon> a cat");
    expect(parsed.loras).toEqual([{ name: "Pixar_Toon", strength: 1.0 }]);
    expect(parsed.strippedPrompt).toBe("a cat");
  });

  it("clamps strength below 0.05 up to 0.05", () => {
    const parsed = parseLoraPrompt("<lora:Foo:0.0> x");
    expect(parsed.loras).toEqual([{ name: "Foo", strength: 0.05 }]);
  });

  it("parses multiple tags and strips all valid ones, keeping plain text intact", () => {
    const parsed = parseLoraPrompt("<lora:A:1.0> a cat <lora:B:0.5> riding a skateboard");
    expect(parsed.loras).toEqual([
      { name: "A", strength: 1.0 },
      { name: "B", strength: 0.5 },
    ]);
    expect(parsed.strippedPrompt).toBe("a cat riding a skateboard");
  });

  it("mixes a valid and an invalid tag: only the valid one is stripped/collected", () => {
    const parsed = parseLoraPrompt("<lora:Good:1.0> text <lora:../bad:1.0> more text");
    expect(parsed.loras).toEqual([{ name: "Good", strength: 1.0 }]);
    expect(parsed.strippedPrompt).toBe("text <lora:../bad:1.0> more text");
  });
});

describe("parseLoraPrompt — audio_strength (3rd tag argument)", () => {
  it("parses a 3-argument tag's audio_strength alongside the video-side strength", () => {
    const parsed = parseLoraPrompt("<lora:X:0.8:0.3> a cat");
    expect(parsed.loras).toEqual([{ name: "X", strength: 0.8, audio_strength: 0.3 }]);
    expect(parsed.tags[0]).toMatchObject({ name: "X", strength: 0.8, audio_strength: 0.3, valid: true });
  });

  it("a 2-argument tag has no audio_strength key at all (not undefined-valued, absent)", () => {
    const parsed = parseLoraPrompt("<lora:Pixar_Toon:1.0> a cat");
    expect(parsed.loras).toEqual([{ name: "Pixar_Toon", strength: 1.0 }]);
    expect(parsed.loras[0]).not.toHaveProperty("audio_strength");
  });

  it("accepts audio_strength=0 (mute) as a valid, distinct value — not clamped away", () => {
    const parsed = parseLoraPrompt("<lora:X:0.8:0> a cat");
    expect(parsed.loras).toEqual([{ name: "X", strength: 0.8, audio_strength: 0.0 }]);
  });

  it("BLOCKER regression: tag.index stays correct across multiple 3-argument tags (offset shifted by the new capture group)", () => {
    const prompt = "<lora:A:1.0:0.5> mid <lora:B:0.8:0.2> end";
    const parsed = parseLoraPrompt(prompt);
    expect(parsed.tags).toHaveLength(2);
    const [first, second] = parsed.tags;
    expect(first!.index).toBe(prompt.indexOf("<lora:A:1.0:0.5>"));
    expect(second!.index).toBe(prompt.indexOf("<lora:B:0.8:0.2>"));
    // Prove the indices are actionable, not just numerically plausible: editing
    // the SECOND tag via its reported index/raw must touch only that tag.
    const updated = setLoraTagStrength(prompt, second!, 0.5);
    expect(updated).toBe("<lora:A:1.0:0.5> mid <lora:B:0.5:0.2> end");
  });
});

describe("isValidLoraName / clampLoraStrength / formatLoraStrength", () => {
  it("formats the 0.05 clamp floor with two decimal places", () => {
    expect(formatLoraStrength(0.05)).toBe("0.05");
  });
});

describe("chip <-> prompt sync (setLoraTagStrength / removeLoraTag)", () => {
  it("BLOCKER fix: setLoraTagStrength PRESERVES an existing 3rd (audio) argument instead of dropping it", () => {
    const prompt = "<lora:X:0.8:0.3> a cat";
    const tag = firstTag(prompt);
    const updated = setLoraTagStrength(prompt, tag, 1.2);
    expect(updated).toBe("<lora:X:1.2:0.3> a cat");
    expect(parseLoraPrompt(updated).loras).toEqual([{ name: "X", strength: 1.2, audio_strength: 0.3 }]);
  });
});

describe("setLoraTagAudioStrength (mute toggle primitive)", () => {
  it("roundtrips: mute (0) then unmute (1.0) then remove (undefined) returns to the plain 2-argument tag", () => {
    const original = "<lora:X:0.8> a cat";
    const muted = setLoraTagAudioStrength(original, firstTag(original), 0);
    expect(muted).toBe("<lora:X:0.8:0.0> a cat");

    const unmuted = setLoraTagAudioStrength(muted, firstTag(muted), 1.0);
    expect(unmuted).toBe("<lora:X:0.8:1.0> a cat");

    const cleared = setLoraTagAudioStrength(unmuted, firstTag(unmuted), undefined);
    expect(cleared).toBe(original);
  });
});

describe("stripLoraTagsByName (IC-LoRA UI redesign, 第5波)", () => {
  it("removes multiple occurrences of names in the set, leaving others untouched", () => {
    const prompt = "<lora:canny-control:1.0> a cat <lora:Pixar_Toon:1.0> riding <lora:pose-control:0.8> a skateboard";
    const result = stripLoraTagsByName(prompt, new Set(["canny-control", "pose-control"]));
    expect(result).toBe("a cat <lora:Pixar_Toon:1.0> riding a skateboard");
  });
});

describe("omitLoraAudioStrength (台帳 §1-104)", () => {
  it("drops only `audio_strength`, key and all, leaving name and strength", () => {
    const specs = [
      { name: "A", strength: 0.8, audio_strength: 0.3 },
      { name: "B", strength: 1.0 },
    ];
    const omitted = omitLoraAudioStrength(specs);
    expect(omitted).toEqual([
      { name: "A", strength: 0.8 },
      { name: "B", strength: 1.0 },
    ]);
    for (const spec of omitted) expect(spec).not.toHaveProperty("audio_strength");
  });
});

describe("Policy β local minimal whitespace removal", () => {
  it("preserves newlines, blank lines, and unrelated multi-spaces elsewhere in the prompt", () => {
    const prompt = "Shot 1:   a cat\n\n  detail   line\n<lora:StyleA:1.0>\nShot 2:  dogs";
    const parsed = parseLoraPrompt(prompt);
    expect(parsed.loras).toEqual([{ name: "StyleA", strength: 1.0 }]);
    expect(parsed.strippedPrompt).toBe("Shot 1:   a cat\n\n  detail   line\nShot 2:  dogs");
  });

  it("handles standalone tag lines at start, middle, end, only-line, and with multiple tags on one line", () => {
    expect(parseLoraPrompt("<lora:A:1.0>\nline 1").strippedPrompt).toBe("line 1");
    expect(parseLoraPrompt("line 1\n  <lora:A:1.0>  \nline 2").strippedPrompt).toBe("line 1\nline 2");
    expect(parseLoraPrompt("line 1\n<lora:A:1.0>").strippedPrompt).toBe("line 1");
    expect(parseLoraPrompt("  <lora:A:1.0>  ").strippedPrompt).toBe("");
    expect(parseLoraPrompt("line 1\n<lora:A:1.0> <lora:B:0.5>\nline 2").strippedPrompt).toBe("line 1\nline 2");
    expect(parseLoraPrompt("<lora:A:1.0> <lora:B:0.5>").strippedPrompt).toBe("");
  });

  it("handles CRLF line endings cleanly without leaving orphan \\r characters", () => {
    expect(parseLoraPrompt("line 1\r\n<lora:A:1.0>\r\nline 2").strippedPrompt).toBe("line 1\r\nline 2");
    expect(parseLoraPrompt("line 1\r\n<lora:A:1.0>").strippedPrompt).toBe("line 1");
    expect(parseLoraPrompt("<lora:A:1.0>\r\nline 1").strippedPrompt).toBe("line 1");
  });

  it("removeLoraTag and stripLoraTagsByName apply the same Policy β local removal", () => {
    const prompt = "line 1\n  <lora:A:1.0> text\n\n  keep  spaces";
    const tag = firstTag(prompt);
    expect(removeLoraTag(prompt, tag)).toBe("line 1\n  text\n\n  keep  spaces");
    expect(stripLoraTagsByName(prompt, new Set(["A"]))).toBe("line 1\n  text\n\n  keep  spaces");
  });
});

describe("skipDynamicVariants and hasDynamicPromptSyntax", () => {
  it("skips <lora:...> tags inside {a|b} or {2$$...} variant blocks only when skipDynamicVariants is true", () => {
    const prompt = "a cat {<lora:A:0.8>|<lora:B:0.6>} <lora:Static:1.0>";

    const off = parseLoraPrompt(prompt);
    expect(off.loras).toEqual([
      { name: "A", strength: 0.8 },
      { name: "B", strength: 0.6 },
      { name: "Static", strength: 1.0 },
    ]);

    const on = parseLoraPrompt(prompt, { skipDynamicVariants: true });
    expect(on.loras).toEqual([{ name: "Static", strength: 1.0 }]);
    expect(on.tags.map((t) => t.name)).toEqual(["Static"]);
    expect(on.strippedPrompt).toBe("a cat {<lora:A:0.8>|<lora:B:0.6>}");

    const multi = parseLoraPrompt("{2$$<lora:A:0.8>|<lora:B:0.6>}", { skipDynamicVariants: true });
    expect(multi.loras).toEqual([]);
    expect(multi.strippedPrompt).toBe("{2$$<lora:A:0.8>|<lora:B:0.6>}");
  });

  it("skips <lora:__my_lora__:0.8> and <lora:A:{0.5|0.8}> while keeping <lora:foo__bar:1> as a normal tag", () => {
    const prompt = "<lora:__my_lora__:0.8> <lora:A:{0.5|0.8}> <lora:foo__bar:1> a cat";
    const parsed = parseLoraPrompt(prompt, { skipDynamicVariants: true });
    expect(parsed.loras).toEqual([{ name: "foo__bar", strength: 1.0 }]);
    expect(parsed.tags.map((t) => t.name)).toEqual(["foo__bar"]);
    expect(parsed.strippedPrompt).toBe("<lora:__my_lora__:0.8> <lora:A:{0.5|0.8}> a cat");
  });

  it("protects JSON outer braces so static tags inside JSON still extract while inner variants are skipped", () => {
    const prompt = '{"caption": "a|b", "style": "<lora:Static:1.0> {<lora:DynA:0.5>|<lora:DynB:0.8>}"}';
    const parsed = parseLoraPrompt(prompt, { skipDynamicVariants: true });
    expect(parsed.loras).toEqual([{ name: "Static", strength: 1.0 }]);
    // Policy β: when preceded by non-whitespace (`"`) and followed by `" "`,
    // only the tag itself is removed (the trailing space stays so patterns like
    // `foo<lora:A:1.0> bar` never glue words into `foobar`).
    expect(parsed.strippedPrompt).toBe('{"caption": "a|b", "style": " {<lora:DynA:0.5>|<lora:DynB:0.8>}"}');
  });

  it("stripLoraTagsByName respects skipDynamicVariants", () => {
    const prompt = "{<lora:canny-control:1.0>|<lora:depth-control:1.0>} <lora:canny-control:0.8> a cat";
    const names = new Set(["canny-control", "depth-control"]);
    expect(stripLoraTagsByName(prompt, names, { skipDynamicVariants: true })).toBe(
      "{<lora:canny-control:1.0>|<lora:depth-control:1.0>} a cat",
    );
  });

  it("hasDynamicPromptSyntax distinguishes real variants/wildcards from JSON and double-underscore names", () => {
    expect(hasDynamicPromptSyntax("{red|blue} sky")).toBe(true);
    expect(hasDynamicPromptSyntax("{2$$__colors__}")).toBe(true);
    expect(hasDynamicPromptSyntax("__sky__")).toBe(true);
    expect(hasDynamicPromptSyntax("(__foo__)")).toBe(true);
    expect(hasDynamicPromptSyntax("青い__sky__")).toBe(true);
    expect(hasDynamicPromptSyntax("<lora:__my_lora__:0.8>")).toBe(true);
    expect(hasDynamicPromptSyntax("<lora:A:{0.5|0.8}>")).toBe(true);
    expect(hasDynamicPromptSyntax('{"scene": "{rain|snow}"}')).toBe(true);
    expect(hasDynamicPromptSyntax("__a __b__")).toBe(true);

    expect(hasDynamicPromptSyntax("plain prompt text")).toBe(false);
    expect(hasDynamicPromptSyntax('{"scene": "rain", "caption": "a|b"}')).toBe(false);
    expect(hasDynamicPromptSyntax("<lora:foo__bar:1>")).toBe(false);
    expect(hasDynamicPromptSyntax("___bar___")).toBe(false);
    expect(hasDynamicPromptSyntax("foo___bar__")).toBe(false);
    expect(hasDynamicPromptSyntax("____")).toBe(false);
    expect(hasDynamicPromptSyntax("\\{red|blue\\}")).toBe(false);
    expect(hasDynamicPromptSyntax("{red\\|blue}")).toBe(false);
    expect(hasDynamicPromptSyntax("{unclosed|blue")).toBe(false);
    expect(hasDynamicPromptSyntax("\\__not_a_wildcard__")).toBe(false);
  });
});
