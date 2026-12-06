import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  DYNAMIC_PROMPTS_DEFAULTS,
  DYNAMIC_PROMPTS_ENABLED_DEFAULT,
  DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
  DYNAMIC_PROMPTS_STORAGE_KEY,
  DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
  dynamicPromptsRequestFields,
  readStoredDynamicPrompts,
  writeStoredDynamicPrompts,
} from "./dynamicPromptsSettings";
import type { DynamicPromptsSettings } from "./dynamicPromptsSettings";
import { useDynamicPromptsSettings } from "./useDynamicPromptsSettings";

describe("dynamicPromptsSettings", () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
  });

  it("exposes the expected defaults", () => {
    expect(DYNAMIC_PROMPTS_ENABLED_DEFAULT).toBe(false);
    expect(DYNAMIC_PROMPTS_LINK_SEED_DEFAULT).toBe(false);
    expect(DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT).toBe(true);
    expect(DYNAMIC_PROMPTS_DEFAULTS).toEqual({
      enabled: false,
      linkSeed: false,
      writeTemplateToMetadata: true,
    });
  });

  describe("readStoredDynamicPrompts / writeStoredDynamicPrompts", () => {
    it("returns defaults when localStorage is empty", () => {
      expect(readStoredDynamicPrompts()).toEqual(DYNAMIC_PROMPTS_DEFAULTS);
    });

    it("round-trips a full settings object through localStorage", () => {
      const value: DynamicPromptsSettings = {
        enabled: true,
        linkSeed: true,
        writeTemplateToMetadata: false,
      };
      writeStoredDynamicPrompts(value);
      expect(window.localStorage.getItem(DYNAMIC_PROMPTS_STORAGE_KEY)).toBe(JSON.stringify(value));
      expect(readStoredDynamicPrompts()).toEqual(value);
    });

    it("falls back per field when keys are missing or have non-boolean types", () => {
      window.localStorage.setItem(
        DYNAMIC_PROMPTS_STORAGE_KEY,
        JSON.stringify({ enabled: true, linkSeed: "yes", extra: 123 }),
      );
      expect(readStoredDynamicPrompts()).toEqual({
        enabled: true,
        linkSeed: false,
        writeTemplateToMetadata: true,
      });

      window.localStorage.setItem(
        DYNAMIC_PROMPTS_STORAGE_KEY,
        JSON.stringify({ enabled: 1, linkSeed: true, writeTemplateToMetadata: false }),
      );
      expect(readStoredDynamicPrompts()).toEqual({
        enabled: false,
        linkSeed: true,
        writeTemplateToMetadata: false,
      });
    });

    it.each(["not json{", "null", "true", "42", '["a","b"]', '"str"'])(
      "falls back to defaults on malformed/non-object stored value (%s)",
      (raw) => {
        window.localStorage.setItem(DYNAMIC_PROMPTS_STORAGE_KEY, raw);
        expect(readStoredDynamicPrompts()).toEqual(DYNAMIC_PROMPTS_DEFAULTS);
      },
    );

    it("swallows localStorage exceptions on both read and write", () => {
      vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
        throw new Error("storage disabled");
      });
      vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
        throw new Error("storage disabled");
      });

      expect(readStoredDynamicPrompts()).toEqual(DYNAMIC_PROMPTS_DEFAULTS);
      expect(() =>
        writeStoredDynamicPrompts({ enabled: true, linkSeed: true, writeTemplateToMetadata: false }),
      ).not.toThrow();
    });
  });

  describe("dynamicPromptsRequestFields", () => {
    it("returns {} when settings is undefined or disabled (even with non-default sub-options)", () => {
      expect(dynamicPromptsRequestFields(undefined)).toEqual({});
      expect(dynamicPromptsRequestFields(DYNAMIC_PROMPTS_DEFAULTS)).toEqual({});
      expect(
        dynamicPromptsRequestFields({
          enabled: false,
          linkSeed: true,
          writeTemplateToMetadata: false,
        }),
      ).toEqual({});
    });

    it("sends only dynamic_prompts_enabled: true when sub-options are at server defaults", () => {
      const fields = dynamicPromptsRequestFields({
        enabled: true,
        linkSeed: false,
        writeTemplateToMetadata: true,
      });
      expect(fields).toEqual({ dynamic_prompts_enabled: true });
      expect(Object.keys(fields)).toEqual(["dynamic_prompts_enabled"]);
    });

    it("adds dynamic_prompts_link_seed: true only when linkSeed is true", () => {
      expect(
        dynamicPromptsRequestFields({
          enabled: true,
          linkSeed: true,
          writeTemplateToMetadata: true,
        }),
      ).toEqual({
        dynamic_prompts_enabled: true,
        dynamic_prompts_link_seed: true,
      });
    });

    it("adds dynamic_prompts_write_template: false only when writeTemplateToMetadata is false", () => {
      expect(
        dynamicPromptsRequestFields({
          enabled: true,
          linkSeed: false,
          writeTemplateToMetadata: false,
        }),
      ).toEqual({
        dynamic_prompts_enabled: true,
        dynamic_prompts_write_template: false,
      });
    });

    it("sends all three fields when enabled with both non-default sub-options", () => {
      expect(
        dynamicPromptsRequestFields({
          enabled: true,
          linkSeed: true,
          writeTemplateToMetadata: false,
        }),
      ).toEqual({
        dynamic_prompts_enabled: true,
        dynamic_prompts_link_seed: true,
        dynamic_prompts_write_template: false,
      });
    });
  });

  describe("useDynamicPromptsSettings", () => {
    it("restores stored values on mount and persists updates to localStorage", () => {
      writeStoredDynamicPrompts({
        enabled: true,
        linkSeed: false,
        writeTemplateToMetadata: false,
      });

      const { result } = renderHook(() => useDynamicPromptsSettings());
      expect(result.current.dynamicPrompts).toEqual({
        enabled: true,
        linkSeed: false,
        writeTemplateToMetadata: false,
      });

      act(() => result.current.setLinkSeed(true));
      act(() => result.current.setWriteTemplateToMetadata(true));
      act(() => result.current.setEnabled(false));

      expect(result.current.dynamicPrompts).toEqual({
        enabled: false,
        linkSeed: true,
        writeTemplateToMetadata: true,
      });
      expect(readStoredDynamicPrompts()).toEqual({
        enabled: false,
        linkSeed: true,
        writeTemplateToMetadata: true,
      });
    });
  });
});
