import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  DYNAMIC_PROMPTS_DEFAULTS,
  dynamicPromptsRequestFields,
  readStoredDynamicPrompts,
  writeStoredDynamicPrompts,
} from "./dynamicPromptsSettings";
import { useDynamicPromptsSettings } from "./useDynamicPromptsSettings";

describe("dynamicPromptsSettings", () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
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
