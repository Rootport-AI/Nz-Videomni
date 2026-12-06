import { useCallback, useEffect, useState } from "react";
import { readStoredDynamicPrompts, writeStoredDynamicPrompts } from "./dynamicPromptsSettings";
import type { DynamicPromptsSettings } from "./dynamicPromptsSettings";

export interface UseDynamicPromptsSettingsResult {
  dynamicPrompts: DynamicPromptsSettings;
  setEnabled: (value: boolean) => void;
  setLinkSeed: (value: boolean) => void;
  setWriteTemplateToMetadata: (value: boolean) => void;
}

/** Single-owner hook for Dynamic Prompts settings, called once in `AppShell`
 * (mirrors `useAccelerationSettings`: lazy `localStorage` restore + write-through
 * `useEffect` + stable functional setters). */
export function useDynamicPromptsSettings(): UseDynamicPromptsSettingsResult {
  const [dynamicPrompts, setDynamicPrompts] = useState<DynamicPromptsSettings>(readStoredDynamicPrompts);

  useEffect(() => {
    writeStoredDynamicPrompts({
      enabled: dynamicPrompts.enabled,
      linkSeed: dynamicPrompts.linkSeed,
      writeTemplateToMetadata: dynamicPrompts.writeTemplateToMetadata,
    });
  }, [dynamicPrompts.enabled, dynamicPrompts.linkSeed, dynamicPrompts.writeTemplateToMetadata]);

  const setEnabled = useCallback((value: boolean) => {
    setDynamicPrompts((prev) => (prev.enabled === value ? prev : { ...prev, enabled: value }));
  }, []);

  const setLinkSeed = useCallback((value: boolean) => {
    setDynamicPrompts((prev) => (prev.linkSeed === value ? prev : { ...prev, linkSeed: value }));
  }, []);

  const setWriteTemplateToMetadata = useCallback((value: boolean) => {
    setDynamicPrompts((prev) =>
      prev.writeTemplateToMetadata === value ? prev : { ...prev, writeTemplateToMetadata: value },
    );
  }, []);

  return {
    dynamicPrompts,
    setEnabled,
    setLinkSeed,
    setWriteTemplateToMetadata,
  };
}
