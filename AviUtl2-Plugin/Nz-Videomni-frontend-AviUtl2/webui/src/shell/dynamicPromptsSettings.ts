/**
 * Dynamic Prompts settings — owned once by `AppShell` and shared with
 * `Toolbox > Prompts`, `PromptBar`, and every generation submission path
 * (mirrors `shell/accelerationSettings.ts`).
 *
 * Pure UI-free module: types, defaults, `localStorage` persistence, and the
 * additive request-field contract.
 */

export const DYNAMIC_PROMPTS_STORAGE_KEY = "nzvideomni.dynamicPrompts";

export const DYNAMIC_PROMPTS_ENABLED_DEFAULT = false;
export const DYNAMIC_PROMPTS_LINK_SEED_DEFAULT = false;
export const DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT = true;

export interface DynamicPromptsSettings {
  enabled: boolean;
  linkSeed: boolean;
  writeTemplateToMetadata: boolean;
}

export const DYNAMIC_PROMPTS_DEFAULTS: Readonly<DynamicPromptsSettings> = Object.freeze({
  enabled: DYNAMIC_PROMPTS_ENABLED_DEFAULT,
  linkSeed: DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
  writeTemplateToMetadata: DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
});

/** Reads persisted Dynamic Prompts choices from `localStorage`. Any missing
 * key, malformed JSON, wrong field type, or storage exception falls back
 * per-field to {@link DYNAMIC_PROMPTS_DEFAULTS}. */
export function readStoredDynamicPrompts(): DynamicPromptsSettings {
  try {
    const raw = window.localStorage.getItem(DYNAMIC_PROMPTS_STORAGE_KEY);
    if (!raw) return { ...DYNAMIC_PROMPTS_DEFAULTS };
    const parsed: unknown = JSON.parse(raw);
    if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
      return { ...DYNAMIC_PROMPTS_DEFAULTS };
    }
    const record = parsed as Record<string, unknown>;
    return {
      enabled: typeof record["enabled"] === "boolean" ? record["enabled"] : DYNAMIC_PROMPTS_ENABLED_DEFAULT,
      linkSeed: typeof record["linkSeed"] === "boolean" ? record["linkSeed"] : DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
      writeTemplateToMetadata:
        typeof record["writeTemplateToMetadata"] === "boolean"
          ? record["writeTemplateToMetadata"]
          : DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
    };
  } catch {
    return { ...DYNAMIC_PROMPTS_DEFAULTS };
  }
}

/** Persists Dynamic Prompts choices to `localStorage`. Silently ignores storage
 * failures in restricted WebView embeddings. */
export function writeStoredDynamicPrompts(settings: DynamicPromptsSettings): void {
  try {
    window.localStorage.setItem(
      DYNAMIC_PROMPTS_STORAGE_KEY,
      JSON.stringify({
        enabled: settings.enabled,
        linkSeed: settings.linkSeed,
        writeTemplateToMetadata: settings.writeTemplateToMetadata,
      }),
    );
  } catch {
    // Restricted storage environment — keep in-memory state working.
  }
}

/** Additive request fields sent on `/generate` and `/generate/chain` requests
 * when Dynamic Prompts is enabled. */
export interface DynamicPromptsRequestFields {
  dynamic_prompts_enabled?: boolean;
  dynamic_prompts_link_seed?: boolean;
  dynamic_prompts_write_template?: boolean;
}

/** Builds the additive Dynamic Prompts fields for a generate/chain request:
 * - When disabled (`!settings || !settings.enabled`): returns `{}` so existing
 *   request payloads stay byte-identical.
 * - When enabled: always includes `dynamic_prompts_enabled: true`, and only
 *   adds `dynamic_prompts_link_seed: true` / `dynamic_prompts_write_template: false`
 *   when differing from the server defaults (`false` / `true`). */
export function dynamicPromptsRequestFields(
  settings: DynamicPromptsSettings | undefined,
): DynamicPromptsRequestFields {
  if (!settings || !settings.enabled) return {};
  return {
    dynamic_prompts_enabled: true,
    ...(settings.linkSeed ? { dynamic_prompts_link_seed: true } : {}),
    ...(!settings.writeTemplateToMetadata ? { dynamic_prompts_write_template: false } : {}),
  };
}
