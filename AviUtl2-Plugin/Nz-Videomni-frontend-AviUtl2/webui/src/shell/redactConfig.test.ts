import { describe, expect, it } from "vitest";
import type { AppConfig } from "../api/types";
import { FALLBACK_APP_CONFIG } from "../modes/single/defaultConfig";
import { redactConfigForDisplay } from "./redactConfig";

describe("redactConfigForDisplay", () => {
  it("replaces a present server.api_key with the fixed redaction token", () => {
    const config = {
      ...FALLBACK_APP_CONFIG,
      server: { api_key: "sk-super-secret-value" },
    } as unknown as AppConfig;

    const redacted = redactConfigForDisplay(config) as { server: { api_key: string } };

    expect(redacted.server.api_key).toBe("***");
    expect(JSON.stringify(redacted)).not.toContain("sk-super-secret-value");
  });
});
