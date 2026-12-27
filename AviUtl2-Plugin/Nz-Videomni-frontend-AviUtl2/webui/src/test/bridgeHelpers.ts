import { vi } from "vitest";
import { bridge as defaultBridge } from "../bridge";
import type { NativeBridge } from "../bridge";
import type { AppConfig } from "../api/types";

/** Makes `bridge` hold back its answers to `methods` until `release(method)`,
 * so a test decides which of two answers comes first. */
export function holdAnswers(bridge: NativeBridge, methods: readonly string[]) {
  const original = bridge.request.bind(bridge) as (method: string, params: unknown) => Promise<unknown>;
  const held = new Map<string, () => void>();
  const gates = new Map(methods.map((method) => [method, new Promise<void>((open) => held.set(method, open))]));
  vi.spyOn(bridge, "request").mockImplementation((async (method: string, params: unknown) => {
    await gates.get(method);
    return original(method, params);
  }) as typeof bridge.request);
  return { release: (method: string) => held.get(method)!() };
}

/** Serves `GET /config` with a size limit of 4096 instead of the mock's
 * 1920x1088, so 1080 has room to be rounded up to 1152. `/config` is read
 * through the app-wide bridge. Undo with `vi.restoreAllMocks()`. */
export function serveLargeSizeLimits(): void {
  const original = defaultBridge.request.bind(defaultBridge) as (method: string, params: unknown) => Promise<unknown>;
  vi.spyOn(defaultBridge, "request").mockImplementation((async (method: string, params: unknown) => {
    const answer = await original(method, params);
    if (method !== "backend.request" || (params as { path: string }).path !== "/api/v1/config") return answer;
    const { body, ...rest } = answer as { body: AppConfig };
    return { ...rest, body: { ...body, limits: { ...body.limits, max_width: 4096, max_height: 4096 } } };
  }) as typeof defaultBridge.request);
}
