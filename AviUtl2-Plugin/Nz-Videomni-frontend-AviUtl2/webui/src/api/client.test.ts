import { describe, expect, it, vi } from "vitest";
import { createMockBridge } from "../bridge/mockBridge";
import type { NativeBridge } from "../bridge";
import { BackendApiError, createApiClient } from "./client";
import type { GenerateChainRequest, GenerateRequest } from "./types";

const BASE_REQUEST: GenerateRequest = {
  prompt: "a cat riding a skateboard",
  width: 384,
  height: 256,
  num_frames: 17,
  frame_rate: 24,
  seed: 42,
};

describe("api/client", () => {
  it("generate() normalizes a validation error (empty prompt) into BackendApiError", async () => {
    const client = createApiClient(createMockBridge({ delayMs: 0 }));

    await expect(client.generate({ ...BASE_REQUEST, prompt: "" })).rejects.toBeInstanceOf(BackendApiError);
    await expect(client.generate({ ...BASE_REQUEST, prompt: "" })).rejects.toMatchObject({
      code: "VALIDATION_ERROR",
      httpStatus: 422,
    });
  });

  it("normalizes a bridge transport failure (BACKEND_UNREACHABLE) to BackendApiError with httpStatus 0", async () => {
    const client = createApiClient(createMockBridge({ delayMs: 0, backendUnreachable: true }));

    await expect(client.getStatus()).rejects.toBeInstanceOf(BackendApiError);
    await expect(client.getStatus()).rejects.toMatchObject({
      code: "BACKEND_UNREACHABLE",
      httpStatus: 0,
    });
  });

  it("joinJob() forwards timeoutMs: 120_000 to backend.request (contract v4.1)", async () => {
    const requestSpy = vi.fn(() =>
      Promise.resolve({
        status: 200,
        body: { job_id: "job-1", joined_path: "outputs/job-1/joined.mp4", join_mode: "concat_crossfade", source_normalized: true },
      }),
    );
    const spyBridge = { request: requestSpy, on: () => () => {} } as unknown as NativeBridge;
    const client = createApiClient(spyBridge);

    await client.joinJob("job-1");

    expect(requestSpy).toHaveBeenCalledWith(
      "backend.request",
      expect.objectContaining({ method: "POST", path: "/api/v1/jobs/job-1/join", timeoutMs: 120_000 }),
    );
  });

  it("generateChain() forwards timeoutMs: 120_000 to backend.request", async () => {
    const requestSpy = vi.fn(() => Promise.resolve({ status: 202, body: { job_id: "job-1", status: "queued" } }));
    const spyBridge = { request: requestSpy, on: () => () => {} } as unknown as NativeBridge;
    const client = createApiClient(spyBridge);

    await client.generateChain({} as GenerateChainRequest);

    expect(requestSpy).toHaveBeenCalledWith(
      "backend.request",
      expect.objectContaining({ method: "POST", path: "/api/v1/generate/chain", timeoutMs: 120_000 }),
    );
  });
});
