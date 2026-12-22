import { afterEach, describe, expect, it, vi } from "vitest";
import { createMockBridge } from "./mockBridge";

describe("createMockBridge", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  // --- contract v3 (M4 I2V keyframes) ---------------------------------------

  // I4: the echoed JobResponse.request is the whitelisted per-clip
  // GenerateRequest — never the raw chain body (the "test-green / device-
  // invisible" Join bug's structural fix).
  describe("JobResponse.request whitelist (I4)", () => {
    it("a V2V chain job's echoed request drops source_video and the chain-only fields", async () => {
      const bridge = createMockBridge({ delayMs: 0 });
      const generated = await bridge.request("backend.request", {
        method: "POST",
        path: "/api/v1/generate/chain",
        body: {
          prompt: "continue this video",
          width: 512,
          height: 320,
          frame_rate: 24,
          seed: 7,
          overlap_frames: 3,
          overlap_strength: 0.5,
          clips: [{ num_frames: 49 }],
          source_video: { video_id: "mock-video-1", context_frames: 25 },
        },
      });
      const jobId = (generated.body as { job_id: string }).job_id;
      const got = await bridge.request("backend.request", { method: "GET", path: `/api/v1/jobs/${jobId}` });
      const req = (got.body as { request: Record<string, unknown> }).request;

      // Chain-only fields are absent; is_v2v is the only V2V signal.
      expect(req.source_video).toBeUndefined();
      expect(req.clips).toBeUndefined();
      expect(req.overlap_frames).toBeUndefined();
      expect(req.overlap_strength).toBeUndefined();
      // Per-clip GenerateRequest shape (num_frames from clip 0, crop deferred).
      expect(req.num_frames).toBe(49);
      expect(req.crop_output).toBeNull();
      expect(req.loras).toEqual([]);
      expect(req.reference_video_id).toBeNull();
      expect(req.pipeline).toBe("distilled");
      expect(req.negative_prompt).toBe("");
      expect((got.body as { is_v2v: boolean }).is_v2v).toBe(true);
    });
  });
});
