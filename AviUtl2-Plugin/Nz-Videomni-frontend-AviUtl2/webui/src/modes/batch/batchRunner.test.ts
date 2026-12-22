import { describe, expect, it } from "vitest";
import { createMockBridge, createMockFs } from "../../bridge/mockBridge";
import type { BridgeMethod, NativeBridge, ParamsOf, ResultOf } from "../../bridge";
import type { ConditioningImage } from "../../api/types";
import { BatchRunner } from "./batchRunner";
import type { BatchRunnerSettings } from "./batchRunner";
import { IMAGE_SHARED } from "./manifestMerge";
import type { BatchMode, BatchRow, BatchStat } from "./manifestMerge";

// Real timers throughout, like `useGeneration.test.ts` — `pollIntervalMs`/
// `jobBusyBackoffMs` are overridden to a few ms per test so the whole suite
// stays fast; production call sites leave both at their real (1s/3s)
// defaults.
const POLL_MS = 4;
const BACKOFF_MS = 4;

const BASE_SETTINGS: BatchRunnerSettings = {
  promptCommon: "a cat",
  promptMode: "add",
  width: 512,
  height: 320,
  cropOutput: null,
  frameRate: 24,
  seed: -1,
  chunkedUpsample: true,
};

function makeRow(queue: number, wav: string, stat: BatchStat, overrides: Partial<BatchRow> = {}): BatchRow {
  return {
    queue,
    wav,
    duration: 3.0,
    image: IMAGE_SHARED,
    prompt: "",
    stat,
    output: "",
    frames: 49,
    skipReason: "",
    error: "",
    ...overrides,
  };
}

interface RecordedCall {
  method: string;
  params: unknown;
}

/** Wraps a `NativeBridge` to record every call, for assertions like "zero
 * calls ever referenced this row's wav file" without needing `vi.fn`
 * spies on the mock bridge's internals. */
function spyBridge(bridge: NativeBridge): { wrapped: NativeBridge; calls: RecordedCall[] } {
  const calls: RecordedCall[] = [];
  const wrapped: NativeBridge = {
    async request(method, params) {
      calls.push({ method, params });
      return bridge.request(method, params);
    },
    async requestWithFiles(method, params, files) {
      calls.push({ method, params });
      return bridge.requestWithFiles(method, params, files);
    },
    on(event, handler) {
      return bridge.on(event, handler);
    },
  };
  return { wrapped, calls };
}

/** Polls `predicate` until it returns true or `timeoutMs` elapses (pure
 * setTimeout polling — no `@testing-library/react` dependency, since
 * `batchRunner.ts` is deliberately React-agnostic and its tests should be
 * too). */
async function waitUntil(predicate: () => boolean, timeoutMs = 2_000, intervalMs = 2): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error("waitUntil: timed out");
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
}

describe("BatchRunner", () => {
  it("processes only Waiting/Failed/Generating rows; Done/Skip are left untouched with zero bridge calls", async () => {
    const fs = createMockFs();
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 1, fs });
    const { wrapped, calls } = spyBridge(bridge);
    const runner = new BatchRunner(wrapped);

    const rows: BatchRow[] = [
      makeRow(1, "a.wav", "Waiting"),
      makeRow(2, "b.wav", "Failed", { error: "old error" }),
      makeRow(3, "c.wav", "Generating"),
      makeRow(4, "d.wav", "Done", { output: "d.mp4" }),
      makeRow(5, "e.wav", "Skip", { skipReason: "over-cap" }),
    ];
    let latest: BatchRow[] = rows;

    const result = await runner.start({
      mode: "a2v",
      wavDir: "C:\\batch\\in",
      outDir: "C:\\batch\\out",
      settings: BASE_SETTINGS,
      rows,
      onRowsChanged: (r) => {
        latest = r;
      },
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    });

    expect(result.started).toBe(true);
    const byWav = new Map(latest.map((r) => [r.wav, r]));
    expect(byWav.get("a.wav")?.stat).toBe("Done");
    expect(byWav.get("b.wav")?.stat).toBe("Done");
    expect(byWav.get("c.wav")?.stat).toBe("Done");
    // Untouched: no processing, no row field changes.
    expect(byWav.get("d.wav")).toMatchObject({ stat: "Done", output: "d.mp4" });
    expect(byWav.get("e.wav")).toMatchObject({ stat: "Skip", skipReason: "over-cap" });

    // No bridge call (upload/submit/download) ever referenced the Done/Skip
    // rows' files — they are skipped entirely, never processed.
    const serialized = JSON.stringify(calls);
    expect(serialized).not.toContain("d.wav");
    expect(serialized).not.toContain("e.wav");
  });

  it("uploads a per-row image once per run, cached by path, across rows that share the same image file", async () => {
    const fs = createMockFs();
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 1, fs });
    const { wrapped, calls } = spyBridge(bridge);
    const runner = new BatchRunner(wrapped);
    const rows: BatchRow[] = [
      makeRow(1, "a.wav", "Waiting", { image: "face.png" }),
      makeRow(2, "b.wav", "Waiting", { image: "face.png" }),
    ];

    await runner.start({
      mode: "a2v",
      wavDir: "C:\\batch\\in",
      imgDir: "C:\\batch\\img",
      outDir: "C:\\batch\\out",
      settings: BASE_SETTINGS,
      rows,
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    });

    const imageUploads = calls.filter(
      (c) => c.method === "backend.uploadFile" && (c.params as { kind: string }).kind === "image",
    );
    expect(imageUploads).toHaveLength(1);
  });

  it("marks a row Failed with the server's error summary when the job fails", async () => {
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 1 });
    const runner = new BatchRunner(bridge);
    const rows: BatchRow[] = [makeRow(1, "a.wav", "Waiting", { prompt: "__MOCK_FAIL__" })];
    let latest: BatchRow[] = rows;

    await runner.start({
      mode: "a2v",
      wavDir: "C:\\batch\\in",
      outDir: "C:\\batch\\out",
      settings: { ...BASE_SETTINGS, promptCommon: "" },
      rows,
      onRowsChanged: (r) => {
        latest = r;
      },
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    });

    expect(latest[0]?.stat).toBe("Failed");
    expect(latest[0]?.error).toContain("GENERATION_FAILED");
  });

  it("stop() best-effort cancels the in-flight job and rewinds it to Waiting", async () => {
    // runningPollCount:0 makes the mock settle non-queued statuses almost
    // immediately once polled, so the cancel (forced via DELETE) surfaces on
    // the run's 2nd poll rather than requiring a long "running" phase.
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 0 });
    const { wrapped, calls } = spyBridge(bridge);
    const runner = new BatchRunner(wrapped);
    const rows: BatchRow[] = [makeRow(1, "a.wav", "Waiting")];
    let latest: BatchRow[] = rows;

    const startPromise = runner.start({
      mode: "a2v",
      wavDir: "C:\\batch\\in",
      outDir: "C:\\batch\\out",
      settings: BASE_SETTINGS,
      rows,
      onRowsChanged: (r) => {
        latest = r;
      },
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    });

    // Wait until the first GET /jobs/{id} poll has actually fired — at that
    // point `currentJobId` is guaranteed set (it's assigned synchronously
    // right after the submit resolves, strictly before `pollRow` issues its
    // first GET). Stopping any earlier would race the DELETE ahead of the
    // job even existing, and the run would simply complete normally.
    await waitUntil(() =>
      calls.some(
        (c) =>
          c.method === "backend.request" &&
          (c.params as { method?: string; path?: string }).method === "GET" &&
          (c.params as { path?: string }).path?.startsWith("/api/v1/jobs/"),
      ),
    );
    runner.stop();

    const result = await startPromise;
    expect(result.started).toBe(true);
    expect(latest[0]).toMatchObject({ stat: "Waiting", error: "" });
    expect(runner.state).toBe("idle");
  }, 10_000);

  it("reflects noClobber's renamed output file in the output column on a collision", async () => {
    const fs = createMockFs({
      folders: { "C:\\batch\\out": [{ name: "line01.mp4", sizeBytes: 1, mtimeMs: 1 }] },
    });
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 1, fs });
    const runner = new BatchRunner(bridge);
    const rows: BatchRow[] = [makeRow(1, "line01.wav", "Waiting")];
    let latest: BatchRow[] = rows;

    await runner.start({
      mode: "a2v",
      wavDir: "C:\\batch\\in",
      outDir: "C:\\batch\\out",
      settings: BASE_SETTINGS,
      rows,
      onRowsChanged: (r) => {
        latest = r;
      },
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    });

    expect(latest[0]).toMatchObject({ stat: "Done", output: "line01_2.mp4" });
  });

  /** 投入(POST)されたパスとbodyを記録し、500で弾いて行を即Failedにする
   * ——`captureChainBridge`のチェーン/単発 両対応版。両モードを見る節が複数ある
   * ので、`captureChainBridge`と同じくここに置いて共有する。 */
  function captureSubmitBridge(base: NativeBridge): {
    wrapped: NativeBridge;
    submits: Array<{ path: string; body: Record<string, unknown> }>;
  } {
    const submits: Array<{ path: string; body: Record<string, unknown> }> = [];
    const wrapped: NativeBridge = {
      async request<M extends BridgeMethod>(method: M, params: ParamsOf<M>): Promise<ResultOf<M>> {
        if (method === "backend.request") {
          const p = params as { method?: string; path?: string; body?: Record<string, unknown> };
          if (p.method === "POST" && (p.path === "/api/v1/generate" || p.path === "/api/v1/generate/chain")) {
            submits.push({ path: p.path, body: p.body ?? {} });
            return {
              status: 500,
              body: { error: { code: "MOCK_STOP", message: "captured by test" } },
            } as unknown as ResultOf<M>;
          }
        }
        return base.request(method, params);
      },
      requestWithFiles: (method, params, files) => base.requestWithFiles(method, params, files),
      on: (event, handler) => base.on(event, handler),
    };
    return { wrapped, submits };
  }

  // i2vモード（D1/D11、2026-09-15）: 音声の無い行は `POST /api/v1/generate` へ。
  describe("i2vモード", () => {
    const IMG_DIR = "C:\\batch\\img";

    /** 1枚の画像から1行。`wav`にはスキャン元の画像名が入る（出力名の由来）。 */
    function imageRow(queue: number, image: string, overrides: Partial<BatchRow> = {}): BatchRow {
      return makeRow(queue, image, "Waiting", { image, frames: 121, duration: 121 / 24, ...overrides });
    }

    it("音声アップロードを一度も行わず、/api/v1/generate へチェーン専用欄なしのbodyを投げる（クロップOFFならcrop_outputも無い）", async () => {
      const fs = createMockFs();
      const base = createMockBridge({ delayMs: 0, fs });
      const { wrapped: captured, submits } = captureSubmitBridge(base);
      const { wrapped, calls } = spyBridge(captured);
      const runner = new BatchRunner(wrapped);

      await runner.start({
        mode: "i2v",
        wavDir: null,
        imgDir: IMG_DIR,
        outDir: "C:\\batch\\out",
        settings: BASE_SETTINGS,
        rows: [imageRow(1, "cat01.png")],
        sharedConditioningImages: [],
      });

      const audioUploads = calls.filter(
        (c) => c.method === "backend.uploadFile" && (c.params as { kind: string }).kind === "audio",
      );
      expect(audioUploads).toHaveLength(0);

      expect(submits).toHaveLength(1);
      expect(submits[0]!.path).toBe("/api/v1/generate");
      const body = submits[0]!.body;
      expect(body.num_frames).toBe(121);
      expect(body.width).toBe(512);
      expect(body.height).toBe(320);
      for (const banned of ["clips", "source_audio", "stage2_window", "chunked_upsample", "pipeline"]) {
        expect(body).not.toHaveProperty(banned);
      }
      // §3-153 (2026-09-16): `crop_output` は恒久的な禁止キーではなくなった。
      // ここで無いのは BASE_SETTINGS がクロップOFF（`cropOutput: null`）だから。
      expect(body).not.toHaveProperty("crop_output");
      // 行画像はアップロードされ、frame 0 の単一キーフレームとして載る。カードが
      // 無いのでstrengthはDEFAULT_STRENGTH(0.8)。
      expect(body.conditioning_images).toEqual([
        { image_id: expect.stringMatching(/^mock-image-\d+$/), frame_idx: 0, strength: 0.8 },
      ]);
    });

    it("出力名はスキャン元の画像名の語幹 + .mp4（noClobber付き）", async () => {
      const fs = createMockFs();
      const bridge = createMockBridge({ delayMs: 0, runningPollCount: 1, fs });
      const { wrapped, calls } = spyBridge(bridge);
      const runner = new BatchRunner(wrapped);
      let latest: BatchRow[] = [];

      await runner.start({
        mode: "i2v",
        wavDir: null,
        imgDir: IMG_DIR,
        outDir: "C:\\batch\\out",
        settings: BASE_SETTINGS,
        rows: [imageRow(1, "cat01.png")],
        sharedConditioningImages: [],
        onRowsChanged: (r) => {
          latest = r;
        },
        pollIntervalMs: POLL_MS,
        jobBusyBackoffMs: BACKOFF_MS,
      });

      expect(latest[0]).toMatchObject({ stat: "Done", output: "cat01.mp4", error: "" });
      const download = calls.find((c) => c.method === "backend.downloadVideo");
      expect(download?.params).toMatchObject({ fileName: "cat01.mp4", noClobber: true });
      expect(fs.folders.get("C:\\batch\\out")?.some((e) => e.name === "cat01.mp4")).toBe(true);
    });

    it("409は3回まで再試行してから行をFailedにする", async () => {
      const bridge = createMockBridge({ delayMs: 0, runningPollCount: 50 });
      // 単一ジョブ枠を埋めて、以後の /api/v1/generate をすべて409にする。
      await bridge.request("backend.request", {
        method: "POST",
        path: "/api/v1/generate",
        body: { prompt: "occupying the slot" },
      });
      const { wrapped, calls } = spyBridge(bridge);
      const runner = new BatchRunner(wrapped);
      let latest: BatchRow[] = [];

      await runner.start({
        mode: "i2v",
        wavDir: null,
        imgDir: IMG_DIR,
        outDir: "C:\\batch\\out",
        settings: BASE_SETTINGS,
        rows: [imageRow(1, "cat01.png")],
        sharedConditioningImages: [],
        onRowsChanged: (r) => {
          latest = r;
        },
        pollIntervalMs: POLL_MS,
        jobBusyBackoffMs: BACKOFF_MS,
      });

      const submits = calls.filter(
        (c) =>
          c.method === "backend.request" &&
          (c.params as { method?: string; path?: string }).method === "POST" &&
          (c.params as { path?: string }).path === "/api/v1/generate",
      );
      expect(submits).toHaveLength(3);
      expect(latest[0]).toMatchObject({ stat: "Failed", error: "server busy (409) after retries" });
    }, 10_000);
  });

  // D5 案A（2026-09-15）: 行画像のstrengthは「Sharedが参照するのと同じカード」の
  // 値。readyなカードが無ければ DEFAULT_STRENGTH(0.8)。a2vの1.0固定はここで廃止。
  describe("行画像のstrength（D5 案A）", () => {
    const IMG_DIR = "C:\\batch\\img";

    /** 1行だけ走らせて、投入されたbodyの`conditioning_images`を返す。
     * a2vはチェーンのclips[0]、i2vはトップレベル。 */
    async function conditioningFor(
      mode: BatchMode,
      sharedConditioningImages: ConditioningImage[],
      image = "face.png",
    ): Promise<Array<Record<string, unknown>>> {
      const fs = createMockFs();
      const base = createMockBridge({ delayMs: 0, fs });
      const submits: Array<{ path: string; body: Record<string, unknown> }> = [];
      const bridge: NativeBridge = {
        async request<M extends BridgeMethod>(method: M, params: ParamsOf<M>): Promise<ResultOf<M>> {
          if (method === "backend.request") {
            const p = params as { method?: string; path?: string; body?: Record<string, unknown> };
            if (p.method === "POST" && (p.path === "/api/v1/generate" || p.path === "/api/v1/generate/chain")) {
              submits.push({ path: p.path, body: p.body ?? {} });
              return {
                status: 500,
                body: { error: { code: "MOCK_STOP", message: "captured by test" } },
              } as unknown as ResultOf<M>;
            }
          }
          return base.request(method, params);
        },
        requestWithFiles: (method, params, files) => base.requestWithFiles(method, params, files),
        on: (event, handler) => base.on(event, handler),
      };
      const runner = new BatchRunner(bridge);

      await runner.start({
        mode,
        wavDir: mode === "a2v" ? "C:\\batch\\in" : null,
        imgDir: IMG_DIR,
        outDir: "C:\\batch\\out",
        settings: BASE_SETTINGS,
        rows: [makeRow(1, mode === "a2v" ? "a.wav" : image, "Waiting", { image })],
        sharedConditioningImages,
      });

      expect(submits).toHaveLength(1);
      const body = submits[0]!.body;
      if (mode === "a2v") {
        const clips = body.clips as Array<{ conditioning_images?: Array<Record<string, unknown>> }>;
        return clips[0]?.conditioning_images ?? [];
      }
      return (body.conditioning_images as Array<Record<string, unknown>> | undefined) ?? [];
    }

    const CARD: ConditioningImage[] = [{ image_id: "kf-1", frame_idx: 0, strength: 0.55 }];

    /** 行画像の`image_id`はモックの採番（a2vは音声アップロードが先に1つ消費する）
     * 次第なので、値ではなく形で照合する。 */
    function rowImageAt(strength: number) {
      return [{ image_id: expect.stringMatching(/^mock-image-\d+$/) as unknown as string, frame_idx: 0, strength }];
    }

    it("a2vの行画像はカードの値を使う（1.0固定ではない）", async () => {
      expect(await conditioningFor("a2v", CARD)).toEqual(rowImageAt(0.55));
    });

    it("readyなカードが無ければ両モードとも0.8", async () => {
      expect(await conditioningFor("a2v", [])).toEqual(rowImageAt(0.8));
      expect(await conditioningFor("i2v", [])).toEqual(rowImageAt(0.8));
    });

    it("Shared行はカードの値がそのまま載る（frame_idxもstrengthも加工しない）", async () => {
      expect(await conditioningFor("a2v", CARD, IMAGE_SHARED)).toEqual(CARD);
      expect(await conditioningFor("i2v", CARD, IMAGE_SHARED)).toEqual(CARD);
    });
  });

  // 行ごとの`<lora:>`タグ（§3-1 の1箇条 → CLOSED §3-159）: 各行は Add/Replace で合成してから、Create と
  // 同じ `parseLoraPrompt` に通す——行セルは生のまま、解析は送信時の1回だけ。
  // `parseLoraPrompt` は同名を解消しないので `dedupeLoraSpecs`（位置＝先勝ち・
  // 強度＝後勝ち）を重ねる。i2v行も同じ経路なので、両モードで同じ結論を見る。
  describe("行ごとの<lora:>タグ", () => {
    /** 1行だけ走らせて、投入されたbodyを返す（a2vはチェーン、i2vは単発）。 */
    async function bodyFor(
      mode: BatchMode,
      promptCommon: string,
      rowPrompt: string,
      promptMode: BatchRunnerSettings["promptMode"] = "add",
    ): Promise<Record<string, unknown>> {
      const fs = createMockFs();
      const base = createMockBridge({ delayMs: 0, fs });
      const { wrapped, submits } = captureSubmitBridge(base);
      const runner = new BatchRunner(wrapped);

      await runner.start({
        mode,
        wavDir: mode === "a2v" ? "C:\\batch\\in" : null,
        imgDir: "C:\\batch\\img",
        outDir: "C:\\batch\\out",
        settings: { ...BASE_SETTINGS, promptCommon, promptMode },
        rows: [makeRow(1, mode === "a2v" ? "a.wav" : "cat01.png", "Waiting", { prompt: rowPrompt })],
        sharedConditioningImages: [],
      });

      expect(submits).toHaveLength(1);
      expect(submits[0]!.path).toBe(mode === "a2v" ? "/api/v1/generate/chain" : "/api/v1/generate");
      return submits[0]!.body;
    }

    const BOTH_MODES = ["a2v", "i2v"] as const;

    it("Add: カードのタグと行のタグが和集合で載り、本文からは両方とも消える", async () => {
      for (const mode of BOTH_MODES) {
        const body = await bodyFor(mode, "a cat <lora:A:0.6>", "<lora:B:0.8>");
        expect(body.loras).toEqual([
          { name: "A", strength: 0.6 },
          { name: "B", strength: 0.8 },
        ]);
        // 空白の畳み込みは合成後の文字列全体に及ぶ——行のタグが末尾に残した
        // 空白も消える（カード側だけを畳んでいた旧経路との違い）。
        expect(body.prompt).toBe("a cat");
      }
    });

    it("Add: 同名はカードと行で衝突し、行の強度が勝つ（位置は先に出たカード側）", async () => {
      for (const mode of BOTH_MODES) {
        const body = await bodyFor(mode, "a cat <lora:A:0.6> <lora:B:0.8>", "<lora:A:1.2>");
        expect(body.loras).toEqual([
          { name: "A", strength: 1.2 },
          { name: "B", strength: 0.8 },
        ]);
      }
    });
  });

  // §1-126 (MiniMax H3): `route: "generate"` sends every a2v row to the single
  // route with its `source_audio`, and both modes apply Create's omissions and
  // sampling values. Without those settings (LTX) the bodies are unchanged.
  describe("§1-126 the single-route A2V (MiniMax H3)", () => {
    const H3_SETTINGS: BatchRunnerSettings = {
      ...BASE_SETTINGS,
      promptCommon: "a cat <lora:A:0.6>",
      route: "generate",
      sourceAudioStrength: 0.7,
      omitImageStrength: true,
      omitLoraAudioStrength: true,
      sampling: { numInferenceSteps: 20, shiftVideo: 12, shiftAudio: 3 },
    };
    const CARD: ConditioningImage[] = [{ image_id: "kf-1", frame_idx: 0, strength: 0.55 }];

    async function bodyOf(mode: BatchMode, settings: BatchRunnerSettings, image: string = IMAGE_SHARED) {
      const fs = createMockFs();
      const base = createMockBridge({ delayMs: 0, fs });
      const { wrapped: captured, submits } = captureSubmitBridge(base);
      const { wrapped, calls } = spyBridge(captured);
      const runner = new BatchRunner(wrapped);
      await runner.start({
        mode,
        wavDir: mode === "a2v" ? "C:\\batch\\in" : null,
        imgDir: "C:\\batch\\img",
        outDir: "C:\\batch\\out",
        settings,
        rows: [makeRow(1, mode === "a2v" ? "a.wav" : "cat01.png", "Waiting", { image, frames: 90 })],
        sharedConditioningImages: CARD,
      });
      expect(submits).toHaveLength(1);
      return { ...submits[0]!, calls };
    }

    it("an a2v row goes to /generate with source_audio, no image strength, no LoRA audio strength, the sampling values", async () => {
      const { path, body, calls } = await bodyOf("a2v", H3_SETTINGS);
      expect(path).toBe("/api/v1/generate");
      const audioUpload = calls.find(
        (c) => c.method === "backend.uploadFile" && (c.params as { kind: string }).kind === "audio",
      );
      expect(audioUpload).toBeDefined();
      expect(body.num_frames).toBe(90);
      expect(body.source_audio).toEqual({ audio_id: expect.stringMatching(/^mock-audio-/), strength: 0.7 });
      expect(body.conditioning_images).toEqual([{ image_id: "kf-1", frame_idx: 0 }]);
      expect(body.loras).toEqual([{ name: "A", strength: 0.6 }]);
      expect(body).toMatchObject({ num_inference_steps: 20, shift_video: 12, shift_audio: 3 });
      for (const banned of ["clips", "stage2_window", "chunked_upsample", "pipeline", "overlap_frames"]) {
        expect(body).not.toHaveProperty(banned);
      }
      // Key order: the sampling values right after `seed`, `source_audio` last.
      const keys = Object.keys(body);
      expect(keys.indexOf("num_inference_steps")).toBe(keys.indexOf("seed") + 1);
      expect(keys.at(-1)).toBe("source_audio");
    });
  });
});
