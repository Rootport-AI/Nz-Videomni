import { beforeEach, describe, expect, it } from "vitest";
import type { GenerateChainRequest } from "../../api/types";
import { createMockBridge, createMockFs } from "../../bridge/mockBridge";
import {
  RUN_LOCK_OWNER_BATCH_A2V,
  __resetRunLockForTests,
  acquireRunLock,
  getRunLockOwner,
  isRunLockHeld,
  releaseRunLock,
} from "../../shell/runLock";
import type { I2vLongRunnerSettings } from "./batchI2vLongRunner";
import type { I2vLongRow, I2vLongStat } from "./imageRows";
import { __resetI2vLongRuntimeForTests, getI2vLongRuntime } from "./runtime";

const POLL_MS = 4;
const BACKOFF_MS = 4;
const IMG_DIR = "C:\\batch\\img";
const OUT_DIR = "C:\\batch\\out";

function template(): GenerateChainRequest {
  return {
    prompt: "a cat walking",
    width: 768,
    height: 512,
    frame_rate: 24,
    seed: 42,
    overlap_frames: 3,
    overlap_strength: 0.5,
    clips: [{ num_frames: 121 }, { num_frames: 121 }],
    chunked_upsample: true,
  };
}

function makeRow(queue: number, image: string, stat: I2vLongStat): I2vLongRow {
  return { queue, image, prompt: "", stat, output: "", error: "" };
}

/** The run's non-template settings (row-prompt add/replace mode) — irrelevant
 * to this file's concerns, so every call passes the panel's own default. */
const SETTINGS: I2vLongRunnerSettings = { promptMode: "add" };

async function waitUntil(predicate: () => boolean, timeoutMs = 2_000, intervalMs = 2): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error("waitUntil: timed out");
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
}

describe("batch i2v-long runtime", () => {
  beforeEach(() => {
    __resetI2vLongRuntimeForTests();
    __resetRunLockForTests();
  });

  it("run()はランロックを取得し、走行完了(idle遷移)で解放する", async () => {
    const fs = createMockFs();
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 1, fs });
    const runtime = getI2vLongRuntime();

    runtime.run({
      bridge,
      imgDir: IMG_DIR,
      outDir: OUT_DIR,
      template: template(),
      settings: SETTINGS,
      rows: [makeRow(1, "a.png", "Waiting")],
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    });

    // 走行中はロック保持（所有者はi2v-long側）。
    expect(runtime.getSnapshot().state).toBe("running");
    expect(getRunLockOwner()).toBe("batch-i2v-long");

    await waitUntil(() => runtime.getSnapshot().state === "idle");
    expect(runtime.getSnapshot().lastStartResult).toEqual({ started: true, reason: "completed" });
    expect(runtime.getSnapshot().rows[0]).toMatchObject({ stat: "Done", output: "a.mp4" });
    // 完了と同時に解放されている。
    expect(isRunLockHeld()).toBe(false);
  });

  // 実機報告(2026-07-30): 1行目だけSTATUSがWaitingのまま動かず、完了した瞬間に
  // Doneへ飛ぶ。原因は`run()`が`start()`の「後」で`rows: params.rows`を書いて
  // いたこと——`start()`は最初のawaitまで同期実行され、その中で1行目の
  // `Generating`が既にflushされているため、開始時の行で上書きしてしまっていた。
  it("run()から戻った同一tickで、1行目は既にGeneratingとして見えている（開始時の行で上書きしない）", async () => {
    const fs = createMockFs();
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 1, fs, holdUploads: true });
    const runtime = getI2vLongRuntime();

    runtime.run({
      bridge,
      imgDir: IMG_DIR,
      outDir: OUT_DIR,
      template: template(),
      settings: SETTINGS,
      rows: [makeRow(1, "a.png", "Waiting"), makeRow(2, "b.png", "Waiting")],
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    });

    const snap = runtime.getSnapshot();
    expect(snap.state).toBe("running");
    expect(snap.imgDir).toBe(IMG_DIR);
    expect(snap.outDir).toBe(OUT_DIR);
    expect(snap.rows[0]?.stat).toBe("Generating");
    expect(snap.rows[1]?.stat).toBe("Waiting");

    // 走行を最後まで進めてから終わる（走りっぱなしのランナーを残さない）。
    bridge.releaseUploads();
    await waitUntil(() => runtime.getSnapshot().state === "idle", 10_000);
  }, 15_000);

  it("started:false（対象行ゼロ）ならロックは即座に返される", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    const runtime = getI2vLongRuntime();

    runtime.run({
      bridge,
      imgDir: IMG_DIR,
      outDir: OUT_DIR,
      template: template(),
      settings: SETTINGS,
      rows: [{ queue: 1, image: "a.png", prompt: "", stat: "Done", output: "a.mp4", error: "" }],
    });

    expect(runtime.getSnapshot().state).toBe("idle");
    await waitUntil(() => runtime.getSnapshot().lastStartResult !== null);
    expect(runtime.getSnapshot().lastStartResult).toEqual({ started: false, reason: "no rows to process" });
    expect(isRunLockHeld()).toBe(false);
    // ロックが返っているので、直後に他方が取得できる。
    expect(acquireRunLock(RUN_LOCK_OWNER_BATCH_A2V)).not.toBeNull();
  });

  it("他方(バッチA2V)がロックを保持中なら開始せず、理由だけを残す", () => {
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 1 });
    const runtime = getI2vLongRuntime();
    const otherToken = acquireRunLock(RUN_LOCK_OWNER_BATCH_A2V);

    runtime.run({
      bridge,
      imgDir: IMG_DIR,
      outDir: OUT_DIR,
      template: template(),
      settings: SETTINGS,
      rows: [makeRow(1, "a.png", "Waiting")],
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    });

    const snap = runtime.getSnapshot();
    expect(snap.state).toBe("idle");
    expect(snap.rows).toEqual([]);
    expect(snap.lastStartResult?.started).toBe(false);
    expect(snap.lastStartResult?.reason).toContain("batch-a2v");
    // 他方のロックは横取りも解放もされていない。
    expect(getRunLockOwner()).toBe("batch-a2v");
    expect(releaseRunLock(otherToken)).toBe(true);
  });

  it("走行中の重複run()はロック取得に失敗して二重実行しない", async () => {
    const fs = createMockFs();
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 3, fs });
    const runtime = getI2vLongRuntime();
    const params = {
      bridge,
      imgDir: IMG_DIR,
      outDir: OUT_DIR,
      template: template(),
      settings: SETTINGS,
      rows: [makeRow(1, "a.png", "Waiting")],
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    };

    runtime.run(params);
    expect(runtime.getSnapshot().state).toBe("running");

    runtime.run(params);
    expect(runtime.getSnapshot().state).toBe("running");
    expect(runtime.getSnapshot().lastStartResult?.started).toBe(false);

    await waitUntil(() => runtime.getSnapshot().state === "idle");
    expect(isRunLockHeld()).toBe(false);
  });

  it("stop()ではロックを解放しない（生成中の1枚がまだサーバで走っているため）", async () => {
    const fs = createMockFs();
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 3, fs });
    const runtime = getI2vLongRuntime();

    runtime.run({
      bridge,
      imgDir: IMG_DIR,
      outDir: OUT_DIR,
      template: template(),
      settings: SETTINGS,
      rows: [makeRow(1, "a.png", "Waiting"), makeRow(2, "b.png", "Waiting")],
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    });

    runtime.stop();
    expect(runtime.getSnapshot().state).toBe("stopping");
    expect(isRunLockHeld()).toBe(true);

    await waitUntil(() => runtime.getSnapshot().state === "idle");
    // 走り切ってから初めて解放される。
    expect(isRunLockHeld()).toBe(false);
    expect(runtime.getSnapshot().rows[0]?.stat).toBe("Done");
    expect(runtime.getSnapshot().rows[1]?.stat).toBe("Waiting");
  }, 10_000);
});
