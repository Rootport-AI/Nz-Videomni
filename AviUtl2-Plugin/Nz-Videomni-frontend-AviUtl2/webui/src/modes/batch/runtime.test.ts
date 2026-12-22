import { beforeEach, describe, expect, it, vi } from "vitest";
import { createMockBridge, createMockFs } from "../../bridge/mockBridge";
import {
  RUN_LOCK_OWNER_BATCH_I2V_LONG,
  __resetRunLockForTests,
  acquireRunLock,
  getRunLockOwner,
  isRunLockHeld,
  releaseRunLock,
} from "../../shell/runLock";
import type { BatchRunnerSettings } from "./batchRunner";
import { IMAGE_SHARED } from "./manifestMerge";
import type { BatchRow, BatchStat } from "./manifestMerge";
import { __resetBatchRuntimeForTests, getBatchA2vRuntime } from "./runtime";
import type { RunBatchA2vParams } from "./runtime";

const POLL_MS = 4;
const BACKOFF_MS = 4;
const WAV_DIR = "C:\\batch\\wav";
const IMG_DIR = "C:\\batch\\img";
const OUT_DIR = "C:\\batch\\out";

const SETTINGS: BatchRunnerSettings = {
  promptCommon: "a cat",
  promptMode: "add",
  width: 512,
  height: 320,
  cropOutput: null,
  frameRate: 24,
  seed: -1,
  chunkedUpsample: true,
};

/** The scan-derived state a run freezes into the snapshot. Most tests do not
 * care about the values themselves, only that they survive a remount. */
const SCANNED = { imageFileNames: ["cover.png"], scannedFps: 24, scannedMaxFrames: 481 };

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

async function waitUntil(predicate: () => boolean, timeoutMs = 2_000, intervalMs = 2): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error("waitUntil: timed out");
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
}

describe("batch A2V runtime", () => {
  beforeEach(() => {
    __resetBatchRuntimeForTests();
    __resetRunLockForTests();
  });

  it("run()はランロックを取得し、走行完了(idle遷移)で解放する", async () => {
    const fs = createMockFs();
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 1, fs });
    const runtime = getBatchA2vRuntime();

    runtime.run({
      bridge,
      mode: "a2v",
      wavDir: WAV_DIR,
      imgDir: IMG_DIR,
      outDir: OUT_DIR,
      settings: SETTINGS,
      rows: [makeRow(1, "a.wav", "Waiting")],
      ...SCANNED,
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    });

    // 走行中はロック保持（所有者はA2V側）。
    expect(runtime.getSnapshot().state).toBe("running");
    expect(getRunLockOwner()).toBe("batch-a2v");

    await waitUntil(() => runtime.getSnapshot().state === "idle");
    expect(runtime.getSnapshot().lastStartResult).toEqual({ started: true, reason: "completed" });
    expect(runtime.getSnapshot().rows[0]).toMatchObject({ stat: "Done", output: "a.mp4" });
    // 完了と同時に解放されている。
    expect(isRunLockHeld()).toBe(false);
  });

  // 順序規律（i2v-long `runtime.ts:161-172`の実害と同じもの）: 開始時の入力は
  // `start()`の「前」に公開しなければならない。後から書くと、`start()`が最初の
  // awaitまでの同期区間で飛ばした1行目のGenerating更新を、開始時の行で
  // 上書きしてしまう（1行目だけWaitingのまま止まって見える）。
  it("run()から戻った同一tickで、1行目は既にGeneratingとして見えている（開始時の行で上書きしない）", async () => {
    const fs = createMockFs();
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 1, fs, holdUploads: true });
    const runtime = getBatchA2vRuntime();

    runtime.run({
      bridge,
      mode: "a2v",
      wavDir: WAV_DIR,
      imgDir: IMG_DIR,
      outDir: OUT_DIR,
      settings: SETTINGS,
      rows: [makeRow(1, "a.wav", "Waiting"), makeRow(2, "b.wav", "Waiting")],
      ...SCANNED,
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    });

    const snap = runtime.getSnapshot();
    expect(snap.state).toBe("running");
    expect(snap.wavDir).toBe(WAV_DIR);
    expect(snap.imgDir).toBe(IMG_DIR);
    expect(snap.outDir).toBe(OUT_DIR);
    expect(snap.imageFileNames).toEqual(["cover.png"]);
    expect(snap.scannedFps).toBe(24);
    expect(snap.scannedMaxFrames).toBe(481);
    expect(snap.rows[0]?.stat).toBe("Generating");
    expect(snap.rows[1]?.stat).toBe("Waiting");

    // 走行を最後まで進めてから終わる（走りっぱなしのランナーを残さない）。
    bridge.releaseUploads();
    await waitUntil(() => runtime.getSnapshot().state === "idle", 10_000);
  }, 15_000);

  it("started:false（対象行ゼロ）ならロックは返される", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    const runtime = getBatchA2vRuntime();

    runtime.run({
      bridge,
      mode: "a2v",
      wavDir: WAV_DIR,
      outDir: OUT_DIR,
      settings: SETTINGS,
      rows: [makeRow(1, "a.wav", "Done", { output: "a.mp4" })],
      ...SCANNED,
    });

    expect(runtime.getSnapshot().state).toBe("idle");
    await waitUntil(() => runtime.getSnapshot().lastStartResult !== null);
    expect(runtime.getSnapshot().lastStartResult).toEqual({ started: false, reason: "no rows to process" });
    expect(isRunLockHeld()).toBe(false);
    // ロックが返っているので、直後に他方が取得できる。
    expect(acquireRunLock(RUN_LOCK_OWNER_BATCH_I2V_LONG)).not.toBeNull();
  });

  it("他方(バッチi2v-long)がロックを保持中なら開始せず、理由だけを残す", () => {
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 1 });
    const runtime = getBatchA2vRuntime();
    const otherToken = acquireRunLock(RUN_LOCK_OWNER_BATCH_I2V_LONG);

    runtime.run({
      bridge,
      mode: "a2v",
      wavDir: WAV_DIR,
      outDir: OUT_DIR,
      settings: SETTINGS,
      rows: [makeRow(1, "a.wav", "Waiting")],
      ...SCANNED,
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    });

    const snap = runtime.getSnapshot();
    expect(snap.state).toBe("idle");
    expect(snap.rows).toEqual([]);
    expect(snap.wavDir).toBeNull();
    expect(snap.lastStartResult?.started).toBe(false);
    expect(snap.lastStartResult?.reason).toContain("batch-i2v-long");
    // 他方のロックは横取りも解放もされていない。
    expect(getRunLockOwner()).toBe("batch-i2v-long");
    expect(releaseRunLock(otherToken)).toBe(true);
  });

  it("走行中の重複run()はロック取得に失敗して二重実行しない", async () => {
    const fs = createMockFs();
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 3, fs });
    const runtime = getBatchA2vRuntime();
    const params: RunBatchA2vParams = {
      bridge,
      mode: "a2v",
      wavDir: WAV_DIR,
      outDir: OUT_DIR,
      settings: SETTINGS,
      rows: [makeRow(1, "a.wav", "Waiting")],
      ...SCANNED,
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

  // バックエンドの `Docs/PENDING_TASKS_CLOSED.md` §3-47-02の直接証明（操作レベル）: 走行中に購読者が入れ替わっても、あとから
  // 購読した側のStopがその走行に効く。修正前は新しいマウントが新しいランナーを
  // 作っていたため、Stopは「自分の空のランナー」を止めるだけで、実際に走って
  // いる方は止められなかった（＝孤児化）。
  it("走行中に購読者が入れ替わっても、新しい購読者のstop()がその走行に効く", async () => {
    const fs = createMockFs();
    const bridge = createMockBridge({ delayMs: 0, runningPollCount: 3, fs });
    const runtime = getBatchA2vRuntime();

    const unsubscribeFirst = runtime.subscribe(vi.fn());
    runtime.run({
      bridge,
      mode: "a2v",
      wavDir: WAV_DIR,
      outDir: OUT_DIR,
      settings: SETTINGS,
      rows: [makeRow(1, "a.wav", "Waiting"), makeRow(2, "b.wav", "Waiting")],
      ...SCANNED,
      pollIntervalMs: POLL_MS,
      jobBusyBackoffMs: BACKOFF_MS,
    });
    expect(runtime.getSnapshot().state).toBe("running");

    // リマウント相当の購読者入れ替え。
    unsubscribeFirst();
    const secondListener = vi.fn();
    runtime.subscribe(secondListener);

    // 新しい購読者から止められる（＝同じランナーに繋がっている証拠）。
    runtime.stop();
    expect(runtime.getSnapshot().state).toBe("stopping");
    expect(secondListener).toHaveBeenCalled();
    // 中止要求だけではロックを返さない（生成中の1本がジョブ枠を占有中）。
    expect(getRunLockOwner()).toBe("batch-a2v");

    await waitUntil(() => runtime.getSnapshot().state === "idle");
    // 実際に止まっている: 1本目は完走し、2本目には進んでいない。
    expect(runtime.getSnapshot().rows[0]?.stat).toBe("Done");
    expect(runtime.getSnapshot().rows[1]?.stat).toBe("Waiting");
    expect(isRunLockHeld()).toBe(false);
  }, 10_000);
});
