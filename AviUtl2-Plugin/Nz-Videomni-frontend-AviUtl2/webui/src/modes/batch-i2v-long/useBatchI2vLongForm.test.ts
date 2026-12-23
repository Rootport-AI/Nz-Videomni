import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ApiClient } from "../../api/client";
import type { AppConfig, GenerateChainRequest, LoraEntry } from "../../api/types";
import { createMockBridge, createMockFs } from "../../bridge/mockBridge";
import type { MockFsFileEntry } from "../../bridge/mockBridge";
import type { BridgeMethod, NativeBridge, ParamsOf, ResultOf } from "../../bridge";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import {
  RUN_LOCK_OWNER_BATCH_A2V,
  __resetRunLockForTests,
  acquireRunLock,
  releaseRunLock,
} from "../../shell/runLock";
import type { ChainSnapshotSource } from "./chainSnapshot";
import { __resetI2vLongRuntimeForTests } from "./runtime";
import { useBatchI2vLongForm } from "./useBatchI2vLongForm";
import type { UseBatchI2vLongFormResult } from "./useBatchI2vLongForm";

const IMG_DIR = "C:\\shots\\ep01";
const AUTO_OUT_DIR = "C:\\shots\\ep01_i2vlong_out";

// ---------------------------------------------------------------------------
// The Chain form fake. This is the whole point of `ChainSnapshotSource`: the
// batch never imports `useChainForm`, so its tests only need this ~20-line
// object. Every `makeChain()` call produces a FRESH `buildRequest` identity,
// which is exactly what a real Chain-form edit does — that is what makes the
// template memo recompute on rerender.
// ---------------------------------------------------------------------------

interface ChainFakeState {
  prompt?: string;
  seed?: number;
  mode?: "scratch" | "v2v";
  clips?: Array<{ prompt: string; numFrames: number; startImage?: boolean }>;
  isValid?: boolean;
  validityReasons?: string[];
  loras?: Array<{ name: string; strength: number }>;
  /** §1-16 長尺A2V: an audio track attached to the Chain form. */
  hasSourceAudio?: boolean;
  /** §1-15 参照動画: a reference video attached to the Chain form. */
  hasReferenceVideo?: boolean;
  /** 素材（末尾）v2: end material attached to the Chain form. */
  hasEndSource?: boolean;
}

function makeChain(state: ChainFakeState = {}): ChainSnapshotSource {
  const prompt = state.prompt ?? "a cat walking";
  const seed = state.seed ?? -1;
  const mode = state.mode ?? "scratch";
  const clips = state.clips ?? [
    { prompt: "", numFrames: 121 },
    { prompt: "", numFrames: 121 },
  ];
  const validityReasons = state.validityReasons ?? [];
  const isValid = state.isValid ?? validityReasons.length === 0;

  const buildRequest = (): GenerateChainRequest => ({
    prompt,
    width: 768,
    height: 512,
    frame_rate: 24,
    seed,
    overlap_frames: 3,
    overlap_strength: 0.5,
    clips: clips.map((clip) => ({
      ...(clip.prompt ? { prompt: clip.prompt } : {}),
      num_frames: clip.numFrames,
      ...(clip.startImage ? { conditioning_images: [{ image_id: "chain-start", frame_idx: 0, strength: 1 }] } : {}),
    })),
    ...(mode === "v2v" ? { source_video: { video_id: "vid-1", context_frames: 41 } } : {}),
    ...(state.hasSourceAudio ? { source_audio: { audio_id: "aud-1" } } : {}),
    ...(state.loras ? { loras: state.loras } : {}),
    ...(state.hasReferenceVideo
      ? { reference_video_id: "ref-1", conditioning_attention_strength: 0.8, reference_video_strength: 0.9 }
      : {}),
    ...(state.hasEndSource ? { end_source: { video_id: "end-1", context_frames: 136, strength: 1.0 } } : {}),
    chunked_upsample: true,
  });

  return {
    buildRequest,
    mode,
    hasSourceAudio: state.hasSourceAudio ?? false,
    hasReferenceVideo: state.hasReferenceVideo ?? false,
    hasEndSource: state.hasEndSource ?? false,
    clips: clips.map((clip) => ({ prompt: clip.prompt })),
    isValid,
    validityReasons,
    outputFrames: 239,
    outputSeconds: 9.96,
    minClips: 2,
    minFramesForOverlap: 25,
  };
}

/** A `useLoras`-shaped client stub. Only `getLoras` is ever reached from this
 * hook, so the rest of `ApiClient` is deliberately absent — a real client would
 * drag the whole bridge into every one of these tests for nothing. */
function lorasClient(names: string[]): ApiClient {
  const loras: LoraEntry[] = names.map((name) => ({
    name,
    kind: "style",
    has_thumbnail: false,
    exists: true,
    source: "scan",
  }));
  return { getLoras: async () => ({ loras }) } as unknown as ApiClient;
}

interface RenderOpts {
  chain?: ChainSnapshotSource;
  serverBusy?: boolean;
  config?: AppConfig;
  apiClient?: ApiClient;
}

function renderForm(bridge: NativeBridge, opts: RenderOpts = {}) {
  const initialProps = {
    chain: opts.chain ?? makeChain(),
    serverBusy: opts.serverBusy ?? false,
  };
  const config = opts.config ?? FALLBACK_APP_CONFIG;
  const apiClient = opts.apiClient ?? lorasClient([]);
  return renderHook(
    (props: { chain: ChainSnapshotSource; serverBusy: boolean }) =>
      useBatchI2vLongForm(config, props.chain, props.serverBusy, {
        nativeBridge: bridge,
        apiClient,
        // Test-only: the production 1s job poll would make every
        // run-to-completion test take tens of seconds.
        pollIntervalMs: 4,
        jobBusyBackoffMs: 4,
      }),
    { initialProps },
  );
}

function imgFolder(entries: MockFsFileEntry[]) {
  return createMockFs({ folders: { [IMG_DIR]: entries } });
}

function png(name: string, sizeBytes = 1024): MockFsFileEntry {
  return { name, sizeBytes, mtimeMs: 0 };
}

/** Drives the hook to "image folder picked + scanned", the state every guard
 * test starts from. */
async function scanned(result: { current: UseBatchI2vLongFormResult }) {
  await act(async () => {
    await result.current.pickImgDir();
  });
  await act(async () => {
    await result.current.scan();
  });
}

describe("useBatchI2vLongForm", () => {
  beforeEach(() => {
    __resetI2vLongRuntimeForTests();
    __resetRunLockForTests();
  });

  // --- folders -------------------------------------------------------------

  it("出力フォルダを手動指定すると自動導出が止まり、以後は画像フォルダを変えても追随しない", async () => {
    const bridge = createMockBridge({ delayMs: 0, fs: imgFolder([]), pickFolderPath: IMG_DIR });
    const { result } = renderForm(bridge);

    await act(async () => {
      await result.current.setOutDir("D:\\mine");
    });
    expect(result.current.outDirIsAuto).toBe(false);

    await act(async () => {
      await result.current.pickImgDir();
    });
    expect(result.current.imgDir).toBe(IMG_DIR);
    expect(result.current.outDir).toBe("D:\\mine");
  });

  // --- scan ----------------------------------------------------------------

  it("scanはconfig由来の拡張子をfs.listFilesへ渡し、名前昇順で行を作る", async () => {
    const fs = imgFolder([png("b.png"), png("a10.png"), png("a2.png"), png("notes.txt")]);
    const bridge = createMockBridge({ delayMs: 0, fs, pickFolderPath: IMG_DIR });
    const spy = vi.spyOn(bridge, "request");
    const { result } = renderForm(bridge);

    await scanned(result);

    const listCall = spy.mock.calls.find(
      (call) => call[0] === "fs.listFiles" && (call[1] as { extensions?: string[] }).extensions !== undefined,
    );
    expect(listCall).toBeDefined();
    expect((listCall![1] as { extensions?: string[] }).extensions).toEqual(
      FALLBACK_APP_CONFIG.upload.allowed_image_extensions,
    );
    expect(result.current.rows.map((r) => r.image)).toEqual(["a2.png", "a10.png", "b.png"]);
    expect(result.current.rows.map((r) => r.queue)).toEqual([1, 2, 3]);
  });

  it("max_image_size_mbを超える画像はscan時点でFailedになる（伝搬の確認）", async () => {
    const config: AppConfig = {
      ...FALLBACK_APP_CONFIG,
      upload: { ...FALLBACK_APP_CONFIG.upload, max_image_size_mb: 1 },
    };
    const fs = imgFolder([png("small.png", 512), png("huge.png", 2 * 1024 * 1024)]);
    const bridge = createMockBridge({ delayMs: 0, fs, pickFolderPath: IMG_DIR });
    const { result } = renderForm(bridge, { config });

    await scanned(result);

    expect(result.current.rows.find((r) => r.image === "small.png")?.stat).toBe("Waiting");
    const huge = result.current.rows.find((r) => r.image === "huge.png");
    expect(huge?.stat).toBe("Failed");
    expect(huge?.error).toContain("too large");
  });

  // 素材（末尾）: 音声・参照とまったく同型。バッチは `end_source` を剥がして
  // 送るので、「素材（末尾）を外して」の1行だけを見せ、chain側の末尾理由は重ねない。
  // 逆順Chained (2026-08-18) で増えた `endSourceAudioOverlapBudget` も同じ扱い
  // （素材を外せば消える理由なので、`CHAIN_END_SOURCE_REASON_CODES` に入っている）。
  it("chain.hasEndSourceでendSourceAttached、かつchain側の末尾理由は抑制される", () => {
    const bridge = createMockBridge({ delayMs: 0, fs: imgFolder([]) });
    const chain = makeChain({
      hasEndSource: true,
      isValid: false,
      validityReasons: ["endSourceTooShort", "endSourceAudioOverlapBudget", "endSourceNeedsOverlap", "minClips"],
    });
    const { result } = renderForm(bridge, { chain });

    expect(result.current.blockReasons).toContain("endSourceAttached");
    expect(result.current.chainBlockReasons).toEqual(["minClips"]);
    expect(result.current.canStart).toBe(false);
  });

  // --- Chain 画面の promptEmpty の間引き（バッチ開始ゲートの 1 規則化） ---------

  it("Chain のメインプロンプトが空でも、全行に追加プロンプトがあれば開始できる（add・replace）", async () => {
    const fs = imgFolder([png("a.png"), png("b.png")]);
    const bridge = createMockBridge({ delayMs: 0, fs, pickFolderPath: IMG_DIR });
    const chain = makeChain({ prompt: "", isValid: false, validityReasons: ["promptEmpty"] });
    const { result } = renderForm(bridge, { chain });
    await scanned(result);

    act(() => result.current.setRowPromptLocal(0, "a dog"));
    act(() => result.current.setRowPromptLocal(1, "a cat"));
    expect(result.current.chainBlockReasons).toEqual([]);
    expect(result.current.blockReasons).not.toContain("promptEmpty");
    expect(result.current.canStart).toBe(true);

    act(() => result.current.setPromptMode("replace"));
    expect(result.current.chainBlockReasons).toEqual([]);
    expect(result.current.blockReasons).not.toContain("promptEmpty");
    expect(result.current.canStart).toBe(true);
  });

  it("Chain のメインプロンプトが空で 1 行だけ埋めると、空の行が promptEmpty で塞ぐ", async () => {
    const fs = imgFolder([png("a.png"), png("b.png")]);
    const bridge = createMockBridge({ delayMs: 0, fs, pickFolderPath: IMG_DIR });
    const chain = makeChain({ prompt: "", isValid: false, validityReasons: ["promptEmpty"] });
    const { result } = renderForm(bridge, { chain });
    await scanned(result);

    act(() => result.current.setRowPromptLocal(0, "a dog"));
    expect(result.current.chainBlockReasons).toEqual([]);
    expect(result.current.promptEmptyQueues).toEqual([2]);
    expect(result.current.blockReasons).toContain("promptEmpty");
    expect(result.current.canStart).toBe(false);
  });

  it("Chain の promptEmpty 以外の理由は間引かずにそのまま残る", async () => {
    const fs = imgFolder([png("a.png"), png("b.png")]);
    const bridge = createMockBridge({ delayMs: 0, fs, pickFolderPath: IMG_DIR });
    const chain = makeChain({ prompt: "", isValid: false, validityReasons: ["promptEmpty", "cropInvalid"] });
    const { result } = renderForm(bridge, { chain });
    await scanned(result);

    act(() => result.current.setRowPromptLocal(0, "a dog"));
    act(() => result.current.setRowPromptLocal(1, "a cat"));
    expect(result.current.chainBlockReasons).toEqual(["cropInvalid"]);
    expect(result.current.canStart).toBe(false);
  });

  it("既知LoRA名に無い名前があればunknownLoraTag", async () => {
    const bridge = createMockBridge({ delayMs: 0, fs: imgFolder([]) });
    const chain = makeChain({ loras: [{ name: "Ghost", strength: 1 }] });
    const { result } = renderForm(bridge, { chain, apiClient: lorasClient(["Pixar_Toon"]) });

    await waitFor(() => {
      expect(result.current.blockReasons).toContain("unknownLoraTag");
    });
  });

  it("serverBusyでjobActive", () => {
    const bridge = createMockBridge({ delayMs: 0, fs: imgFolder([]) });
    const { result } = renderForm(bridge, { serverBusy: true });

    expect(result.current.blockReasons).toContain("jobActive");
  });

  // 共有ランロック（`shell/runLock.ts`）がバッチA2V側に握られている間は開始できない。
  // 理由を出さないと、押しても何も起きないボタンになる（runtime.run が取得に失敗して
  // 黙って idle のまま戻る）。
  it("バッチA2Vがランロックを保持している間はlockedByOtherで開始できない", async () => {
    const fs = imgFolder([png("a.png")]);
    const bridge = createMockBridge({ delayMs: 0, fs, pickFolderPath: IMG_DIR });
    const { result } = renderForm(bridge);
    await scanned(result);
    // 満たせば開始できる状態から始める（ロック以外の理由が混ざらないこと）。
    expect(result.current.blockReasons).toEqual([]);

    const token = acquireRunLock(RUN_LOCK_OWNER_BATCH_A2V);
    expect(token).not.toBeNull();
    await act(async () => {
      await Promise.resolve();
    });

    expect(result.current.blockReasons).toEqual(["lockedByOther"]);
    expect(result.current.canStart).toBe(false);

    // A2V側が解放すれば即座に開始できるようになる（購読が効いていること）。
    await act(async () => {
      releaseRunLock(token);
      await Promise.resolve();
    });
    expect(result.current.blockReasons).toEqual([]);
    expect(result.current.canStart).toBe(true);
  });

  // --- snapshot freeze ------------------------------------------------------

  it("start後にchainフェイクを変えても、ランナーへ渡ったtemplateは変わらない", async () => {
    const fs = imgFolder([png("a.png")]);
    const bridge = createMockBridge({ delayMs: 0, fs, pickFolderPath: IMG_DIR, runningPollCount: 30 });
    const chainBodies: Array<Record<string, unknown>> = [];
    const capturing: NativeBridge = {
      async request<M extends BridgeMethod>(method: M, params: ParamsOf<M>): Promise<ResultOf<M>> {
        if (method === "backend.request") {
          const p = params as { method?: string; path?: string; body?: Record<string, unknown> };
          if (p.method === "POST" && p.path === "/api/v1/generate/chain") {
            chainBodies.push(p.body ?? {});
            return { status: 500, body: { error: { code: "MOCK_STOP", message: "captured" } } } as unknown as ResultOf<M>;
          }
        }
        return bridge.request(method, params);
      },
      requestWithFiles: (m, p, f) => bridge.requestWithFiles(m, p, f),
      on: (e, h) => bridge.on(e, h),
    };

    const { result, rerender } = renderForm(capturing, { chain: makeChain({ prompt: "before" }) });
    await scanned(result);

    const startedTemplate = result.current.templatePreview;
    act(() => result.current.start());

    // 走行中にChain画面が編集された、を模す。
    rerender({ chain: makeChain({ prompt: "AFTER EDIT" }), serverBusy: false });
    expect(result.current.templatePreview.prompt).toBe("AFTER EDIT");
    expect(result.current.templatePreview).not.toBe(startedTemplate);

    await waitFor(() => {
      expect(chainBodies).toHaveLength(1);
    });
    // 送信されたのは開始時点のスナップショット。
    expect(chainBodies[0]?.prompt).toBe("before");

    // The runtime is module state: end the run here, not inside the next test.
    await waitFor(() => {
      expect(result.current.runnerState).toBe("idle");
    });
  });

  // 行ごとプロンプトが実際に送信ボディへ載ることの通しピン（2026-07-30）。
  it("start()は行ごとのプロンプトを合成して送る（modeは開始時点で凍結される）", async () => {
    const fs = imgFolder([png("a.png"), png("b.png")]);
    const bridge = createMockBridge({ delayMs: 0, fs, pickFolderPath: IMG_DIR });
    const chainBodies: Array<Record<string, unknown>> = [];
    const capturing: NativeBridge = {
      async request<M extends BridgeMethod>(method: M, params: ParamsOf<M>): Promise<ResultOf<M>> {
        if (method === "backend.request") {
          const p = params as { method?: string; path?: string; body?: Record<string, unknown> };
          if (p.method === "POST" && p.path === "/api/v1/generate/chain") {
            chainBodies.push(p.body ?? {});
            return { status: 500, body: { error: { code: "MOCK_STOP", message: "captured" } } } as unknown as ResultOf<M>;
          }
        }
        return bridge.request(method, params);
      },
      requestWithFiles: (m, p, f) => bridge.requestWithFiles(m, p, f),
      on: (e, h) => bridge.on(e, h),
    };

    const { result } = renderForm(capturing, { chain: makeChain({ prompt: "a cat walking" }) });
    await scanned(result);

    act(() => result.current.setRowPromptLocal(0, "in the rain"));
    act(() => result.current.start());

    // 走行開始後にラジオを切り替えても、走行中のバッチには効かない。
    act(() => result.current.setPromptMode("replace"));

    await waitFor(() => {
      expect(chainBodies).toHaveLength(2);
    }, { timeout: 5_000 });
    expect(chainBodies.map((b) => b.prompt)).toEqual(["a cat walking in the rain", "a cat walking"]);

    await waitFor(() => {
      expect(result.current.runnerState).toBe("idle");
    }, { timeout: 5_000 });
  }, 10_000);

  it("スキャン中と「開始」の前にリマウントしても、入力が全部残る", async () => {
    const fs = imgFolder([png("a.png"), png("b.png")]);
    const bridge = createMockBridge({ delayMs: 0, fs, pickFolderPath: IMG_DIR });
    const first = renderForm(bridge);
    await act(() => first.result.current.pickImgDir());
    await act(() => first.result.current.setOutDir("D:\\mine"));
    let scanning = Promise.resolve();
    act(() => {
      scanning = first.result.current.scan();
    });
    first.unmount();

    // スキャン中のまま戻るので、読んでいる最中のフォルダは替えられない。
    const second = renderForm(bridge);
    expect(second.result.current.isScanning).toBe(true);
    await act(() => scanning);
    expect(second.result.current.isScanning).toBe(false);

    act(() => {
      second.result.current.setPromptMode("replace");
      second.result.current.setRowPromptLocal(0, "a dog");
      second.result.current.setRowPromptLocal(1, "a cat");
    });
    second.unmount();

    const third = renderForm(bridge);
    expect(third.result.current.imgDir).toBe(IMG_DIR);
    expect(third.result.current.outDir).toBe("D:\\mine");
    expect(third.result.current.outDirIsAuto).toBe(false);
    expect(third.result.current.promptMode).toBe("replace");
    expect(third.result.current.rows.map((r) => [r.image, r.prompt])).toEqual([
      ["a.png", "a dog"],
      ["b.png", "a cat"],
    ]);
  });

  it("リマウントしても走行中バッチのフォルダ・行・扱い・状態へ再接続する", async () => {
    const fs = imgFolder([png("a.png"), png("b.png")]);
    const bridge = createMockBridge({ delayMs: 0, fs, runningPollCount: 3, pickFolderPath: IMG_DIR });
    const first = renderForm(bridge);
    await scanned(first.result);

    act(() => first.result.current.setPromptMode("replace"));
    act(() => first.result.current.start());
    expect(first.result.current.runnerState).toBe("running");

    first.unmount();
    const second = renderForm(bridge);

    expect(second.result.current.runnerState).toBe("running");
    expect(second.result.current.imgDir).toBe(IMG_DIR);
    expect(second.result.current.outDir).toBe(AUTO_OUT_DIR);
    expect(second.result.current.outDirIsAuto).toBe(true);
    expect(second.result.current.promptMode).toBe("replace");
    expect(second.result.current.rows).toHaveLength(2);

    await waitFor(() => {
      expect(second.result.current.runnerState).toBe("idle");
    }, { timeout: 8_000 });

    // 復元した出力先は自動のままなので、画像フォルダを替えると追随する。
    await act(() => second.result.current.setImgDir("D:\\other"));
    expect(second.result.current.outDir).toBe("D:\\other_i2vlong_out");
  }, 15_000);
});
