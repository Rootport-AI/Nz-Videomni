import { act, renderHook, waitFor } from "@testing-library/react";
import { createElement } from "react";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, it } from "vitest";
import type { ApiClient } from "../../api/client";
import type { GenerateChainRequest, LoraEntry, TransformerRole } from "../../api/types";
import { createMockBridge, createMockFs } from "../../bridge/mockBridge";
import type { MockBridgeOptions, MockFsFileEntry } from "../../bridge/mockBridge";
import type { BridgeMethod, NativeBridge, ParamsOf, ResultOf } from "../../bridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import {
  RUN_LOCK_OWNER_BATCH_A2V,
  __resetRunLockForTests,
  acquireRunLock,
  releaseRunLock,
} from "../../shell/runLock";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import type { ReferenceRules } from "../single/referenceRules";
import { __resetV2vRefLongRuntimeForTests } from "./runtime";
import { __resetV2vRefLongStoreForTests } from "./store";
import type { V2vRefLongChainSource } from "./types";
import { useV2vRefLongForm } from "./useV2vRefLongForm";
import type { UseV2vRefLongFormDeps } from "./useV2vRefLongForm";

const RULES: ReferenceRules = {
  maxImages: 9,
  maxVideos: 3,
  maxAudios: 3,
  maxTotal: 12,
  videoTotalSec: 15,
  audioTotalSec: 15,
  clipMinSec: 1,
};

const VIDS = "C:\\work\\vids";
const PICS = "C:\\work\\pics";
const MIX = "C:\\work\\mix";
const SHORT = "C:\\work\\short";

function entry(name: string, durationSec?: number): MockFsFileEntry {
  return { name, sizeBytes: 1000, mtimeMs: 0, ...(durationSec !== undefined ? { durationSec } : {}) };
}

/** 2 opening videos, 3 pictures; a start source folder with a video and an image; one with a 2 s video. */
function folders() {
  return createMockFs({
    folders: {
      [VIDS]: [entry("b.mp4", 5), entry("a.mp4", 5)],
      [PICS]: [entry("1.png"), entry("2.png"), entry("3.png")],
      [MIX]: [entry("b.png"), entry("a.mp4", 5)],
      [SHORT]: [entry("a.mp4", 2)],
    },
  });
}

interface ChainOpts {
  clips?: number;
  prompt?: string;
  hasSourceAudio?: boolean;
  loras?: { name: string; strength: number }[];
  /** Default `true`, as the Chain form on MiniMax H3. */
  omitStartImageStrength?: boolean;
  /** Every clip's length (default 49). */
  clipFrames?: number;
  /** The clips' overlap and the carried-over frames (default 22 each). */
  overlap?: number;
  context?: number;
}

function makeChain(opts: ChainOpts = {}): V2vRefLongChainSource {
  const count = opts.clips ?? 2;
  const clips = Array.from({ length: count }, () => ({ prompt: "", numFrames: opts.clipFrames ?? 49 }));
  const overlap = opts.overlap ?? 22;
  const buildRequest = (): GenerateChainRequest => ({
    prompt: opts.prompt ?? "a cat",
    width: 768,
    height: 512,
    frame_rate: 24,
    seed: -1,
    overlap_pixel_frames: overlap,
    clips: clips.map((c) => ({ num_frames: c.numFrames })),
    ...(opts.loras ? { loras: opts.loras } : {}),
  });
  return {
    buildRequest,
    clips,
    minFramesForOverlap: overlap + 17,
    fixedOverlapFrames: overlap,
    contextFrames: opts.context ?? 22,
    clipFrameLimits: { min: 22, step: 17 },
    common: { frameRate: 24 },
    hasSourceAudio: opts.hasSourceAudio ?? false,
    validityReasons: [],
    omitStartImageStrength: opts.omitStartImageStrength ?? true,
  };
}

function lorasClient(names: string[]): ApiClient {
  const loras: LoraEntry[] = names.map((name) => ({ name, kind: "style", has_thumbnail: false, exists: true, source: "scan" }));
  return { getLoras: async () => ({ loras }) } as unknown as ApiClient;
}

interface Call {
  method: string;
  params: Record<string, unknown>;
}

async function makeBridge(options: MockBridgeOptions = {}): Promise<{ bridge: NativeBridge; calls: Call[] }> {
  const base = createMockBridge({ delayMs: 0, runningPollCount: 1, fs: folders(), ...options });
  // The fixture server takes `references` only with H3 loaded.
  await base.request("backend.request", { method: "POST", path: "/api/v1/pipeline/load", body: { base_model: "MiniMaxH3" } });
  const calls: Call[] = [];
  const bridge: NativeBridge = {
    request<M extends BridgeMethod>(method: M, params: ParamsOf<M>): Promise<ResultOf<M>> {
      calls.push({ method, params: params as unknown as Record<string, unknown> });
      return base.request(method, params);
    },
    requestWithFiles: (method, params, files) => base.requestWithFiles(method, params, files),
    on: (event, handler) => base.on(event, handler),
  };
  return { bridge, calls };
}

interface Props {
  chain: V2vRefLongChainSource;
  role: TransformerRole | null;
  serverBusy: boolean;
}

function wrapper({ children }: { children: ReactNode }) {
  return createElement(LanguageProvider, null, children);
}

function render(bridge: NativeBridge, initial: Partial<Props> = {}, apiClient: ApiClient = lorasClient([])) {
  const initialProps: Props = { chain: makeChain(), role: "ref2va", serverBusy: false, ...initial };
  return renderHook(
    (props: Props) => {
      const deps: UseV2vRefLongFormDeps = {
        config: FALLBACK_APP_CONFIG,
        chain: props.chain,
        rules: RULES,
        role: props.role,
        serverBusy: props.serverBusy,
        nativeBridge: bridge,
        apiClient,
        pollIntervalMs: 2,
        jobBusyBackoffMs: 2,
      };
      return useV2vRefLongForm(deps);
    },
    { initialProps, wrapper },
  );
}

type Rendered = ReturnType<typeof render>;

/** Opening videos and Picture 1 of clip 1, then a scan. */
async function scanned(r: Rendered, opts: { videos?: boolean; pictures?: boolean } = {}) {
  act(() => {
    if (opts.videos ?? true) r.result.current.setVideoDir(VIDS);
    if (opts.pictures ?? true) r.result.current.setFieldPath(0, 1, PICS);
  });
  await act(async () => {
    await r.result.current.scan();
  });
}

function chainPosts(calls: Call[]): GenerateChainRequest[] {
  return calls
    .filter((c) => c.method === "backend.request" && c.params.method === "POST" && c.params.path === "/api/v1/generate/chain")
    .map((c) => c.params.body as GenerateChainRequest);
}

beforeEach(() => {
  __resetV2vRefLongRuntimeForTests();
  __resetRunLockForTests();
  __resetV2vRefLongStoreForTests();
});

describe("useV2vRefLongForm", () => {
  it("a mixed start source folder: rows in name order, sourceKind by file; Start sends a v2v and an i2v request", async () => {
    const { bridge, calls } = await makeBridge();
    const r = render(bridge);
    act(() => r.result.current.setVideoDir(MIX));
    await act(async () => {
      await r.result.current.scan();
    });
    expect(r.result.current.baseField).toEqual({ type: "source" });
    expect(r.result.current.rowViews.map((v) => [v.baseFileName, v.sourceKind])).toEqual([
      ["a.mp4", "video"],
      ["b.png", "image"],
    ]);
    expect(r.result.current.rowViews.map((v) => v.blockReasons)).toEqual([[], []]);
    expect(r.result.current.canStart).toBe(true);

    act(() => r.result.current.start());
    await waitFor(() => expect(r.result.current.state.run.state).toBe("idle"), { timeout: 5_000 });
    expect(r.result.current.state.rows.map((row) => row.stat)).toEqual(["Done", "Done"]);
    const uploads = calls.filter((c) => c.method === "backend.uploadFile").map((c) => [c.params.kind, c.params.filePath]);
    expect(uploads).toEqual([
      ["video", `${MIX}\\a.mp4`],
      ["image", `${MIX}\\b.png`],
    ]);
    const [v2v, i2v] = chainPosts(calls);
    expect(v2v?.source_video?.context_frames).toBe(22);
    expect(v2v?.clips[0]).not.toHaveProperty("conditioning_images");
    expect(i2v).not.toHaveProperty("source_video");
    // The Chain form's omitStartImageStrength (MiniMax H3): no strength key.
    expect(i2v?.clips[0]?.conditioning_images).toEqual([{ image_id: expect.any(String), frame_idx: 0 }]);
  });

  it("the carried-over frames rule a video row's checks and its context_frames, the overlap the shared floors and its own field", async () => {
    const { bridge, calls } = await makeBridge();
    const r = render(bridge, { chain: makeChain({ clipFrames: 56, overlap: 39, context: 56 }) });
    act(() => r.result.current.setVideoDir(MIX));
    await act(async () => {
      await r.result.current.scan();
    });
    // The video row's clip 1 needs 56 + 17; the image row keeps the shared floor (39).
    expect(r.result.current.rowViews.map((v) => v.blockReasons)).toEqual([[{ code: "clip0TooShort", minFrames: 73 }], []]);
    expect([r.result.current.firstClipMinFrames, r.result.current.minFramesForOverlap]).toEqual([39, 56]);
    expect(r.result.current.blockReasons).toEqual([]);

    r.rerender({ chain: makeChain({ clipFrames: 73, overlap: 5, context: 56 }), role: "ref2va", serverBusy: false });
    expect(r.result.current.firstClipMinFrames).toBe(22);
    expect(r.result.current.rowViews.map((v) => v.blockReasons)).toEqual([[], []]);
    act(() => r.result.current.start());
    await waitFor(() => expect(r.result.current.state.run.state).toBe("idle"), { timeout: 5_000 });
    const posts = chainPosts(calls);
    expect(posts.map((body) => body.overlap_pixel_frames)).toEqual([5, 5]);
    expect(posts[0]?.source_video?.context_frames).toBe(56);

    // 2 s = 48 frames: shorter than the 56 carried over.
    act(() => r.result.current.setVideoDir(SHORT));
    await act(async () => {
      await r.result.current.scan();
    });
    expect(r.result.current.rowViews[0]?.blockReasons).toEqual([{ code: "sourceTooShort", frames: 56 }]);
  });

  it("a scan failure lands in scanError", async () => {
    const { bridge } = await makeBridge();
    const failing: NativeBridge = {
      ...bridge,
      request: (method, params) =>
        method === "fs.listFiles" ? Promise.reject(new Error("disk gone")) : bridge.request(method, params),
    };
    const r = render(failing);
    act(() => r.result.current.setVideoDir(VIDS));
    await act(async () => {
      await r.result.current.scan();
    });
    expect(r.result.current.state.scanError).toBe("disk gone");
    expect(r.result.current.state.scanning).toBe(false);
  });

  it("blocks on long audio, an unknown LoRA, a busy server and another batch's lock", async () => {
    const { bridge } = await makeBridge();
    const r = render(bridge, { chain: makeChain({ hasSourceAudio: true, loras: [{ name: "nope", strength: 1 }] }), serverBusy: true });
    await scanned(r);
    await waitFor(() => expect(r.result.current.blockReasons).toContain("unknownLoraTag"));
    expect(r.result.current.blockReasons).toEqual(
      expect.arrayContaining(["sourceAudioAttached", "unknownLoraTag", "jobActive"]),
    );
    expect(r.result.current.blockReasons).not.toContain("lockedByOther");

    let token: ReturnType<typeof acquireRunLock> = null;
    act(() => {
      token = acquireRunLock(RUN_LOCK_OWNER_BATCH_A2V);
    });
    expect(r.result.current.blockReasons).toContain("lockedByOther");
    act(() => {
      releaseRunLock(token);
    });
    expect(r.result.current.blockReasons).not.toContain("lockedByOther");
  });

  it("while running, the clip count stays the one frozen at Start and inputs are locked", async () => {
    const { bridge } = await makeBridge();
    const r = render(bridge);
    await scanned(r);
    expect(r.result.current.inputsLocked).toBe(false);

    act(() => r.result.current.start());
    expect(r.result.current.state.run.state).toBe("running");
    expect(r.result.current.inputsLocked).toBe(true);
    expect(r.result.current.canScan).toBe(false);
    expect(r.result.current.canStart).toBe(false);
    r.rerender({ chain: makeChain({ clips: 3 }), role: "ref2va", serverBusy: false });
    expect(r.result.current.clipCount).toBe(2);

    await waitFor(() => expect(r.result.current.state.run.state).toBe("idle"), { timeout: 5_000 });
    expect(r.result.current.clipCount).toBe(3);
    expect(r.result.current.inputsLocked).toBe(false);
    expect(r.result.current.summary).toEqual({ done: 3, total: 3 });
  });

  it("does not hand 🚫 rows to the run", async () => {
    const { bridge, calls } = await makeBridge();
    // One clip: the row without an opening video is 🚫.
    const r = render(bridge, { chain: makeChain({ clips: 1 }) });
    await scanned(r);
    expect(r.result.current.rowViews.map((v) => v.blockReasons.map((b) => b.code))).toEqual([[], [], ["noSourceSingleClip"]]);

    act(() => r.result.current.start());
    await waitFor(() => expect(r.result.current.state.run.state).toBe("idle"), { timeout: 5_000 });
    expect(chainPosts(calls)).toHaveLength(2);
    expect(r.result.current.state.rows.map((row) => row.stat)).toEqual(["Done", "Done", "Waiting"]);
    const [first] = chainPosts(calls);
    expect(first?.source_video?.context_frames).toBe(22);
    expect(first?.clips[0]?.references).toEqual([{ kind: "picture", id: expect.any(String), slot: 1 }]);
  });

  it("attachClipFile measures the file and uploads nothing", async () => {
    const { bridge, calls } = await makeBridge({ probeMediaInfoDurationSec: 7 });
    const r = render(bridge);
    await scanned(r);
    await act(async () => {
      await r.result.current.attachClipFile(0, 1, "video", 2, "C:\\hand\\x.mp4", "x.mp4");
    });
    expect(calls.some((c) => c.method === "backend.uploadFile")).toBe(false);
    const card = r.result.current.effectiveClipOf(0, 1)?.refs.slots.video[1];
    expect(card).toMatchObject({ status: "ready", filePath: "C:\\hand\\x.mp4", fileName: "x.mp4", durationSec: 7, id: null });

    act(() => r.result.current.clearClipSlot(0, 1, "video", 2));
    expect(r.result.current.effectiveClipOf(0, 1)?.refs.slots.video[1]?.status).toBe("empty");
  });

  it("an older attach that resolves after a newer one is dropped", async () => {
    const { bridge } = await makeBridge();
    let releaseFirst: () => void = () => {};
    const gate = new Promise<void>((resolve) => {
      releaseFirst = resolve;
    });
    const slow: NativeBridge = {
      ...bridge,
      request: async (method, params) => {
        if (method === "fs.probeMediaInfo" && (params as { filePath?: string }).filePath === "C:\\old.wav") await gate;
        return bridge.request(method, params);
      },
    };
    const r = render(slow);
    await scanned(r);
    let first: Promise<void> = Promise.resolve();
    act(() => {
      first = r.result.current.attachClipFile(1, 0, "audio", 1, "C:\\old.wav", "old.wav");
    });
    await act(async () => {
      await r.result.current.attachClipFile(1, 0, "audio", 1, "C:\\new.wav", "new.wav");
    });
    await act(async () => {
      releaseFirst();
      await first;
    });
    expect(r.result.current.effectiveClipOf(1, 0)?.refs.slots.audio[0]?.fileName).toBe("new.wav");
  });

  it("a run started before an unmount goes on and a remount sees it", async () => {
    const { bridge } = await makeBridge();
    const first = render(bridge);
    await scanned(first);
    act(() => first.result.current.start());
    first.unmount();

    const second = render(bridge);
    expect(second.result.current.state.run.state).not.toBe("idle");
    await waitFor(() => expect(second.result.current.state.run.state).toBe("idle"), { timeout: 5_000 });
    expect(second.result.current.summary.done).toBe(3);
  });

  it("a measure that ends after a re-scan does not reach the rebuilt rows", async () => {
    const { bridge } = await makeBridge();
    let release: () => void = () => {};
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const slow: NativeBridge = {
      ...bridge,
      request: async (method, params) => {
        if (method === "fs.probeMediaInfo" && (params as { filePath?: string }).filePath === "C:\\late.wav") await gate;
        return bridge.request(method, params);
      },
    };
    const r = render(slow);
    await scanned(r);
    let pending: Promise<void> = Promise.resolve();
    act(() => {
      pending = r.result.current.attachClipFile(1, 0, "audio", 1, "C:\\late.wav", "late.wav");
    });
    await act(async () => {
      await r.result.current.scan();
    });
    await act(async () => {
      release();
      await pending;
    });
    expect(r.result.current.state.rows[1]?.clipEdits).toEqual({});
    expect(r.result.current.effectiveClipOf(1, 0)?.refs.slots.audio[0]?.status).toBe("empty");
  });

  it("changing the shared prompt and the role mid-run does not change the rows still to send", async () => {
    const { bridge, calls } = await makeBridge();
    const r = render(bridge, { chain: makeChain({ prompt: "start prompt" }) });
    await scanned(r);
    act(() => r.result.current.start());
    r.rerender({ chain: makeChain({ prompt: "changed prompt" }), role: "fl2va", serverBusy: false });
    await waitFor(() => expect(r.result.current.state.run.state).toBe("idle"), { timeout: 5_000 });

    const posts = chainPosts(calls);
    expect(posts).toHaveLength(3);
    const [first, ...rest] = posts;
    for (const body of rest) {
      expect(body.prompt).toBe("start prompt");
      expect(body.clips[0]?.references).toEqual([{ kind: "picture", id: expect.any(String), slot: 1 }]);
      expect({ ...body, clips: undefined, source_video: undefined }).toEqual({ ...first, clips: undefined, source_video: undefined });
    }
  });
});
