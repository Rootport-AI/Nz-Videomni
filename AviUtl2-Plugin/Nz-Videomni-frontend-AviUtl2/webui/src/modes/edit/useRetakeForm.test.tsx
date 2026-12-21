import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { NativeBridge } from "../../bridge";
import { ACCELERATION_DEFAULTS } from "../../shell/accelerationSettings";
import { resolveGenerationConstraints } from "../../shell/generationConstraints";
import type { GenerationConstraints } from "../../shell/generationConstraints";
import type { AccelerationSettings } from "../../shell/accelerationSettings";
import type { NagSettings } from "../../shell/nagSettings";
import type { GenerationPrefill } from "../../timeline/generationPrefill";
import type { TimelineSelection } from "../../timeline/menuSelection";
import { resetProvisionalReservation } from "../../timeline/provisionalReservation";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import {
  RETAKE_GLUE_HEAD_FRAMES,
  clearRetakeCarryOver,
  sameRetakeSelection,
  useRetakeForm,
} from "./useRetakeForm";

/**
 * §1-17 Retake のフォーム。ここで押さえたいのは 4 点:
 *  - スナップショットは右クリック 1 回分で固定され、以後タイムラインを追わない
 *  - 窓は**保存されない**（要求値だけが状態で、8n+1 と上下限は毎回導出される）
 *  - `window_start_sec` が**アップロード後ファイルの時間軸**であること
 *    （トリムした分を引く。ここを間違えると別の場所を撮り直す）
 *  - trimFailed が必ずブロックすること
 */

const FILE = "C:\\videos\\take1.mp4";

/** 素材 20 秒・リボンは 0〜299（300 フレーム = 10.0 秒 @30fps）・再生窓は素材の
 * 2.0〜12.0 秒。つまり §1-6 のトリムが立ち、切り出し開始は 2.0 秒。 */
function makeSelection(overrides: Partial<TimelineSelection> = {}): TimelineSelection {
  return {
    hasRange: true,
    rangeStart: 60,
    rangeEnd: 209, // 150 フレーム = 5.0 秒 @30fps
    selected: [
      {
        layer: 3,
        frameStart: 0,
        frameEnd: 299,
        effectName: "動画ファイル",
        filePath: FILE,
        objectName: "take1",
        textContent: null,
        mediaWidth: 1280,
        mediaHeight: 768,
        mediaDurationSec: 20,
        hasPlaybackRange: true,
        playbackStartSec: 2,
        playbackEndSec: 12,
      },
    ],
    cursorFrame: 60,
    cursorLayer: 3,
    rate: 30,
    scale: 1,
    sampleRate: 44100,
    ...overrides,
  };
}

function makeIntent(selection: TimelineSelection = makeSelection(), intent = "retake"): GenerationPrefill {
  return { intent, targetMode: "edit", selection };
}

interface BridgeOptions {
  /** `backend.uploadFile` の応答。既定は「トリムが効いた」正常系。 */
  upload?: { status: number; body: Record<string, unknown> };
  /** `timeline.getSelection` の応答（`checkStale` 用）。 */
  fresh?: TimelineSelection;
}

function createBridge(options: BridgeOptions = {}) {
  const upload = options.upload ?? { status: 200, body: { video_id: "vid-1", trimmed: true } };
  const request = vi.fn(async (method: string): Promise<unknown> => {
    if (method === "backend.uploadFile") return upload;
    if (method === "timeline.getSelection") return options.fresh ?? makeSelection();
    throw new Error(`unexpected bridge call: ${method}`);
  });
  return { request, requestWithFiles: vi.fn(), on: vi.fn(() => () => {}) } as unknown as NativeBridge;
}

function renderForm(
  intent: GenerationPrefill | undefined,
  options: BridgeOptions = {},
  prompt = "a cat",
  acceleration?: AccelerationSettings,
) {
  const nativeBridge = createBridge(options);
  const view = renderHook(() =>
    useRetakeForm({
      prompt,
      nativeBridge,
      ...(intent ? { initialIntent: intent } : {}),
      ...(acceleration ? { acceleration } : {}),
    }),
  );
  return { ...view, nativeBridge };
}

/** アップロードが終わって video_id が入るまで待つ。 */
async function waitReady(result: { current: ReturnType<typeof useRetakeForm> }) {
  await waitFor(() => expect(result.current.source.state.status).toBe("ready"));
}

describe("useRetakeForm — スナップショット", () => {
  it("右クリックが無ければ案内状態（スナップショット無し・生成不可）", () => {
    const { result } = renderForm(undefined);
    expect(result.current.snapshot).toBeNull();
    expect(result.current.isValid).toBe(false);
  });

  it("Retake 以外の右クリックには反応しない（隣のパネル用ファイルを二重に上げない）", () => {
    const { result, nativeBridge } = renderForm(makeIntent(makeSelection(), "outpaint"));
    expect(result.current.snapshot).toBeNull();
    expect(nativeBridge.request).not.toHaveBeenCalled();
  });

  it("範囲が選ばれていない Retake も案内状態", () => {
    const { result } = renderForm(makeIntent(makeSelection({ hasRange: false })));
    expect(result.current.snapshot).toBeNull();
  });

  it("スナップショットは選択オブジェクトの素性とプロジェクト fps を持つ", () => {
    const { result } = renderForm(makeIntent());
    expect(result.current.snapshot).toMatchObject({
      layer: 3,
      frameStart: 0,
      filePath: FILE,
      fileName: "take1.mp4",
      projectFps: 30,
    });
  });

  it("マウント時に素材を 1 回だけ、トリム付きでアップロードする", async () => {
    const { result, nativeBridge } = renderForm(makeIntent());
    await waitReady(result);
    const uploads = (nativeBridge.request as ReturnType<typeof vi.fn>).mock.calls.filter(
      (call) => call[0] === "backend.uploadFile",
    );
    expect(uploads).toHaveLength(1);
    // 再生窓 2.0〜12.0 秒 -> trim_start_sec=2.000 / trim_duration_sec=10.000
    expect(uploads[0]?.[1]).toMatchObject({
      query: { trim_start_sec: "2.000", trim_duration_sec: "10.000" },
    });
  });
});

describe("useRetakeForm — 窓", () => {
  it("初期の窓は選択範囲を 8n+1 へ切り下げたもの", async () => {
    // 範囲 150 プロジェクトフレーム @30fps = 5.0 秒 -> 既定生成 24fps で 120 ->
    // 8n+1 へ切り下げて 113。
    const { result } = renderForm(makeIntent());
    expect(result.current.frameRate).toBe(24);
    expect(result.current.window?.ok).toBe(true);
    expect(result.current.windowFrames).toBe(113);
  });

  it("窓の頭は選択範囲の頭（素材秒 4.0 = 2.0 + 60/30）", () => {
    const { result } = renderForm(makeIntent());
    const window = result.current.window;
    expect(window?.ok && window.startSec).toBe(4);
    // RangeBand 座標では「使える素材の先頭（2.0 秒）から 2.0 秒」= 48 フレーム @24fps。
    expect(result.current.windowStartFrame).toBe(48);
  });

  it("RangeBand の帯の全幅は、実際に再生されている 10 秒ぶん", () => {
    const { result } = renderForm(makeIntent());
    expect(result.current.materialFrames).toBe(240); // 10.0 秒 × 24fps
  });

  it("setWindow は要求値を保存するだけで、8n+1 と上限は導出側が効かせる", () => {
    const { result } = renderForm(makeIntent());
    act(() => result.current.setWindow({ startFrame: 0, frames: 200 }));
    // 200 -> 上限 169 でクランプ
    expect(result.current.windowFrames).toBe(169);
    act(() => result.current.setWindow({ startFrame: 0, frames: 100 }));
    // 100 -> 8n+1 へ切り下げて 97
    expect(result.current.windowFrames).toBe(97);
    act(() => result.current.setWindow({ startFrame: 0, frames: 20 }));
    // 下限 73 まで伸ばす
    expect(result.current.windowFrames).toBe(73);
  });

  it("窓は保存されないので、fps を変えると同じ要求から作り直される", () => {
    const { result } = renderForm(makeIntent());
    expect(result.current.windowFrames).toBe(113);
    act(() => result.current.setFrameRate(30));
    // 同じ 5.0 秒の要求が 30fps では 150 -> 8n+1 で 145。
    expect(result.current.windowFrames).toBe(145);
  });

  it("窓の上下限は config から読む", () => {
    const { result } = renderForm(makeIntent());
    expect(result.current.minWindowFrames).toBe(73);
    expect(result.current.maxWindowFrames).toBe(169);
  });

  // §1-17 ⑤: 窓は stage-2 のタイル1枚で精錬されるので、タイルが短くなれば
  // 撮り直せる最長区間も縮む（8·vTile − 7 = 8·19 − 7 = 145）。
  it("Stage-2 が潜在19フレームなら窓の上限は 145 へ縮む", () => {
    const { result } = renderForm(makeIntent());
    act(() => result.current.setStage2Window("high_resolution"));
    expect(result.current.maxWindowFrames).toBe(145);
  });

  it("上限を超えている窓は、Stage-2 を切り替えた時点で新しい上限へ詰め直される", () => {
    const { result } = renderForm(makeIntent());
    act(() => result.current.setWindow({ startFrame: 0, frames: 200 }));
    expect(result.current.windowFrames).toBe(169);
    act(() => result.current.setStage2Window("high_resolution"));
    expect(result.current.windowFrames).toBe(145);
    // 戻せば元の上限まで復帰する（要求値は保存されているので、切り替えで
    // ユーザーの指定が失われることはない）。
    act(() => result.current.setStage2Window("standard"));
    expect(result.current.windowFrames).toBe(169);
  });

  // §3-165: 窓の梯子（w25…w61）も同じ式。w61 = 8·61 − 7 = 481。
  it("Stage-2 が w61 なら窓の上限は 481", () => {
    const { result } = renderForm(makeIntent());
    act(() => result.current.setStage2Window("w61"));
    expect(result.current.maxWindowFrames).toBe(481);
  });

  // §3-165 の回帰: 以前は配信値 `retake_window_max_frames`（standard の値 169）
  // との `min` を取っていたので、窓を広げても 169 で頭打ちになっていた。
  it("配信値 retake_window_max_frames が 169 のままでも、w61 なら上限は 481", () => {
    const config = {
      ...FALLBACK_APP_CONFIG,
      limits: { ...FALLBACK_APP_CONFIG.limits, retake_window_max_frames: 169 },
    };
    const nativeBridge = createBridge();
    const { result } = renderHook(() => useRetakeForm({ config, nativeBridge, initialIntent: makeIntent() }));
    expect(result.current.maxWindowFrames).toBe(169);
    act(() => result.current.setStage2Window("w61"));
    expect(result.current.maxWindowFrames).toBe(481);
  });

  // §3-165: ドロップダウンのラベルは Chain と同じ式・同じ配信予算。
  it("stage2WindowLabel はエンジンの配信予算と表示名で目安解像度を出す", () => {
    const nativeBridge = createBridge();
    const template = "{frames}f（{engine} {width}×{height}）";
    const unknown = renderHook(() =>
      useRetakeForm({ nativeBridge, initialIntent: makeIntent(), engineLabel: "LTX 2.3" }),
    );
    expect(unknown.result.current.stage2WindowLabel("w46", template)).toBe("46f（LTX 2.3 1216×704）");
    // §1-31: 行は重みの種別で引く（LTX 2.5 4bit の連結 46,376）。
    const ltx25 = renderHook(() =>
      useRetakeForm({
        nativeBridge,
        initialIntent: makeIntent(),
        engineFamily: "ltx25",
        weightClass: "4bit",
        engineLabel: "LTX 2.5",
      }),
    );
    expect(ltx25.result.current.stage2WindowLabel("w46", template)).toBe("46f（LTX 2.5 1344×768）");
    expect(ltx25.result.current.stage2WindowLabel("w61", template)).toBe("61f（LTX 2.5 1152×640）");
    // 種別が不明なら行に当たらず、配信のスカラー予算（40,000）へ退避する。
    const unknownClass = renderHook(() =>
      useRetakeForm({ nativeBridge, initialIntent: makeIntent(), engineFamily: "ltx25", engineLabel: "LTX 2.5" }),
    );
    expect(unknownClass.result.current.stage2WindowLabel("w46", template)).toBe("46f（LTX 2.5 1216×704）");
  });

  // §1-19 (2026-08-11): 型レベルの露出防止ガード。バックエンドは
  // `stage2_window` に `"full_length"`（61/61・1 クリップ＋音声専用）を持つが、
  // Retake との併用はサーバが 422 で弾く。だから `Stage2Window`
  // （`shell/tokenBudget.ts`）には意図的に含めない（§3-165 で増えた `w61` は
  // 別物の普通の窓）— 万一そこへ `"full_length"` が混ざれば、下の
  // `@ts-expect-error` が「未使用」になって typecheck が落ちる。
  it("setStage2Window は 'full_length' を型として受理しない（§1-19の露出防止）", () => {
    const { result } = renderForm(makeIntent());
    // 型チェックのためだけの参照 —— 実際には呼ばない（"full_length" は
    // `STAGE2_WINDOW_PRESETS` に存在しないキーなので、実行すればフックが
    // クラッシュする。ここで確かめたいのは型が弾くことだけ）。
    const rejectedByTypeSystem = () => {
      // @ts-expect-error "full_length"はUIで選べる窓ではない（§1-19）
      result.current.setStage2Window("full_length");
    };
    expect(typeof rejectedByTypeSystem).toBe("function");
  });

  it("のりしろは実測の既定（25/24）を表示用に持つ", () => {
    const { result } = renderForm(makeIntent());
    expect(result.current.glueHeadFrames).toBe(RETAKE_GLUE_HEAD_FRAMES);
    expect(result.current.glueHeadFrames).toBe(25);
    expect(result.current.glueTailFrames).toBe(24);
  });
});

describe("useRetakeForm — ゲート", () => {
  it("読み込みが終われば生成できる", async () => {
    const { result } = renderForm(makeIntent());
    expect(result.current.validityReasons).toContain("sourceUploading");
    await waitReady(result);
    expect(result.current.validityReasons).toEqual([]);
    expect(result.current.isValid).toBe(true);
  });

  it("trimFailed は必ず弾く（別の場所を撮り直す事故の防止）", async () => {
    const { result } = renderForm(makeIntent(), {
      // トリムを頼んだのに `trimmed` が返ってこない = 全長が上がっている。
      upload: { status: 200, body: { video_id: "vid-1" } },
    });
    await waitReady(result);
    expect(result.current.source.state.trimFailed).toBe(true);
    expect(result.current.validityReasons).toContain("sourceTrimFailed");
    expect(result.current.isValid).toBe(false);
  });

  it("写像できない範囲は rangeUnusable", async () => {
    // ループ再生 = タイムライン時間と素材時間が 1:1 でない。
    const selection = makeSelection();
    const item = { ...selection.selected[0]!, loopPlay: true };
    const { result } = renderForm(makeIntent({ ...selection, selected: [item] }));
    await waitReady(result);
    expect(result.current.validityReasons).toContain("rangeUnusable");
  });

  it("素材が最短の窓より短ければ outOfMaterial", async () => {
    // 再生窓 2.0〜4.0 秒 = 2.0 秒しかない（最短窓 73f @24fps = 3.04 秒）。
    const selection = makeSelection({ rangeStart: 0, rangeEnd: 59 });
    const item = { ...selection.selected[0]!, frameEnd: 59, playbackEndSec: 4 };
    const { result } = renderForm(makeIntent({ ...selection, selected: [item] }));
    await waitReady(result);
    expect(result.current.validityReasons).toContain("outOfMaterial");
    expect(result.current.isValid).toBe(false);
  });

  // 台帳 §3-280: LTX はプロンプト空欄でも生成できる（MiniMax H3 は必須）。
  it("LTX はプロンプトが空でも生成できる", async () => {
    const { result } = renderForm(makeIntent(), {}, "");
    await waitReady(result);
    expect(result.current.validityReasons).toEqual([]);
    expect(result.current.isValid).toBe(true);
    expect(result.current.buildRequest().prompt).toBe("");
  });
});

// 台帳§3-71/§3-72 (2026-09-02): fps 欄は整数だけを持つ。丸めの規則そのものは
// `paramUtils.test.ts` の `snapFrameRate`。ここで押さえるのは「Retake の setter
// がそこへ繋がっている」ことと、以前は素の setState だったせいで 0 や負値が
// 入り込めた穴が塞がっていること。
describe("useRetakeForm — フレームレート（整数のみ）", () => {
  it("小数は四捨五入され、上下限でクランプされる", () => {
    const { result } = renderForm(makeIntent());
    act(() => result.current.setFrameRate(29.97));
    expect(result.current.frameRate).toBe(30);
    act(() => result.current.setFrameRate(23.976));
    expect(result.current.frameRate).toBe(24);
    act(() => result.current.setFrameRate(120));
    expect(result.current.frameRate).toBe(60);
  });

  it("0・負値・NaN は 1fps へ（窓計算は frameRate > 0 を前提にしている）", () => {
    const { result } = renderForm(makeIntent());
    act(() => result.current.setFrameRate(0));
    expect(result.current.frameRate).toBe(1);
    act(() => result.current.setFrameRate(-30));
    expect(result.current.frameRate).toBe(1);
    act(() => result.current.setFrameRate(Number.NaN));
    expect(result.current.frameRate).toBe(1);
  });

  it("❌（clearAll）で既定へ戻すときも setter を通る（素通しの別名を作らないこと）", () => {
    const { result } = renderForm(makeIntent());
    act(() => result.current.setFrameRate(50));
    expect(result.current.frameRate).toBe(50);
    act(() => result.current.clearAll());
    // 既定は 24（整数）なので値そのものは変わらないが、ここが素の setState に
    // 戻ると非整数 config で丸めが効かなくなる。
    expect(result.current.frameRate).toBe(24);
  });
});

describe("useRetakeForm — 解像度（④ 幅・高さの編集）", () => {
  it("初期値は素材の実寸ベースで、ユーザーが触るまで導出値に追随する", () => {
    const { result } = renderForm(makeIntent());
    expect(result.current.width).toBe(1280);
    expect(result.current.height).toBe(768);
  });

  it("setWidth/setHeight は snap=true で 64 の倍数へ丸め、snap=false は素通し", () => {
    const { result } = renderForm(makeIntent());
    act(() => result.current.setWidth(1000));
    expect(result.current.width).toBe(1024); // 1000 -> 最寄りの 64 の倍数
    act(() => result.current.setHeight(700, false));
    expect(result.current.height).toBe(700); // 手打ちはそのまま
    expect(result.current.validityReasons).toContain("dimensionsOffGrid");
    expect(result.current.isValid).toBe(false);
    act(() => result.current.setHeight(704));
    expect(result.current.validityReasons).not.toContain("dimensionsOffGrid");
  });

  it("buildRequest は実効値（override があればそれ）を送る", async () => {
    const { result } = renderForm(makeIntent());
    await waitReady(result);
    expect(result.current.buildRequest()).toMatchObject({ width: 1280, height: 768 });
    act(() => result.current.setWidth(1024));
    expect(result.current.buildRequest()).toMatchObject({ width: 1024, height: 768 });
  });

  it("素材の実寸が不明（0）なら設定の既定へ落ちる", () => {
    const selection = makeSelection();
    const item = { ...selection.selected[0]!, mediaWidth: 0, mediaHeight: 0 };
    const { result } = renderForm(makeIntent({ ...selection, selected: [item] }));
    expect(result.current.snapshot).toMatchObject({ mediaWidth: 0, mediaHeight: 0 });
    expect(result.current.width).toBeGreaterThan(0);
    expect(result.current.height).toBeGreaterThan(0);
  });
});

describe("useRetakeForm — buildRequest", () => {
  it("契約どおりの body を作る", async () => {
    const { result } = renderForm(makeIntent());
    await waitReady(result);
    act(() => result.current.setSeed(1234));
    const body = result.current.buildRequest();

    expect(body).toMatchObject({
      prompt: "a cat",
      width: 1280,
      height: 768,
      frame_rate: 24,
      seed: 1234,
      overlap_frames: 3,
      overlap_strength: 0.5,
      // 窓長の単一ソースは clips[0].num_frames。
      clips: [{ num_frames: 113 }],
      retake: { video_id: "vid-1", regenerate_audio: true },
    });
    // 糊代も stage2_window も送らない（サーバ既定に追随させる）。
    expect(body.retake).not.toHaveProperty("head_px");
    expect(body.retake).not.toHaveProperty("tail_px");
    expect(body).not.toHaveProperty("stage2_window");
    expect(body).not.toHaveProperty("source_video");
    // `chunked_upsample` も載せない（窓 ≤ 169f は一括で足りる）。
    expect(body).not.toHaveProperty("chunked_upsample");
  });

  it("stage2_window は既定（standard）では省き、潜在19フレームのときだけ載せる", async () => {
    const { result } = renderForm(makeIntent());
    await waitReady(result);
    expect(result.current.buildRequest()).not.toHaveProperty("stage2_window");
    act(() => result.current.setStage2Window("high_resolution"));
    expect(result.current.buildRequest()).toMatchObject({ stage2_window: "high_resolution" });
    act(() => result.current.setStage2Window("standard"));
    expect(result.current.buildRequest()).not.toHaveProperty("stage2_window");
  });

  it("window_start_sec はトリム後ファイルの時間軸（素材秒 − 切り出し開始秒）", async () => {
    const { result } = renderForm(makeIntent());
    await waitReady(result);
    // 素材秒 4.0、切り出し開始 2.0 -> アップロードしたファイルの中では 2.0 秒。
    expect(result.current.buildRequest().retake?.window_start_sec).toBe(2);
  });

  it("トリムが立たない素材では素材秒がそのまま window_start_sec になる", async () => {
    // リボンが素材全長を占め、再生開始 0 の素直なケース。
    const selection = makeSelection({ rangeStart: 60, rangeEnd: 209 });
    const item = {
      ...selection.selected[0]!,
      mediaDurationSec: 10,
      playbackStartSec: 0,
      playbackEndSec: 10,
      frameEnd: 299, // 300 フレーム @30fps = 10.0 秒 = 全長
    };
    const { result } = renderForm(makeIntent({ ...selection, selected: [item] }), {
      upload: { status: 200, body: { video_id: "vid-2" } },
    });
    await waitReady(result);
    expect(result.current.source.state.trimFailed).toBe(false); // トリクエリを送っていない
    expect(result.current.buildRequest().retake?.window_start_sec).toBe(2); // 60/30
  });

  it("音声トグルが regenerate_audio に載る（既定は映像と音声）", async () => {
    const { result } = renderForm(makeIntent());
    await waitReady(result);
    expect(result.current.regenerateAudio).toBe(true);
    act(() => result.current.setRegenerateAudio(false));
    expect(result.current.buildRequest().retake?.regenerate_audio).toBe(false);
  });

  // バックエンドの `Docs/PENDING_TASKS_CLOSED.md` §3-62-02: 以前は「タグを外して
  // `loras` は送らない」契約だったが、バックエンドは
  // Retake（1 クリップのチェーンジョブ）でも `loras` を素通しで受けるため、
  // Create/Chain と同じ扱いへ揃えた。
  it("プロンプトの LoRA タグは指示文から外し、loras[] として送る（Create/Chain と同じ扱い）", async () => {
    const { result } = renderForm(makeIntent(), {}, "a cat <lora:Pixar_Toon:0.8>");
    await waitReady(result);
    const body = result.current.buildRequest();
    expect(body.prompt).toBe("a cat");
    expect(body.loras).toEqual([{ name: "Pixar_Toon", strength: 0.8 }]);
  });

  it("タグが無ければ loras キー自体を載せない", async () => {
    // `renderForm` の既定プロンプト "a cat" にはタグが無い。
    const { result } = renderForm(makeIntent());
    await waitReady(result);
    const body = result.current.buildRequest();
    expect(body.prompt).toBe("a cat");
    expect(body).not.toHaveProperty("loras");
  });

  // 制御系（IC-LoRA）を手打ちされてもクライアントは止めない。Retake には制御系の
  // 選択パネルが無く、参照動画も付けられないので、この組み合わせはバックエンドの
  // 既存 422（`LORA_REQUIRES_REFERENCE`）が断る。ここにだけ別のゲートを増やさない
  // ことがこの pin の主旨。
  it("制御系 LoRA の名前を手打ちしてもクライアント側では止めず、そのまま loras[] に載せる", async () => {
    const { result } = renderForm(makeIntent(), {}, "a cat <lora:in-outpainting:1.0>");
    await waitReady(result);
    const body = result.current.buildRequest();
    expect(body.prompt).toBe("a cat");
    expect(body.loras).toEqual([{ name: "in-outpainting", strength: 1 }]);
    expect(result.current.isValid).toBe(true);
  });

  // §1-27 (2026-09-05): Retake was missing Settings' acceleration wire —
  // `deps.acceleration` now reaches `buildRequest` through the single
  // `accelerationRequestFields` contract (mirrors `chainUtils.test.ts`'s own
  // acceleration block).
  describe("Acceleration (deps.acceleration)", () => {
    it("omitted / all-defaults: buildRequest is byte-identical (key order included)", async () => {
      const baseline = renderForm(makeIntent());
      await waitReady(baseline.result);
      const baselineBody = baseline.result.current.buildRequest();

      const { result } = renderForm(makeIntent(), {}, "a cat", ACCELERATION_DEFAULTS);
      await waitReady(result);
      expect(JSON.stringify(result.current.buildRequest())).toBe(JSON.stringify(baselineBody));
    });

    it("attentionBackend: sage — exactly one key more (attention_backend)", async () => {
      const baseline = renderForm(makeIntent());
      await waitReady(baseline.result);
      const baselineKeys = Object.keys(baseline.result.current.buildRequest());

      const { result } = renderForm(makeIntent(), {}, "a cat", {
        ...ACCELERATION_DEFAULTS,
        attentionBackend: "sage",
      });
      await waitReady(result);
      const body = result.current.buildRequest();
      expect(body.attention_backend).toBe("sage");
      expect(Object.keys(body).sort()).toEqual([...baselineKeys, "attention_backend"].sort());
    });

    // §1-27 レビュー: `keepResident:true` 単独例は入れない —— `keep_resident`
    // が載るかは prefetch 実効 on が前提（`keepResidentEffective`）で、単独の
    // トグルとして読むと誤解を招く。独立鍵の代表として fusedGgufDequantKernel
    // を使う。
    it("fusedGgufDequantKernel: false — exactly one key more (fused_gguf_dequant_kernel)", async () => {
      const baseline = renderForm(makeIntent());
      await waitReady(baseline.result);
      const baselineKeys = Object.keys(baseline.result.current.buildRequest());

      const { result } = renderForm(makeIntent(), {}, "a cat", {
        ...ACCELERATION_DEFAULTS,
        fusedGgufDequantKernel: false,
      });
      await waitReady(result);
      const body = result.current.buildRequest();
      expect(body.fused_gguf_dequant_kernel).toBe(false);
      expect(Object.keys(body).sort()).toEqual([...baselineKeys, "fused_gguf_dequant_kernel"].sort());
    });
  });
});

// 台帳 §3-317: 共有のネガティブプロンプト（`deps.nag`）が Create/Chain と同じ
// `nagRequestFields`／`isNagNegativeEmpty` を通って Retake にも効く。
describe("useRetakeForm — ネガティブプロンプト（deps.nag）", () => {
  const NAG_KEYS = [
    "negative_prompt",
    "nag_enabled",
    "nag_scale",
    "nag_tau",
    "nag_alpha",
    "neg_method",
    "vsf_scale",
  ] as const;
  /** 既定とは違う値にしてあるので、載った値が `nag` から来たことまで分かる。 */
  const ENABLED_NAG: NagSettings = {
    text: "blurry, watermark",
    enabled: true,
    scale: 9,
    tau: 3,
    alpha: 0.5,
    method: "vsf",
    vsfScale: 2.5,
  };

  function renderWithNag(nag: NagSettings | undefined) {
    const nativeBridge = createBridge();
    return renderHook(
      (props: { nag: NagSettings | undefined }) =>
        useRetakeForm({
          prompt: "a cat",
          nativeBridge,
          initialIntent: makeIntent(),
          ...(props.nag ? { nag: props.nag } : {}),
        }),
      { initialProps: { nag } },
    );
  }

  it("有効で本文があれば、7 つの鍵が値どおり親の階層に載る（入れ子の retake には入らない）", async () => {
    const { result } = renderWithNag(ENABLED_NAG);
    await waitReady(result);
    expect(result.current.validityReasons).not.toContain("nagNegativeEmpty");
    expect(result.current.isValid).toBe(true);
    const body = result.current.buildRequest();
    expect(body).toMatchObject({
      negative_prompt: "blurry, watermark",
      nag_enabled: true,
      nag_scale: 9,
      nag_tau: 3,
      nag_alpha: 0.5,
      neg_method: "vsf",
      vsf_scale: 2.5,
    });
    for (const key of NAG_KEYS) expect(body.retake).not.toHaveProperty(key);
  });

  it("未指定・無効なら 7 つの鍵は 1 つも載らず、無効の要求は未指定と同じ形", async () => {
    const { result, rerender } = renderWithNag(undefined);
    await waitReady(result);
    const omitted = result.current.buildRequest();
    for (const key of NAG_KEYS) expect(omitted).not.toHaveProperty(key);

    rerender({ nag: { ...ENABLED_NAG, enabled: false } });
    expect(JSON.stringify(result.current.buildRequest())).toBe(JSON.stringify(omitted));
    expect(result.current.isValid).toBe(true);
  });

  it("有効で本文が空白だけなら nagNegativeEmpty で止める", async () => {
    const { result } = renderWithNag({ ...ENABLED_NAG, text: "   " });
    await waitReady(result);
    expect(result.current.validityReasons).toEqual(["nagNegativeEmpty"]);
    expect(result.current.isValid).toBe(false);
  });
});

describe("useRetakeForm — placement（予約の打ち直し先）", () => {
  it("確定した窓をプロジェクトフレームへ戻した位置を返す", () => {
    const { result } = renderForm(makeIntent());
    // 窓の頭 = 素材 4.0 秒 = リボン頭から 2.0 秒 = プロジェクト 60 フレーム。
    // 窓長 113f @24fps = 4.7083 秒 -> @30fps で 141 プロジェクトフレーム。
    expect(result.current.placement).toEqual({
      layer: 3,
      frameStart: 60,
      frameEnd: 200,
      numFrames: 113,
      genFps: 24,
    });
  });

  it("窓を動かすと打ち直し先も動く", () => {
    const { result } = renderForm(makeIntent());
    act(() => result.current.setWindow({ startFrame: 0, frames: 73 }));
    // 使える素材の先頭（素材 2.0 秒）= リボン頭 = プロジェクト 0 フレーム。
    expect(result.current.placement?.frameStart).toBe(0);
    expect(result.current.placement?.numFrames).toBe(73);
  });

  // ③ 読み出し行はこの写像を**ドラッグ中のプレビュー値**に対しても呼ぶので、
  // 確定値（placement）と同じ関数から出ていることが要点。
  it("toProjectRange は placement と同じ写像で、任意の窓に対して答える", () => {
    const { result } = renderForm(makeIntent());
    expect(result.current.toProjectRange(result.current.windowStartFrame, result.current.windowFrames)).toEqual({
      frameStart: result.current.placement!.frameStart,
      frameEnd: result.current.placement!.frameEnd,
    });
    // 素材頭から 0 フレーム・73 フレームぶん = プロジェクト 0〜90（73/24 秒 × 30fps）。
    expect(result.current.toProjectRange(0, 73)).toEqual({ frameStart: 0, frameEnd: 90 });
  });

  it("素材カード用の秒数は「実際に再生されている長さ」（ファイル全長 20 秒ではない）", () => {
    const { result } = renderForm(makeIntent());
    expect(result.current.materialSeconds).toBe(10);
    expect(result.current.materialFrames).toBe(240);
  });
});

describe("useRetakeForm — checkStale", () => {
  it("タイムラインが変わっていなければ注意文は出ない", async () => {
    const { result } = renderForm(makeIntent());
    await act(async () => {
      await result.current.checkStale();
    });
    expect(result.current.stale).toBe(false);
  });

  it("範囲が動いていたら注意文が立つ（ただし生成はブロックしない）", async () => {
    const { result } = renderForm(makeIntent(), { fresh: makeSelection({ rangeStart: 90, rangeEnd: 239 }) });
    await waitReady(result);
    await act(async () => {
      await result.current.checkStale();
    });
    expect(result.current.stale).toBe(true);
    expect(result.current.isValid).toBe(true); // ← ゲートには影響しない
  });

  it("`timeline.getSelection` が 1 回しか呼ばれない", async () => {
    const { result, nativeBridge } = renderForm(makeIntent());
    await act(async () => {
      await result.current.checkStale();
    });
    const calls = (nativeBridge.request as ReturnType<typeof vi.fn>).mock.calls.filter(
      (call) => call[0] === "timeline.getSelection",
    );
    expect(calls).toHaveLength(1);
  });

  it("取得に失敗しても静かに何もしない", async () => {
    const failing = {
      request: vi.fn(async (method: string) => {
        if (method === "backend.uploadFile") return { status: 200, body: { video_id: "v", trimmed: true } };
        throw new Error("boom");
      }),
      requestWithFiles: vi.fn(),
      on: vi.fn(() => () => {}),
    } as unknown as NativeBridge;
    const { result } = renderHook(() => useRetakeForm({ nativeBridge: failing, initialIntent: makeIntent() }));
    await act(async () => {
      await result.current.checkStale();
    });
    expect(result.current.stale).toBe(false);
  });
});

/**
 * ❌（片付け）と 🔁（別の場所を撮り直す）。要点は 3 つ:
 *  - ❌ はすべてを既定へ戻す（設定も、🔁 の持ち越しも）
 *  - 🔁 は設定を残して「素材待ち」にし、**次の 1 マウントにだけ**持ち越す
 *  - 持ち越しに**幅・高さは入らない**（新しい素材の実寸に追随させるため・
 *    オーナー確定①）
 *
 * 持ち越しはモジュール状態なので、各テストの後で必ず捨てる —— 残すと、次の
 * テストが「既定から始まる」前提を静かに失う。
 */
describe("useRetakeForm — ❌ / 🔁", () => {
  afterEach(() => {
    clearRetakeCarryOver();
    resetProvisionalReservation();
  });

  /** 素材 640×384 の別オブジェクト（🔁 のあとで送る「次の素材」）。 */
  function smallIntent(): GenerationPrefill {
    const selection = makeSelection();
    const item = { ...selection.selected[0]!, mediaWidth: 640, mediaHeight: 384 };
    return makeIntent({ ...selection, selected: [item] });
  }

  it("❌ は素材も区間も設定も、すべて既定へ戻す", async () => {
    const { result } = renderForm(makeIntent());
    await waitReady(result);
    act(() => {
      result.current.setFrameRate(30);
      result.current.setSeed(1234);
      result.current.setRegenerateAudio(false);
      result.current.setStage2Window("high_resolution");
      result.current.setWidth(1024);
    });

    act(() => result.current.clearAll());

    expect(result.current.snapshot).toBeNull();
    expect(result.current.mapping).toBeNull();
    expect(result.current.awaitingSource).toBe(false); // 素材待ちではなく案内状態
    expect(result.current.source.state.status).toBe("idle");
    expect(result.current.frameRate).toBe(24);
    expect(result.current.seed).toBe(-1);
    expect(result.current.regenerateAudio).toBe(true);
    expect(result.current.stage2Window).toBe("standard");
    // 素材が無いので、幅・高さは設定の既定（1280×768）へ戻る。
    expect(result.current.width).toBe(1280);
    expect(result.current.isValid).toBe(false);
  });

  it("🔁 は素材と区間だけを捨て、設定は値のまま「素材待ち」になる", async () => {
    const { result } = renderForm(makeIntent());
    await waitReady(result);
    act(() => {
      result.current.setFrameRate(30);
      result.current.setSeed(1234);
      result.current.setStage2Window("high_resolution");
    });

    act(() => result.current.resetSource());

    expect(result.current.snapshot).toBeNull();
    expect(result.current.awaitingSource).toBe(true);
    expect(result.current.source.state.status).toBe("idle");
    expect(result.current.frameRate).toBe(30);
    expect(result.current.seed).toBe(1234);
    expect(result.current.stage2Window).toBe("high_resolution");
    // 待機中の表示凍結: 素材が消えても、いま出ていた実効値のまま動かない。
    expect(result.current.width).toBe(1280);
    expect(result.current.height).toBe(768);
  });

  it("🔁 のあと次の右クリックで設定が戻る（ただし幅・高さは新しい素材の実寸）", async () => {
    const first = renderForm(makeIntent());
    await waitReady(first.result);
    act(() => {
      first.result.current.setFrameRate(30);
      first.result.current.setSeed(1234);
      first.result.current.setRegenerateAudio(false);
      first.result.current.setStage2Window("high_resolution");
      // 幅も動かしておく —— これが**持ち越されない**ことが要点。
      first.result.current.setWidth(1024);
    });
    act(() => first.result.current.resetSource());
    first.unmount();

    // 次の右クリック = 新しいマウント（`AppShell` が remount させる）。
    const second = renderForm(smallIntent());
    expect(second.result.current.frameRate).toBe(30);
    expect(second.result.current.seed).toBe(1234);
    expect(second.result.current.regenerateAudio).toBe(false);
    expect(second.result.current.stage2Window).toBe("high_resolution");
    // 幅・高さは持ち越さない: 新しい素材の実寸（640×384）から導かれる。
    expect(second.result.current.width).toBe(640);
    expect(second.result.current.height).toBe(384);
  });

  it("持ち越しは一度きり（次の次の右クリックは既定から始まる）", async () => {
    const first = renderForm(makeIntent());
    await waitReady(first.result);
    act(() => first.result.current.setFrameRate(30));
    act(() => first.result.current.resetSource());
    first.unmount();

    const second = renderForm(makeIntent());
    expect(second.result.current.frameRate).toBe(30); // 1 回目は戻る
    second.unmount();

    const third = renderForm(makeIntent());
    expect(third.result.current.frameRate).toBe(24); // 2 回目はもう戻らない
  });

  it("❌ は持ち越しも捨てる（🔁 のあとで気が変わったとき）", async () => {
    const first = renderForm(makeIntent());
    await waitReady(first.result);
    act(() => first.result.current.setFrameRate(30));
    act(() => first.result.current.resetSource());
    act(() => first.result.current.clearAll());
    first.unmount();

    const second = renderForm(makeIntent());
    expect(second.result.current.frameRate).toBe(24);
  });

  it("Outpainting の右クリックは持ち越しを消費しない（隣のパネルは無関係）", async () => {
    const first = renderForm(makeIntent());
    await waitReady(first.result);
    act(() => first.result.current.setFrameRate(30));
    act(() => first.result.current.resetSource());
    first.unmount();

    // 同じ `initialIntent` は両サブパネルへ届くので、Outpainting の右クリックで
    // ここが持ち越しを食べてしまうと、次の Retake が既定から始まってしまう。
    const outpaint = renderForm(makeIntent(makeSelection(), "outpaint"));
    expect(outpaint.result.current.snapshot).toBeNull();
    expect(outpaint.result.current.frameRate).toBe(24);
    outpaint.unmount();

    const retake = renderForm(makeIntent());
    expect(retake.result.current.frameRate).toBe(30);
  });
});

describe("sameRetakeSelection", () => {
  it("撮り直す場所を決めている値が同じなら同じ", () => {
    const a = makeSelection();
    const b = makeSelection({ cursorFrame: 999, sampleRate: 48000 });
    expect(sameRetakeSelection(a, b)).toBe(true);
  });

  it("範囲・オブジェクトの素性が変われば違う", () => {
    const base = makeSelection();
    expect(sameRetakeSelection(makeSelection({ rangeStart: 61 }), base)).toBe(false);
    expect(sameRetakeSelection(makeSelection({ rangeEnd: 210 }), base)).toBe(false);
    expect(sameRetakeSelection(makeSelection({ hasRange: false }), base)).toBe(false);
    const moved = makeSelection();
    moved.selected = [{ ...base.selected[0]!, frameStart: 5 }];
    expect(sameRetakeSelection(moved, base)).toBe(false);
    const other = makeSelection();
    other.selected = [{ ...base.selected[0]!, filePath: "C:\\videos\\other.mp4" }];
    expect(sameRetakeSelection(other, base)).toBe(false);
  });

  it("選択が空になったら違う", () => {
    const empty = makeSelection();
    empty.selected = [];
    expect(sameRetakeSelection(empty, makeSelection())).toBe(false);
  });
});

/**
 * §1-123 MiniMax H3: `constraints.retake` を配信するベースモデルでは、Retake の
 * フォームが配信の規則（17n+5・縦横 32・fps 24 固定・サンプリング）に従い、
 * 要求から継ぎ目・Stage-2・`regenerate_audio` を外して `retake.audio_strength`
 * を載せる。LTX の規則（`constraints` 省略）は上の各テストがそのまま押さえている。
 */
describe("useRetakeForm — MiniMax H3（§1-123）", () => {
  afterEach(() => {
    clearRetakeCarryOver();
    resetProvisionalReservation();
  });

  const H3 = resolveGenerationConstraints({
    num_frames: { step: 17, offset: 5, min: 22, max: 481 },
    dimension_multiple: 32,
    frame_rate: { min: 24, max: 24 },
    sampling: {
      num_inference_steps: { min: 1, max: 50, step: 1, default: 20 },
      shift_video: { min: 1, max: 20, step: 0.1, default: 12 },
      shift_audio: { min: 1, max: 20, step: 0.1, default: 3 },
    },
    chain: { overlap_frames: 22 },
    retake: { audio_strength: { min: 0, max: 1, step: 0.05, default: 0.5 } },
  });

  function renderWith(
    intent: GenerationPrefill | undefined,
    constraints: GenerationConstraints | undefined,
    extra: { prompt?: string; loraAudioHidden?: boolean } = {},
  ) {
    const nativeBridge = createBridge();
    const view = renderHook(() =>
      useRetakeForm({
        prompt: extra.prompt ?? "a cat",
        nativeBridge,
        ...(intent ? { initialIntent: intent } : {}),
        ...(constraints ? { constraints } : {}),
        ...(extra.loraAudioHidden !== undefined ? { loraAudioHidden: extra.loraAudioHidden } : {}),
      }),
    );
    return { ...view, nativeBridge };
  }

  /** 30 秒の素材をまるごと再生しているリボン（窓の上限 481 を素材に収めるため）。 */
  function longIntent(): GenerationPrefill {
    const selection = makeSelection();
    const item = {
      ...selection.selected[0]!,
      frameEnd: 899,
      mediaDurationSec: 30,
      playbackStartSec: 0,
      playbackEndSec: 30,
    };
    return makeIntent({ ...selection, selected: [item] });
  }

  it("要求の形: 継ぎ目・Stage-2・regenerate_audio が無く、サンプリング 3 項目と retake.audio_strength がある", async () => {
    const { result } = renderWith(makeIntent(), H3);
    await waitReady(result);
    const body = result.current.buildRequest();
    // 選択 5.0 秒 @24fps = 120 → 17n+5 へ切り下げて 107。
    expect(body).toMatchObject({
      frame_rate: 24,
      clips: [{ num_frames: 107 }],
      num_inference_steps: 20,
      shift_video: 12,
      shift_audio: 3,
      retake: { video_id: "vid-1", audio_strength: 0.5 },
    });
    expect(body).not.toHaveProperty("overlap_frames");
    expect(body).not.toHaveProperty("overlap_strength");
    expect(body).not.toHaveProperty("stage2_window");
    expect(body.retake).not.toHaveProperty("regenerate_audio");
    expect(body.retake).not.toHaveProperty("head_px");
    expect(body.retake).not.toHaveProperty("tail_px");
  });

  describe("pi-H3（裁定 107）", () => {
    const H3_PI = resolveGenerationConstraints({
      num_frames: { step: 17, offset: 5, min: 22, max: 481 },
      dimension_multiple: 32,
      frame_rate: { min: 24, max: 24 },
      sampling: {
        num_inference_steps: { min: 1, max: 50, step: 1, default: 20 },
        shift_video: { min: 1, max: 20, step: 0.1, default: 12 },
        shift_audio: { min: 1, max: 20, step: 0.1, default: 3 },
      },
      chain: { overlap_frames: 22 },
      retake: { audio_strength: { min: 0, max: 1, step: 0.05, default: 0.5 } },
      pi_h3: {
        "4steps": { num_inference_steps: 4, shift_video: 12, shift_audio: 3 },
        "2steps": { num_inference_steps: 2, shift_video: 12, shift_audio: 3 },
        v15_4steps: { num_inference_steps: 4, shift_video: 12, shift_audio: 3 },
        v15_2steps: { num_inference_steps: 2, shift_video: 12, shift_audio: 3 },
      },
    });
    const ON: AccelerationSettings = { ...ACCELERATION_DEFAULTS, piH3: "4steps" };

    function renderPi(initial: AccelerationSettings) {
      const nativeBridge = createBridge();
      return renderHook(
        ({ acceleration }: { acceleration: AccelerationSettings }) =>
          useRetakeForm({ prompt: "a cat", nativeBridge, initialIntent: makeIntent(), constraints: H3_PI, acceleration }),
        { initialProps: { acceleration: initial } },
      );
    }

    it("有効なら pi_h3 を送り、サンプリングの 3 項目は送らない。固定の値は選択の配信値", async () => {
      const { result } = renderPi(ON);
      await waitReady(result);
      const body = result.current.buildRequest();
      expect(body.pi_h3).toBe("4steps");
      expect(body).not.toHaveProperty("num_inference_steps");
      expect(body).not.toHaveProperty("shift_video");
      expect(body).not.toHaveProperty("shift_audio");
      expect(result.current.fixedSampling).toEqual({ numInferenceSteps: 4, shiftVideo: 12, shiftAudio: 3 });
    });

    it("v1.5 の選択（裁定 118）も同じ: 値はそのまま送り、3 項目は送らない。固定の値はその選択の配信値", async () => {
      const { result } = renderPi({ ...ACCELERATION_DEFAULTS, piH3: "v15_2steps" });
      await waitReady(result);
      const body = result.current.buildRequest();
      expect(body.pi_h3).toBe("v15_2steps");
      expect(body).not.toHaveProperty("num_inference_steps");
      expect(body).not.toHaveProperty("shift_video");
      expect(body).not.toHaveProperty("shift_audio");
      expect(result.current.fixedSampling).toEqual({ numInferenceSteps: 2, shiftVideo: 12, shiftAudio: 3 });
    });

    it("off なら pi_h3 は無く、3 項目は今日どおり。固定の値は null", async () => {
      const { result } = renderPi(ACCELERATION_DEFAULTS);
      await waitReady(result);
      const body = result.current.buildRequest();
      expect(body).not.toHaveProperty("pi_h3");
      expect(body).toMatchObject({ num_inference_steps: 20, shift_video: 12, shift_audio: 3 });
      expect(result.current.fixedSampling).toBeNull();
    });

    it("選択を変えるとステップ数と shift だけが既定へ戻る（音声の Strength はそのまま）。初回の描画では戻さない", async () => {
      const { result, rerender } = renderPi(ACCELERATION_DEFAULTS);
      await waitReady(result);
      act(() => {
        result.current.setSamplingValue("numInferenceSteps", 30);
        result.current.setSamplingValue("shiftVideo", 8);
        result.current.setAudioStrength(0.25);
      });
      // 何も変えていない再描画では戻らない。
      rerender({ acceleration: ACCELERATION_DEFAULTS });
      expect(result.current.sampling).toEqual({ numInferenceSteps: 30, shiftVideo: 8, shiftAudio: 3 });

      rerender({ acceleration: ON });
      rerender({ acceleration: ACCELERATION_DEFAULTS });
      await waitFor(() =>
        expect(result.current.sampling).toEqual({ numInferenceSteps: 20, shiftVideo: 12, shiftAudio: 3 }),
      );
      expect(result.current.audioStrength).toBe(0.25);
      expect(result.current.fixedSampling).toBeNull();
    });
  });

  it("Stage-2 を選んでいても H3 では stage2_window を送らない", async () => {
    const { result } = renderWith(makeIntent(), H3);
    await waitReady(result);
    act(() => result.current.setStage2Window("high_resolution"));
    expect(result.current.buildRequest()).not.toHaveProperty("stage2_window");
  });

  it("Strength とサンプリングの値が要求に載る（範囲へ丸める）", async () => {
    const { result } = renderWith(makeIntent(), H3);
    await waitReady(result);
    expect(result.current.audioStrengthRange).toEqual({ min: 0, max: 1, step: 0.05, default: 0.5 });
    act(() => {
      result.current.setAudioStrength(0.25);
      result.current.setSamplingValue("numInferenceSteps", 30.4);
    });
    let body = result.current.buildRequest();
    expect(body.retake?.audio_strength).toBe(0.25);
    expect(body.num_inference_steps).toBe(30);
    act(() => result.current.setAudioStrength(3));
    body = result.current.buildRequest();
    expect(body.retake?.audio_strength).toBe(1);
  });

  it("縦横は 32 の倍数へ丸める（LTX は 64）", () => {
    const h3 = renderWith(makeIntent(), H3);
    expect(h3.result.current.dimensionMultiple).toBe(32);
    act(() => h3.result.current.setWidth(1000));
    expect(h3.result.current.width).toBe(992);
    act(() => h3.result.current.setWidth(1016, false));
    expect(h3.result.current.validityReasons).toContain("dimensionsOffGrid");
    act(() => h3.result.current.setWidth(1056, false)); // 32 の倍数（64 の倍数ではない）
    expect(h3.result.current.validityReasons).not.toContain("dimensionsOffGrid");
    h3.unmount();

    const ltx = renderWith(makeIntent(), undefined);
    expect(ltx.result.current.dimensionMultiple).toBe(64);
    act(() => ltx.result.current.setWidth(1000));
    expect(ltx.result.current.width).toBe(1024);
  });

  it("fps は 24 に固定され、欄を動かしても ❌ で戻しても送信値は 24", async () => {
    const { result } = renderWith(makeIntent(), H3);
    await waitReady(result);
    expect(result.current.fixedFrameRate).toBe(24);
    act(() => result.current.setFrameRate(30));
    expect(result.current.frameRate).toBe(24);
    expect(result.current.buildRequest().frame_rate).toBe(24);
    act(() => result.current.clearAll());
    expect(result.current.frameRate).toBe(24);
  });

  it("窓は 73〜481（下限は config、上限は constraints.maxNumFrames）で 17n+5 の上に乗る", () => {
    const { result } = renderWith(longIntent(), H3);
    expect(result.current.minWindowFrames).toBe(73);
    expect(result.current.maxWindowFrames).toBe(481);
    expect(result.current.windowGrid).toEqual({ step: 17, offset: 5 });
    act(() => result.current.setWindow({ startFrame: 0, frames: 600 }));
    expect(result.current.windowFrames).toBe(481);
    act(() => result.current.setWindow({ startFrame: 0, frames: 10 }));
    expect(result.current.windowFrames).toBe(73);
    act(() => result.current.setWindow({ startFrame: 0, frames: 200 }));
    expect(result.current.windowFrames).toBe(192); // 17·11 + 5
    // Stage-2 の選択は H3 の上限に効かない。
    act(() => result.current.setStage2Window("w61"));
    expect(result.current.maxWindowFrames).toBe(481);
  });

  it("のりしろの表示は配信の constraints.chain.overlap_frames（22／22）", () => {
    const { result } = renderWith(makeIntent(), H3);
    expect(result.current.glueHeadFrames).toBe(22);
    expect(result.current.glueTailFrames).toBe(22);
  });

  it("🔁 の持ち越しに audioStrength が入る", async () => {
    const first = renderWith(makeIntent(), H3);
    await waitReady(first.result);
    act(() => first.result.current.setAudioStrength(0.25));
    act(() => first.result.current.resetSource());
    first.unmount();

    const second = renderWith(makeIntent(), H3);
    expect(second.result.current.audioStrength).toBe(0.25);
    await waitReady(second.result);
    expect(second.result.current.buildRequest().retake?.audio_strength).toBe(0.25);
  });

  it("LTX で 🔁 したあと H3 で右クリックしても、持ち越しの fps と regenerateAudio=false は送信値に漏れない", async () => {
    const first = renderWith(makeIntent(), undefined);
    await waitReady(first.result);
    act(() => {
      first.result.current.setFrameRate(30);
      first.result.current.setRegenerateAudio(false);
    });
    act(() => first.result.current.resetSource());
    first.unmount();

    const second = renderWith(makeIntent(), H3);
    await waitReady(second.result);
    const body = second.result.current.buildRequest();
    expect(body.frame_rate).toBe(24);
    expect(body.retake).not.toHaveProperty("regenerate_audio");
    expect(body.retake?.audio_strength).toBe(0.5); // LTX には Strength が無いので配信の既定
  });

  it("loraAudioHidden なら loras[].audio_strength を落とす（Chained と同じ）", async () => {
    const { result } = renderWith(makeIntent(), H3, {
      prompt: "a cat <lora:Pixar_Toon:1.0:0.3>",
      loraAudioHidden: true,
    });
    await waitReady(result);
    const body = result.current.buildRequest();
    expect(body.loras).toHaveLength(1);
    expect(body.loras?.[0]).not.toHaveProperty("audio_strength");
  });

  it("マウント中にベースモデルが LTX から H3 へ変わると、Strength とサンプリングが配信の既定になる", async () => {
    let constraints: GenerationConstraints | undefined = undefined;
    const nativeBridge = createBridge();
    const { result, rerender } = renderHook(() =>
      useRetakeForm({ prompt: "a cat", nativeBridge, initialIntent: makeIntent(), constraints }),
    );
    await waitReady(result);
    expect(result.current.audioStrength).toBeNull();
    expect(result.current.sampling).toBeNull();
    constraints = H3;
    rerender();
    await waitFor(() => expect(result.current.audioStrength).toBe(0.5));
    expect(result.current.sampling).toEqual({ numInferenceSteps: 20, shiftVideo: 12, shiftAudio: 3 });
    expect(result.current.buildRequest()).not.toHaveProperty("overlap_frames");
  });

  it("マウント中にベースモデルが H3 から LTX へ変わると、Strength とサンプリングが消え、触った幅は 64 の倍数へ丸め直される", async () => {
    let constraints: GenerationConstraints | undefined = H3;
    const nativeBridge = createBridge();
    const { result, rerender } = renderHook(() =>
      useRetakeForm({ prompt: "a cat", nativeBridge, initialIntent: makeIntent(), constraints }),
    );
    await waitReady(result);
    act(() => {
      result.current.setAudioStrength(0.5);
      result.current.setSamplingValue("numInferenceSteps", 30);
      result.current.setWidth(1312, false); // 32 の倍数・64 の倍数ではない
    });
    expect(result.current.width).toBe(1312);
    expect(result.current.buildRequest().num_inference_steps).toBe(30);

    constraints = undefined; // LTX の規則（retake・sampling なし・倍数 64・fps 固定なし）
    rerender();
    await waitFor(() => expect(result.current.sampling).toBeNull());
    expect(result.current.audioStrength).toBeNull();
    expect(result.current.dimensionMultiple).toBe(64);
    expect(result.current.width % 64).toBe(0);
    expect([1280, 1344]).toContain(result.current.width);
    expect(result.current.validityReasons).not.toContain("dimensionsOffGrid");

    const body = result.current.buildRequest();
    expect(body).not.toHaveProperty("num_inference_steps");
    expect(body).not.toHaveProperty("shift_video");
    expect(body).not.toHaveProperty("shift_audio");
    expect(body.retake).not.toHaveProperty("audio_strength");
    expect(body.retake).toHaveProperty("regenerate_audio");
    expect(body.width).toBe(result.current.width);
  });

  // 台帳 §3-280: MiniMax H3 では空・空白のみプロンプトを promptEmpty で止める。
  it.each([
    ["空文字", ""],
    ["空白のみ", "   "],
  ] as const)("プロンプトが%sなら isValid=false かつ promptEmpty を積む（台帳 §3-280）", async (_label, badPrompt) => {
    const { result } = renderWith(makeIntent(), H3, { prompt: badPrompt });
    await waitReady(result);
    expect(result.current.validityReasons).toEqual(["promptEmpty"]);
    expect(result.current.isValid).toBe(false);
  });
});
