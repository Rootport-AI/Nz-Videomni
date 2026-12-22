import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { NativeBridge } from "../../bridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { ToastProvider } from "../../shell/ToastContext";
import { en } from "../../i18n/strings";
import type { GenerationPrefill } from "../../timeline/generationPrefill";
import type { TimelineSelection } from "../../timeline/menuSelection";
import {
  getReservationPhase,
  publishRetakeReservation,
  releaseIfSettled,
  reservePlacement,
  rollbackReservedPlacement,
} from "../../timeline/provisionalReservation";
import { resolveGenerationConstraints } from "../../shell/generationConstraints";
import { EditScreen } from "./EditScreen";
import { ACCELERATION_DEFAULTS } from "../../shell/accelerationSettings";
import type { AccelerationSettings } from "../../shell/accelerationSettings";
import { NAG_OFF } from "../../shell/nagSettings";
import { clearRetakeCarryOver } from "./useRetakeForm";

/**
 * §1-17 Retake の通し。右クリック（`retakeRange`）→ Retake サブタブが開く →
 * 素材が自動で読み込まれる → Generate → `POST /generate/chain` に契約どおりの
 * body が飛ぶ、までを 1 本のブリッジ越しに見る。`request.mock.calls` がその回の
 * 完全な記録になるので、送っていないこと（糊代・stage2_window）も同じ場所で
 * 確かめられる。
 *
 * 予約席（`timeline/provisionalReservation.ts`）はモジュールレベルの状態なので、
 * 各テストの後で idle へ戻す。戻さないと、次のテストの `bindToJob` が
 * 「席が空いていない」で無言の no-op になり、緑のまま何も検証しなくなる。
 */

/** ジョブ台帳のスタブ。`serverBusy` だけはテストごとに切り替えたい（busy
 * ガード）ので、可変の 1 箱越しに読ませる。`vi.hoisted` なのは `vi.mock` の
 * ファクトリが巻き上げられて先に走るため。 */
const jobsStub = vi.hoisted(() => ({ serverBusy: false }));

vi.mock("../../jobs/JobsContext", () => ({
  useJobsContext: () => ({
    jobs: [],
    serverBusy: jobsStub.serverBusy,
    cancellingIds: new Set<string>(),
    deletingIds: new Set<string>(),
    cancelJob: () => Promise.resolve(),
    deleteJob: () => Promise.resolve(),
  }),
}));

const FILE = "C:\\videos\\take1.mp4";

/** 素材 20 秒・リボン 0〜299（10.0 秒 @30fps）・再生窓は素材 2.0〜12.0 秒。
 * 選択範囲は 60〜209（150 フレーム = 5.0 秒）。 */
function makeSelection(overrides: Partial<TimelineSelection> = {}): TimelineSelection {
  return {
    hasRange: true,
    rangeStart: 60,
    rangeEnd: 209,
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

const RETAKE_INTENT: GenerationPrefill = {
  intent: "retake",
  targetMode: "edit",
  selection: makeSelection(),
};

interface BridgeOptions {
  /** `POST /generate/chain` の応答。既定は 202 受理。 */
  chainResponse?: { status: number; body: unknown };
}

function createBridge(options: BridgeOptions = {}) {
  const chainResponse = options.chainResponse ?? {
    status: 202,
    body: { job_id: "job-1", status: "queued", created_at: "2026-08-10T00:00:00Z", num_clips: 1 },
  };
  const request = vi.fn(async (method: string, params: unknown): Promise<unknown> => {
    if (method === "backend.uploadFile") return { status: 200, body: { video_id: "vid-1", trimmed: true } };
    if (method === "timeline.getSelection") return makeSelection();
    if (method === "timeline.insertProvisional") {
      return { inserted: true, layer: 9, frame: 60, objectName: "x", placedLayer: 9, placedFrame: 60, usedFallback: false };
    }
    if (method === "timeline.updateProvisionalReservation") {
      return { updated: true, placedLayer: 9, placedFrame: 60, usedFallback: false };
    }
    if (method === "timeline.deleteProvisionalByJob") return { deleted: true };
    if (method === "backend.request") {
      const { method: httpMethod, path } = params as { method: string; path: string };
      if (httpMethod === "GET" && path.endsWith("/config")) return { status: 200, body: CONFIG_BODY };
      if (httpMethod === "GET" && path.endsWith("/loras")) return { status: 200, body: { loras: [] } };
      if (httpMethod === "POST" && path.endsWith("/generate/chain")) return chainResponse;
    }
    throw new Error(`unexpected bridge call: ${method} ${JSON.stringify(params)}`);
  });
  return { request, requestWithFiles: vi.fn(), on: vi.fn(() => () => {}) } as unknown as NativeBridge;
}

/** `GET /config` の最小形。窓の上下限がここから読まれることを見るために、
 * わざと F1 の既定と同じ 73/169 を返している（違う値を返す専用テストは別途）。 */
const CONFIG_BODY = {
  generation_presets: {},
  generation_defaults: { width: 1280, height: 768, crop_output: null, num_frames: 257, frame_rate: 24, seed: -1 },
  limits: {
    max_width: 4096,
    max_height: 4096,
    max_num_frames: 481,
    max_conditioning_images: 10,
    phase1_max_concurrent_jobs: 1,
    spill_free_frames: { "1280x768": 257 },
    v2v_context_frames_default: 73,
    v2v_context_frames_min: 25,
    v2v_context_frames_max: 145,
    retake_window_min_frames: 73,
    retake_window_max_frames: 169,
  },
  upload: {
    max_image_size_mb: 20,
    allowed_image_extensions: [".png"],
    max_video_size_mb: 200,
    allowed_video_extensions: [".mp4"],
    max_audio_size_mb: 50,
    allowed_audio_extensions: [".wav"],
  },
};

/** `null` = 右クリック無し（手動でタブを開いただけ）。既定値ではなく明示的な
 * `null` にしてあるのは、`undefined` を渡すと JS の既定引数が効いてしまい、
 * 「右クリック無し」のつもりのテストが実は Retake 意図つきで走るため。 */
function renderRetake(intent: GenerationPrefill | null = RETAKE_INTENT, options: BridgeOptions = {}) {
  const nativeBridge = createBridge(options);
  const onJobSubmitted = vi.fn();
  const view = render(
    <LanguageProvider>
      <ToastProvider>
        <EditScreen
          {...(intent ? { initialIntent: intent } : {})}
          prompt="a cat"
          nativeBridge={nativeBridge}
          onJobSubmitted={onJobSubmitted}
          engineLabel="LTX 2.3"
        />
      </ToastProvider>
    </LanguageProvider>,
  );
  const request = nativeBridge.request as ReturnType<typeof vi.fn>;
  return { ...view, nativeBridge, request, onJobSubmitted };
}

/** その回に飛んだ `POST /generate/chain` の body。 */
function chainBody(request: ReturnType<typeof vi.fn>): Record<string, unknown> | undefined {
  const call = request.mock.calls.find(
    (c) =>
      c[0] === "backend.request" &&
      (c[1] as { path?: string }).path?.endsWith("/generate/chain") === true,
  );
  return call ? ((call[1] as { body: Record<string, unknown> }).body) : undefined;
}

function bridgeCalls(request: ReturnType<typeof vi.fn>, method: string) {
  return request.mock.calls.filter((c) => c[0] === method);
}

afterEach(async () => {
  // 席を idle へ戻す（reserved なら rollback、bind 済みなら release）。
  releaseIfSettled("job-1");
  publishRetakeReservation(null);
  await rollbackReservedPlacement(createBridge());
  // 🔁 の持ち越しもモジュール状態なので、残すと次のテストへ漏れる。
  clearRetakeCarryOver();
  jobsStub.serverBusy = false;
});

describe("EditScreen — Retake の通し", () => {
  it("retakeRange の右クリックで Retake サブタブが開き、素材が自動で読み込まれる", async () => {
    const { request } = renderRetake();
    const tabs = screen.getAllByRole("tab");
    expect(tabs[0]?.getAttribute("aria-selected")).toBe("true");

    // §3-63 修正前はここが 2 件だった —— `useOutpaintForm` が同じ `initialIntent`
    // を intent を見ずに読んでいたため、見えていない Outpainting パネルの
    // 自動読み込みも走り、同じファイルがもう一度上がっていた。今は Outpainting
    // 側が `intent === "outpaint"` を見るので、ちょうど 1 件のみ。ただしここでは
    // 「少なくとも 1 件」だけを待つ —— 件数の断定はパネルが落ち着いた後（下）で
    // 行う。そうしないと、まだ 2 件目が届く前の一瞬を「1 件」と誤判定しうる。
    await waitFor(() => expect(bridgeCalls(request, "backend.uploadFile").length).toBeGreaterThan(0));
    // 素材名が Retake パネル**の中**に出ている。
    const panel = document.querySelector<HTMLElement>(".retake-panel")!;
    expect(await within(panel).findByText(/take1\.mp4/)).toBeTruthy();
    // パネルが落ち着いた後で件数を断定する。
    expect(bridgeCalls(request, "backend.uploadFile")).toHaveLength(1);
    // タイムライン上で一部だけを使っているので、その範囲だけを切り出して上げる。
    expect(bridgeCalls(request, "backend.uploadFile")[0]![1]).toMatchObject({
      query: { trim_start_sec: "2.000", trim_duration_sec: "10.000" },
    });
    // 同じ右クリックを見ている Outpainting パネルは、intent が一致しないので
    // 素材を読み込まない（同名は出ない）。両パネルとも `hidden` 属性つきで常時
    // レンダリングされるので、`getByRole` 系ではなく DOM から直接取って
    // `within` で絞る（`hidden` 配下は role クエリでは見えず偽合格するため）。
    const outpaint = document.querySelector<HTMLElement>(".outpaint-panel")!;
    expect(within(outpaint).queryByText(/take1\.mp4/)).toBeNull();
    // 素材を**差し替える**導線はこのパネルには無い。あるのは片付けの 2 つ
    // （❌＝この撮り直しごと捨てる／🔁＝素材と区間だけ捨てて設定は残す）と、
    // シードの 2 つだけ。全数一致で見るので、増えたら必ずここが落ちる。
    expect(within(panel).getAllByRole("button").map((b) => b.getAttribute("aria-label"))).toEqual([
      en.edit.retake.clearButton,
      en.edit.retake.resetSourceButton,
      "Randomize seed",
      "Reuse last seed",
    ]);
  });

  it("Generate 押下時に checkStale → 予約の打ち直し → 送信 の順で走る", async () => {
    const user = userEvent.setup();
    const { request } = renderRetake();
    const button = await screen.findByRole("button", { name: "Redo the selected range" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);
    await waitFor(() => expect(chainBody(request)).toBeDefined());

    const order = request.mock.calls.map((c) =>
      c[0] === "backend.request" ? `backend.request ${(c[1] as { path: string }).path}` : (c[0] as string),
    );
    const stale = order.indexOf("timeline.getSelection");
    const place = order.findIndex((m) => m === "timeline.insertProvisional" || m === "timeline.updateProvisionalReservation");
    const submit = order.findIndex((m) => m.endsWith("/generate/chain"));
    expect(stale).toBeGreaterThanOrEqual(0);
    expect(place).toBeGreaterThan(stale);
    expect(submit).toBeGreaterThan(place);

    // 打ち直しは**確定した窓**の頭と長さで行う（選択範囲の長さではない）。
    const placeCall = request.mock.calls[place]![1] as Record<string, unknown>;
    expect(placeCall).toMatchObject({ numFrames: 113, genFps: 24, materialFrameStart: 60 });
  });

  it("受理されたら予約をジョブへ渡す（bindToJob）", async () => {
    const user = userEvent.setup();
    const { request, onJobSubmitted } = renderRetake();
    const button = await screen.findByRole("button", { name: "Redo the selected range" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);

    await waitFor(() => expect(onJobSubmitted).toHaveBeenCalledWith("job-1"));
    await waitFor(() => {
      const binds = bridgeCalls(request, "timeline.updateProvisionalReservation").filter(
        (c) => (c[1] as { newJobId?: string }).newJobId === "job-1",
      );
      expect(binds).toHaveLength(1);
    });
  });

  it("同期的な失敗（422）では予約を片付ける（rollback）", async () => {
    const user = userEvent.setup();
    const { request } = renderRetake(RETAKE_INTENT, {
      chainResponse: { status: 422, body: { error: { code: "VALIDATION_ERROR", message: "nope" } } },
    });
    const button = await screen.findByRole("button", { name: "Redo the selected range" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);

    await waitFor(() => expect(bridgeCalls(request, "timeline.deleteProvisionalByJob")).toHaveLength(1));
    // 席が残ったままにならない = 以後の生成がブロックされない。
    expect(bridgeCalls(request, "timeline.updateProvisionalReservation")).toHaveLength(0);
    // 専用コード以外は従来どおり赤いカードにコードを出す。
    expect(await screen.findByText("VALIDATION_ERROR")).toHaveClass("error-code");
  });

  // ── ⑤ Stage-2 クリップ長 ──────────────────────────────────────────────

  // 台帳 §3-317: 理由の表（`buildRetakeReasonMessages`）に行が無いと、
  // `GenerateReasonsNote` はコードを黙って捨て、「押せないのに理由が出ない」になる。
  it("ネガティブプロンプトが有効で本文が空白だけなら、Generate を押せず Create と同じ理由の行が出る", async () => {
    render(
      <LanguageProvider>
        <ToastProvider>
          <EditScreen
            initialIntent={RETAKE_INTENT}
            prompt="a cat"
            nativeBridge={createBridge()}
            onJobSubmitted={vi.fn()}
            engineLabel="LTX 2.3"
            nag={{ ...NAG_OFF, enabled: true, text: "   " }}
          />
        </ToastProvider>
      </LanguageProvider>,
    );
    // 素材の読み込みが済めばほかの理由は消えるので、残るのはネガの 1 行だけ。
    await waitFor(() =>
      expect(within(screen.getByRole("note")).getAllByRole("listitem").map((li) => li.textContent)).toEqual([
        en.single.generateReasons.nagNegativeEmpty,
      ]),
    );
    expect(screen.getByRole("button", { name: "Redo the selected range" })).toBeDisabled();
  });
});

/**
 * 素材カードの ❌（この撮り直しごと片付ける）と 🔁（素材と区間だけ捨てて、設定は
 * 残したまま次の右クリックを待つ）。フック単体の検証は `useRetakeForm.test.tsx`
 * 側にあるので、ここで見るのは**画面がどう変わるか**（案内文・生成ボタン・
 * ⏳予約リボン・並び順）だけ。
 */
describe("EditScreen — Retake の ❌ / 🔁", () => {
  const panelOf = () => document.querySelector<HTMLElement>(".retake-panel")!;

  it("❌ は自分が置いた ⏳予約リボンを片付ける", async () => {
    const user = userEvent.setup();
    const { nativeBridge, request } = renderRetake();
    // 席を **本当に** reserved にしてから押す —— idle のままだと rollback は
    // no-op で、何も検証していない緑になる。publish は `AppShell` の系統D が
    // やっていることの写し（❌ が「自分の席か」を見分ける唯一の手がかり）。
    const reserved = await reservePlacement(nativeBridge, {
      placement: "D",
      material: { layer: 3, frameStart: 60, frameEnd: 209 },
      numFrames: 113,
      genFps: 24,
      displayText: "x",
    });
    publishRetakeReservation(reserved.pendingId);

    await user.click(within(panelOf()).getByRole("button", { name: en.edit.retake.clearButton }));

    await waitFor(() => {
      const deletes = bridgeCalls(request, "timeline.deleteProvisionalByJob");
      expect(deletes.map((c) => (c[1] as { jobId: string }).jobId)).toEqual([reserved.pendingId]);
    });
    expect(getReservationPhase()).toBe("idle");
  });

  it("席が他所へ移っていたら ❌ は予約に触らない（他タブのリボンを消さない）", async () => {
    const user = userEvent.setup();
    const { nativeBridge, request } = renderRetake();
    const mine = await reservePlacement(nativeBridge, {
      placement: "D",
      material: { layer: 3, frameStart: 60, frameEnd: 209 },
      numFrames: 113,
      genFps: 24,
      displayText: "x",
    });
    publishRetakeReservation(mine.pendingId);
    // Create 側の右クリック相当: 同じ 1 席が**移動**し、新しい pending id が振られる
    // （publish 値は古いままなので、以後一致しない）。
    const moved = await reservePlacement(nativeBridge, {
      placement: "C",
      cursor: { layer: 0, frame: 0 },
      numFrames: 97,
      genFps: 24,
      displayText: "y",
    });
    expect(moved.moved).toBe(true);
    expect(moved.pendingId).not.toBe(mine.pendingId);

    await user.click(within(panelOf()).getByRole("button", { name: en.edit.retake.clearButton }));

    expect(bridgeCalls(request, "timeline.deleteProvisionalByJob")).toHaveLength(0);
    expect(getReservationPhase()).toBe("reserved");
  });
});

/**
 * §1-123 MiniMax H3: 配信の `constraints.retake` があるとき、Retake 画面は
 * ラジオの代わりに Strength のスライダーを出し、Stage-2 の欄を隠し、サンプリングの
 * スライダーを出し、fps を固定表示し、のりしろ・窓の格子の数字を配信値で書く。
 */
describe("EditScreen — Retake（MiniMax H3・§1-123）", () => {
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

  function renderH3(
    options: BridgeOptions = {},
    acceleration?: AccelerationSettings,
    prompt = "a cat",
  ) {
    const nativeBridge = createBridge(options);
    render(
      <LanguageProvider>
        <ToastProvider>
          <EditScreen
            initialIntent={RETAKE_INTENT}
            prompt={prompt}
            nativeBridge={nativeBridge}
            onJobSubmitted={vi.fn()}
            engineLabel="MiniMax H3"
            constraints={H3}
            loraAudioHidden
            {...(acceleration ? { acceleration } : {})}
          />
        </ToastProvider>
      </LanguageProvider>,
    );
    return { request: nativeBridge.request as ReturnType<typeof vi.fn> };
  }
  const panelOf = () => document.querySelector<HTMLElement>(".retake-panel")!;

  // 裁定 113: Spark-H3 の 2 つの注意文。出すだけで、Generate は押せるまま。
  it("Spark-H3: Steps がフル演算するステップ数以下で注意文 A、小さい画面で注意文 B。Generate は押せて、3 つの欄が飛ぶ", async () => {
    const user = userEvent.setup();
    const { request } = renderH3({}, { ...ACCELERATION_DEFAULTS, sparkH3: true, sparkH3FullSteps: 2 });
    const button = await screen.findByRole("button", { name: "Redo the selected range" });
    await waitFor(() => expect(button).toBeEnabled());
    const numberIn = (label: string) =>
      within(panelOf()).getByText(label, { selector: ".field-label" }).closest("label")!.querySelector<HTMLInputElement>(
        'input[type="number"]',
      )!;
    // Steps 20 > 2: no note. 2 = 2: note A.
    expect(screen.queryByText(en.sparkH3Notes.stepsTooFew)).toBeNull();
    fireEvent.change(numberIn(en.single.sampling.steps), { target: { value: "2" } });
    const stepsNote = await screen.findByText(en.sparkH3Notes.stepsTooFew);
    expect(stepsNote).toHaveClass("warning-banner", "warning-banner-mild");
    // 1280x720 at the 107-frame window is long enough; 512x384 is not.
    expect(screen.queryByText(en.sparkH3Notes.videoTooShort)).toBeNull();
    fireEvent.change(numberIn(en.single.size.width), { target: { value: "512" } });
    fireEvent.change(numberIn(en.single.size.height), { target: { value: "384" } });
    expect(await screen.findByText(en.sparkH3Notes.videoTooShort)).toHaveClass("warning-banner", "warning-banner-mild");
    expect(button).toBeEnabled();
    await user.click(button);
    await waitFor(() => expect(chainBody(request)).toBeDefined());
    expect(chainBody(request)).toMatchObject({ spark_h3: true, spark_h3_topk_ratio: 0.2, spark_h3_full_steps: 2 });
  });

  it("422 RETAKE_VIDEO_NO_AUDIO では Strength 版の黄色の注意を出す", async () => {
    const user = userEvent.setup();
    renderH3({
      chainResponse: {
        status: 422,
        body: { error: { code: "RETAKE_VIDEO_NO_AUDIO", message: "no audio", detail: "…" } },
      },
    });
    const button = await screen.findByRole("button", { name: "Redo the selected range" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);

    const note = await screen.findByText(en.edit.retake.noAudioStrengthWarning);
    expect(note).toHaveClass("warning-banner", "warning-banner-mild");
    expect(document.querySelector(".error-code")).toBeNull();
  });

  // 台帳 §3-280: H3 では空・空白のみプロンプトで Generate を押せず、
  // `GenerateReasonsNote` に空プロンプト理由が表示される。
  it.each([
    ["空文字", ""],
    ["空白のみ", "   "],
  ] as const)("プロンプトが%sなら Generate を押せず空プロンプトの理由が出る（台帳 §3-280）", async (_label, badPrompt) => {
    renderH3({}, undefined, badPrompt);
    await waitFor(() =>
      expect(within(screen.getByRole("note")).getAllByRole("listitem").map((li) => li.textContent)).toEqual([
        en.single.generateReasons.promptEmpty,
      ]),
    );
    expect(screen.getByRole("button", { name: "Redo the selected range" })).toBeDisabled();
  });
});
