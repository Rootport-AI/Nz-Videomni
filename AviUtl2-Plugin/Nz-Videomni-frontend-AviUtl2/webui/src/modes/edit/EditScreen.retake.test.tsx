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

  it("区間バーと注意文が出る", async () => {
    renderRetake();
    expect(screen.getByRole("group", { name: "Section to retake" })).toBeTruthy();
    // 主表示はタイムライン上の位置（1 始まり）。窓の頭はプロジェクト 60 フレーム、
    // 尻尾は 200 フレーム（`useRetakeForm` の placement テストと同じ算術）なので
    // 表示は 61〜201。末尾には 8n+1 の断り書きが付く（2026-08-10 オーナー指示）。
    expect(screen.getByTestId("range-band-placement").textContent).toBe(
      "Redoing frames 61 to 201 of the timeline. (Window lengths are always a multiple of 8, plus 1.)",
    );
    // 副表示は窓 113 フレーム（5.0 秒の選択を 24fps で 120 -> 8n+1 で 113）= 4.71 秒。
    expect(screen.getByTestId("range-band-readout").textContent).toBe("(a 113-frame window, 4.71s)");
    // 3 本の注意はいつも出る。
    expect(screen.getByText(/becomes a different take/)).toBeTruthy();
    expect(screen.getByText(/decoded and re-encoded once/)).toBeTruthy();
    expect(screen.getByText(/invent sound for it/)).toBeTruthy();
    // のりしろは説明のみ（つまみは無い）。「変更できない」の一文は 2026-08-10 に削除。
    const glue = screen.getByText(/25 frames at the front and 24 at the back/);
    expect(glue.textContent).toBe("The join keeps 25 frames at the front and 24 at the back.");
  });

  it("素材カードに秒・フレーム数・fps換算・解像度が出る", async () => {
    renderRetake();
    const panel = document.querySelector<HTMLElement>(".retake-panel")!;
    // 実際に再生されている 10.00 秒（ファイル全長の 20 秒ではない）を、パネルの
    // FPS 欄（既定 24）で 240 フレームへ換算。解像度は素材の実寸。
    expect(
      within(panel).getByText("take1.mp4 — 10.00s, 240 frames (at 24fps), 1280 x 768"),
    ).toBeTruthy();
  });

  it("素材の解像度が不明（0）なら解像度は出さない", async () => {
    const selection = makeSelection();
    const item = { ...selection.selected[0]!, mediaWidth: 0, mediaHeight: 0 };
    renderRetake({ intent: "retake", targetMode: "edit", selection: { ...selection, selected: [item] } });
    const panel = document.querySelector<HTMLElement>(".retake-panel")!;
    expect(within(panel).getByText("take1.mp4 — 10.00s, 240 frames (at 24fps)")).toBeTruthy();
  });

  it("Generate で契約どおりの body が飛ぶ", async () => {
    const user = userEvent.setup();
    const { request } = renderRetake();
    const button = await screen.findByRole("button", { name: "Redo the selected range" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);

    await waitFor(() => expect(chainBody(request)).toBeDefined());
    const body = chainBody(request)!;
    expect(body).toMatchObject({
      prompt: "a cat",
      width: 1280,
      height: 768,
      frame_rate: 24,
      overlap_frames: 3,
      overlap_strength: 0.5,
      clips: [{ num_frames: 113 }],
      retake: {
        video_id: "vid-1",
        // 素材秒 4.0 − 切り出し開始 2.0 = アップロードしたファイルの中で 2.0 秒。
        window_start_sec: 2,
        regenerate_audio: true,
      },
    });
    // 送らないもの（サーバ既定に追随させる / 排他）。
    expect(body).not.toHaveProperty("stage2_window");
    expect(body).not.toHaveProperty("source_video");
    expect(body).not.toHaveProperty("source_audio");
    expect(body).not.toHaveProperty("reference_video_id");
    expect(body.retake).not.toHaveProperty("head_px");
    expect(body.retake).not.toHaveProperty("tail_px");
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

  it("422 RETAKE_VIDEO_NO_AUDIO では赤いカードの代わりに黄色の注意を出す", async () => {
    const user = userEvent.setup();
    renderRetake(RETAKE_INTENT, {
      chainResponse: {
        status: 422,
        body: { error: { code: "RETAKE_VIDEO_NO_AUDIO", message: "no audio", detail: "…" } },
      },
    });
    const button = await screen.findByRole("button", { name: "Redo the selected range" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);

    const note = await screen.findByText(en.edit.retake.noAudioWarning);
    expect(note).toHaveClass("warning-banner", "warning-banner-mild");
    expect(document.querySelector(".error-code")).toBeNull();
  });

  it("手動でタブを開いただけなら案内文だけで、生成ボタンは出ない", () => {
    renderRetake(null);
    expect(screen.getByText(/Right-click the object on the timeline/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Redo the selected range" })).toBeNull();
  });

  // ── ① busy ガード（オーナー目視 2026-08-10） ─────────────────────────────
  it("サーバが busy の間は Generate が押せず、ラベルが busy 表記になる", async () => {
    jobsStub.serverBusy = true;
    renderRetake();
    const button = await screen.findByRole("button", { name: "Busy…" });
    expect(button).toBeDisabled();
    // 撮り直しの通常ラベルは出ていない（= ボタンが 2 つある訳ではない）。
    expect(screen.queryByRole("button", { name: "Redo the selected range" })).toBeNull();
  });

  // ── ④ 幅・高さ ────────────────────────────────────────────────────────
  it("幅・高さは編集でき、送信値もそれに従う（「AviUtl2から取得」は出さない）", async () => {
    const user = userEvent.setup();
    const { request } = renderRetake();
    const panel = document.querySelector<HTMLElement>(".retake-panel")!;
    expect(within(panel).queryByRole("button", { name: /AviUtl2/ })).toBeNull();

    // スライダーは 2 本（幅・高さ）。素材実寸そのままが初期値。
    const sliders = within(panel).getAllByRole("slider").filter((el) => el.tagName === "INPUT");
    expect(sliders.map((el) => (el as HTMLInputElement).value)).toEqual(["1280", "768"]);
    const [widthRange] = sliders as HTMLInputElement[];
    fireEvent.change(widthRange!, { target: { value: "1024" } });

    const button = await screen.findByRole("button", { name: "Redo the selected range" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);
    await waitFor(() => expect(chainBody(request)).toBeDefined());
    expect(chainBody(request)).toMatchObject({ width: 1024, height: 768 });
  });

  // ── ⑤ Stage-2 クリップ長 ──────────────────────────────────────────────
  it("Stage-2 クリップ長は Chained と同じ 15 段で、潜在19フレームなら stage2_window を送る", async () => {
    const user = userEvent.setup();
    const { request } = renderRetake();
    const panel = document.querySelector<HTMLElement>(".retake-panel")!;
    const select = within(panel).getByRole("combobox") as HTMLSelectElement;
    // 文言は `strings.chained.stage2Window.optionTemplate` の直読み（Retake 専用
    // キーは作らない）。§3-165: 目安解像度はエンジン不明＝配信スカラー 40,000 で
    // 計算した 16:9（グリッド 64）。
    expect(en.chained.stage2Window.optionTemplate).toBe("{frames}f ({engine} {width}×{height})");
    expect([...select.options].map((o) => o.textContent)).toEqual([
      "22f (LTX 2.3 1792×1024)",
      "19f (LTX 2.3 1920×1088)",
      "25f (LTX 2.3 1664×960)",
      "28f (LTX 2.3 1600×896)",
      "31f (LTX 2.3 1472×896)",
      "34f (LTX 2.3 1408×832)",
      "37f (LTX 2.3 1344×768)",
      "40f (LTX 2.3 1344×704)",
      "43f (LTX 2.3 1280×704)",
      "46f (LTX 2.3 1216×704)",
      "49f (LTX 2.3 1216×640)",
      "52f (LTX 2.3 1152×640)",
      "55f (LTX 2.3 1088×640)",
      "58f (LTX 2.3 1088×640)",
      "61f (LTX 2.3 1088×576)",
    ]);
    expect(select.value).toBe("standard");

    await user.selectOptions(select, "high_resolution");
    const button = await screen.findByRole("button", { name: "Redo the selected range" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);
    await waitFor(() => expect(chainBody(request)).toBeDefined());
    expect(chainBody(request)).toMatchObject({ stage2_window: "high_resolution" });
  });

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

  // 台帳 §3-280: LTX はプロンプト空欄でも生成でき、空プロンプト理由は出ない。
  it("LTX ではプロンプト空欄でも空プロンプト理由は出ず Generate を押せる（台帳 §3-280）", async () => {
    render(
      <LanguageProvider>
        <ToastProvider>
          <EditScreen
            initialIntent={RETAKE_INTENT}
            prompt=""
            nativeBridge={createBridge()}
            onJobSubmitted={vi.fn()}
            engineLabel="LTX 2.3"
          />
        </ToastProvider>
      </LanguageProvider>,
    );
    const button = await screen.findByRole("button", { name: "Redo the selected range" });
    await waitFor(() => expect(button).toBeEnabled());
    expect(screen.queryByText(en.single.generateReasons.promptEmpty)).toBeNull();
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

  it("❌ を押すと案内状態へ戻り、生成ボタンも消える", async () => {
    const user = userEvent.setup();
    renderRetake();
    await user.click(within(panelOf()).getByRole("button", { name: en.edit.retake.clearButton }));

    expect(within(panelOf()).getByText(en.edit.retake.idle)).toBeTruthy();
    // 素材待ちの案内ではない（＝設定欄も残っていない）。
    expect(within(panelOf()).queryByText(en.edit.retake.awaitingSource)).toBeNull();
    expect(within(panelOf()).queryByRole("combobox")).toBeNull();
    expect(screen.queryByRole("button", { name: "Redo the selected range" })).toBeNull();
  });

  it("🔁 を押すと素材待ちになり、設定は入力値のまま残る（生成ボタンは消える）", async () => {
    const user = userEvent.setup();
    renderRetake();
    // 既定から動かしておく（残っていることを見るため）。
    const fps = within(panelOf()).getByLabelText(en.single.duration.fps);
    fireEvent.change(fps, { target: { value: "30" } });
    await user.selectOptions(within(panelOf()).getByRole("combobox"), "high_resolution");

    await user.click(within(panelOf()).getByRole("button", { name: en.edit.retake.resetSourceButton }));

    expect(within(panelOf()).getByText(en.edit.retake.awaitingSource)).toBeTruthy();
    expect((within(panelOf()).getByLabelText(en.single.duration.fps) as HTMLInputElement).value).toBe("30");
    expect((within(panelOf()).getByRole("combobox") as HTMLSelectElement).value).toBe("high_resolution");
    // 押せるものが無いので生成群は消える（`EditScreen` の `snapshot !== null` ゲート）。
    expect(screen.queryByRole("button", { name: "Redo the selected range" })).toBeNull();
    // 捨てる素材はもう無いので、素材待ちでは 🔁 を出さない（❌ だけ）。
    expect(within(panelOf()).queryByRole("button", { name: en.edit.retake.resetSourceButton })).toBeNull();
    expect(within(panelOf()).getByRole("button", { name: en.edit.retake.clearButton })).toBeTruthy();
  });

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

  it("設定欄の並びは 対象 → 幅 → 高さ → fps → シード → Stage-2（注意はその後ろ）", () => {
    renderRetake();
    const labels = [...panelOf().querySelectorAll(".field-label")].map((el) => el.textContent);
    expect(labels).toEqual([
      en.edit.retake.sourceHeading,
      en.edit.retake.audioHeading,
      en.edit.retake.audioBoth,
      en.edit.retake.audioVideoOnly,
      en.single.size.width,
      en.single.size.height,
      en.single.duration.fps,
      en.single.seed.label,
      en.chained.stage2Window.label,
      en.edit.retake.noticesHeading,
    ]);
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

  it("Strength のスライダーが出て、ラジオと Stage-2 の欄は無い。サンプリングと固定 fps が出る", () => {
    renderH3();
    const panel = within(panelOf());
    expect(panel.getByText(en.edit.retake.audioStrengthLabel)).toBeTruthy();
    expect(panel.getByText(en.edit.retake.audioStrengthHint)).toBeTruthy();
    expect(panelOf().querySelector('input[type="radio"][name="retake-audio"]')).toBeNull();
    expect(panel.queryByText(en.edit.retake.audioBoth)).toBeNull();
    expect(panel.queryByText(en.chained.stage2Window.label)).toBeNull();
    expect(panel.getByText(en.single.sampling.steps)).toBeTruthy();
    const fps = panel.getByRole("spinbutton", { name: en.single.duration.fps }) as HTMLInputElement;
    expect(fps).toBeDisabled();
    expect(fps.value).toBe("24");
    // スライダーの既定は配信の 0.5。
    const strength = panelOf().querySelector<HTMLInputElement>('input[type="range"][max="1"]');
    expect(strength?.value).toBe("0.5");
    expect(strength?.step).toBe("0.05");
    // 音声の注意は H3 版。
    expect(panel.getByText(en.edit.retake.noticeSilentAudioStrength)).toBeTruthy();
    expect(panel.queryByText(en.edit.retake.noticeSilentAudio)).toBeNull();
  });

  it("のりしろは 22／22、文言の数字は下限 73 と格子 17n+5", () => {
    renderH3();
    expect(screen.getByText("The join keeps 22 frames at the front and 22 at the back.")).toBeTruthy();
    expect(screen.getByText(/\(73 frames minimum\./)).toBeTruthy();
    // 5.0 秒の選択を 24fps で 120 → 17n+5 へ切り下げて 107。
    expect(screen.getByTestId("range-band-placement").textContent).toMatch(
      /\(Window lengths are always a multiple of 17, plus 5\.\)$/,
    );
    expect(screen.getByTestId("range-band-readout").textContent).toBe("(a 107-frame window, 4.46s)");
  });

  it("Generate で H3 の形の body が飛ぶ（継ぎ目・Stage-2・regenerate_audio なし、Strength とサンプリングあり）", async () => {
    const user = userEvent.setup();
    const { request } = renderH3();
    const button = await screen.findByRole("button", { name: "Redo the selected range" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);

    await waitFor(() => expect(chainBody(request)).toBeDefined());
    const body = chainBody(request)!;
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
  });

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

  it("Spark-H3 が off なら、同じ条件でも注意文は出ず、body に欄は 1 つも無い", async () => {
    const user = userEvent.setup();
    const { request } = renderH3({}, { ...ACCELERATION_DEFAULTS, sparkH3FullSteps: 10 });
    const button = await screen.findByRole("button", { name: "Redo the selected range" });
    await waitFor(() => expect(button).toBeEnabled());
    expect(screen.queryByText(en.sparkH3Notes.stepsTooFew)).toBeNull();
    expect(screen.queryByText(en.sparkH3Notes.videoTooShort)).toBeNull();
    await user.click(button);
    await waitFor(() => expect(chainBody(request)).toBeDefined());
    const body = chainBody(request)!;
    expect(body).not.toHaveProperty("spark_h3");
    expect(body).not.toHaveProperty("spark_h3_topk_ratio");
    expect(body).not.toHaveProperty("spark_h3_full_steps");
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
