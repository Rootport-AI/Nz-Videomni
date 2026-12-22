import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { NativeBridge } from "../../bridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { ToastProvider } from "../../shell/ToastContext";
import { Toasts } from "../../shell/Toasts";
import { resolveGenerationConstraints } from "../../shell/generationConstraints";
import { en } from "../../i18n/strings";
import type { GenerationPrefill } from "../../timeline/generationPrefill";
import {
  publishInpaintPartialFilter,
  publishInpaintTarget,
  resetInpaintSlots,
} from "../../timeline/inpaintSlots";
import type { SelectionItem, TimelineSelection } from "../../timeline/menuSelection";
import {
  publishRetakeReservation,
  releaseIfSettled,
  rollbackReservedPlacement,
} from "../../timeline/provisionalReservation";
import { EditScreen } from "./EditScreen";
import { ACCELERATION_DEFAULTS } from "../../shell/accelerationSettings";
import type { AccelerationSettings } from "../../shell/accelerationSettings";
import { NAG_OFF } from "../../shell/nagSettings";

/**
 * 台帳 §3-55 Inpainting の通し（画面側）。右クリック 2 種でサブタブが開き →
 * Generate を押すと「マスクを描く → 上げる → 席を取る → `POST /generate`」の
 * 順で動く、までを 1 本のブリッジ越しに見る。`request.mock.calls` がその回の
 * 完全な記録になるので、**順序**も、送っていないことも同じ場所で確かめられる。
 *
 * 窓の算術そのものは `inpaintWindow.test.ts`、フックの規則は
 * `useInpaintForm.test.tsx` が持つ。ここはその 2 つが画面として繋がっていることを見る。
 */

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

const FILE = "C:\\videos\\shot.mp4";
const MASK_FILE = "C:\\masks\\mask_100_241_0001.mp4";

/** 素材 40 秒・リボン 0〜599（20.0 秒 @30fps）・再生窓は素材 2.0〜22.0 秒。 */
function makeItem(overrides: Partial<SelectionItem> = {}): SelectionItem {
  return {
    layer: 3,
    frameStart: 0,
    frameEnd: 599,
    effectName: "動画ファイル",
    filePath: FILE,
    objectName: "shot",
    textContent: null,
    mediaWidth: 1920,
    mediaHeight: 1080,
    mediaDurationSec: 40,
    hasPlaybackRange: true,
    playbackStartSec: 2,
    playbackEndSec: 22,
    ...overrides,
  };
}

function makeSelection(item: SelectionItem = makeItem()): TimelineSelection {
  return {
    hasRange: false,
    rangeStart: 0,
    rangeEnd: 0,
    selected: [item],
    cursorFrame: 0,
    cursorLayer: 0,
    rate: 30,
    scale: 1,
    sampleRate: 44100,
  };
}

function intentFor(intent: string): GenerationPrefill {
  return { intent, targetMode: "edit", selection: makeSelection() };
}

interface BridgeOptions {
  /** `POST /generate` の応答。既定は 202 受理。 */
  generateResponse?: { status: number; body: unknown };
  /** マスク描画を失敗させるコード。 */
  maskError?: string;
  /** プロジェクト（＝部分フィルタとマスク）の解像度。既定は 1920x1080。 */
  project?: { width: number; height: number };
}

function createBridge(options: BridgeOptions = {}) {
  const generateResponse = options.generateResponse ?? {
    status: 202,
    body: { job_id: "job-1", status: "queued", created_at: "2026-09-14T00:00:00Z" },
  };
  const project = options.project ?? { width: 1920, height: 1080 };
  const request = vi.fn(async (method: string, params: unknown): Promise<unknown> => {
    if (method === "getEditInfo") {
      return {
        width: project.width,
        height: project.height,
        rate: 30,
        scale: 1,
        sampleRate: 44100,
        frame: 0,
        layer: 0,
        frameMax: 600,
        layerMax: 100,
      };
    }
    if (method === "backend.uploadFile") {
      const filePath = (params as { filePath?: string }).filePath;
      if (filePath === MASK_FILE) return { status: 200, body: { video_id: "mask-1" } };
      return { status: 200, body: { video_id: "vid-1", trimmed: true } };
    }
    if (method === "timeline.renderMaskVideo") {
      if (options.maskError) {
        const { BridgeError } = await import("../../bridge");
        throw new BridgeError(options.maskError, "forced");
      }
      return { filePath: MASK_FILE, width: project.width, height: project.height, frameCount: 241 };
    }
    if (method === "timeline.getSelection") return makeSelection();
    if (method === "timeline.insertProvisional") {
      return {
        inserted: true,
        layer: 9,
        frame: 100,
        objectName: "x",
        placedLayer: 9,
        placedFrame: 100,
        usedFallback: false,
      };
    }
    if (method === "timeline.updateProvisionalReservation") {
      return { updated: true, placedLayer: 9, placedFrame: 100, usedFallback: false };
    }
    if (method === "timeline.deleteProvisionalByJob") return { deleted: true };
    if (method === "backend.request") {
      const { method: httpMethod, path } = params as { method: string; path: string };
      if (httpMethod === "GET" && path.endsWith("/config")) return { status: 200, body: CONFIG_BODY };
      if (httpMethod === "GET" && path.endsWith("/loras")) return { status: 200, body: { loras: [] } };
      if (httpMethod === "POST" && path.endsWith("/generate")) return generateResponse;
    }
    throw new Error(`unexpected bridge call: ${method} ${JSON.stringify(params)}`);
  });
  return { request, requestWithFiles: vi.fn(), on: vi.fn(() => () => {}) } as unknown as NativeBridge;
}

const CONFIG_BODY = {
  generation_presets: {},
  generation_defaults: { width: 1920, height: 1088, crop_output: null, num_frames: 121, frame_rate: 30, seed: -1 },
  limits: {
    max_width: 4096,
    max_height: 4096,
    max_num_frames: 481,
    max_conditioning_images: 10,
    phase1_max_concurrent_jobs: 1,
    spill_free_frames: {},
    v2v_context_frames_default: 73,
    v2v_context_frames_min: 25,
    v2v_context_frames_max: 145,
    retake_window_min_frames: 73,
    retake_window_max_frames: 169,
    comfort_budgets: { ltx: { outpaint_budget: 42240 } },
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

function renderInpaint(
  intent: GenerationPrefill | null = intentFor("inpaint-mask"),
  options: BridgeOptions = {},
  subTabsDisabled?: { retake: boolean; outpainting: boolean; inpainting: boolean; alphaGen: boolean },
) {
  const nativeBridge = createBridge(options);
  const onJobSubmitted = vi.fn();
  // F3: マスクの失敗はパネルの 1 行ではなくトーストで出る。本番の入れ子
  // （`AppShell`）と同じく `ToastProvider` で包み、スタックそのもの
  // （`shell/Toasts.tsx`）も一緒に出して、実際に読める文字列として確かめる。
  const view = render(
    <LanguageProvider>
      <ToastProvider>
        <EditScreen
          {...(intent ? { initialIntent: intent } : {})}
          prompt="a quiet street"
          nativeBridge={nativeBridge}
          onJobSubmitted={onJobSubmitted}
          engineFamily="ltx"
          {...(subTabsDisabled ? { subTabsDisabled } : {})}
        />
        <Toasts />
      </ToastProvider>
    </LanguageProvider>,
  );
  const request = nativeBridge.request as ReturnType<typeof vi.fn>;
  return { ...view, nativeBridge, request, onJobSubmitted };
}

/** その回に飛んだ `POST /generate` の body。 */
function generateBody(request: ReturnType<typeof vi.fn>): Record<string, unknown> | undefined {
  const call = request.mock.calls.find(
    (c) => c[0] === "backend.request" && (c[1] as { path?: string }).path?.endsWith("/generate") === true,
  );
  return call ? (call[1] as { body: Record<string, unknown> }).body : undefined;
}

/** 両方のスロットを埋める（右クリック 2 回ぶん）。 */
function seedBothSlots(item: SelectionItem = makeItem()) {
  publishInpaintPartialFilter({ layer: 5, frameStart: 100, frameEnd: 340, rate: 30, scale: 1, midpoints: 3 });
  publishInpaintTarget({ item, selection: makeSelection(item) });
}

const panelEl = () => document.querySelector<HTMLElement>(".inpaint-panel")!;

beforeEach(() => {
  resetInpaintSlots();
});

afterEach(async () => {
  releaseIfSettled("job-1");
  publishRetakeReservation(null);
  await rollbackReservedPlacement(createBridge());
  resetInpaintSlots();
  jobsStub.serverBusy = false;
});

describe("EditScreen — Inpainting パネルの中身", () => {
  it("対象動画があれば注記に実寸が出る（1280×768・Stage-2＝2 なら 58px）", () => {
    // 帯幅は Stage-2 で決まる（`VERIFICATION_LOG.md` §105.3 の実測）:
    // 2 × 1280 ÷ 64 ＝ 40、＋18px ＝ 58px。
    seedBothSlots(makeItem({ mediaWidth: 1280, mediaHeight: 768 }));
    renderInpaint();
    const blend = within(panelEl()).getByRole("group", { name: en.edit.inpainting.blend.heading });
    const note = within(blend).getByText(en.edit.inpainting.blend.note(58));
    expect(note.textContent).toContain("58px");
  });

  it("窓が部分フィルタより短ければ注意文を出す（ブロックはしない）", async () => {
    seedBothSlots();
    const { request } = renderInpaint();
    await waitFor(() => expect(request.mock.calls.some(([m]) => m === "backend.uploadFile")).toBe(true));
    const panel = panelEl();
    // 既定（241）は覆っているので出ていない。
    expect(within(panel).queryByText(en.edit.inpainting.windowNotCoveredNote)).toBeNull();

    const user = userEvent.setup();
    const number = within(panel).getAllByRole("spinbutton")[0] as HTMLInputElement;
    await user.clear(number);
    await user.type(number, "121");
    number.blur();
    await waitFor(() =>
      expect(within(panel).getByText(en.edit.inpainting.windowNotCoveredNote)).toBeTruthy(),
    );
    // 注意文であってブロックではない —— Generate はまだ押せる。
    expect(screen.getByRole("button", { name: en.edit.inpainting.generateButton })).not.toBeDisabled();
  });

  it("解像度が一致しなければ実数入りの理由でゲートする（オーナー裁定 D5）", async () => {
    seedBothSlots(makeItem({ mediaWidth: 1280, mediaHeight: 768 }));
    renderInpaint();
    await waitFor(() =>
      expect(
        screen.getByText(en.edit.inpainting.generateReasons.resolutionMismatch(1920, 1080, 1280, 768)),
      ).toBeTruthy(),
    );
    expect(screen.getByRole("button", { name: en.edit.inpainting.generateButton })).toBeDisabled();
  });

  // 台帳 §3-317: 理由の表（`buildInpaintReasonMessages`）に行が無いと、
  // `GenerateReasonsNote` はコードを黙って捨て、「押せないのに理由が出ない」になる。
  it("ネガティブプロンプトが有効で本文が空白だけなら、Generate を押せず Create と同じ理由の行が出る", async () => {
    seedBothSlots();
    render(
      <LanguageProvider>
        <ToastProvider>
          <EditScreen
            initialIntent={intentFor("inpaint-mask")}
            prompt="a quiet street"
            nativeBridge={createBridge()}
            onJobSubmitted={vi.fn()}
            engineFamily="ltx"
            nag={{ ...NAG_OFF, enabled: true, text: "   " }}
          />
        </ToastProvider>
      </LanguageProvider>,
    );
    // 対象動画の読み込みが済めばほかの理由は消えるので、残るのはネガの 1 行だけ。
    await waitFor(() =>
      expect(within(screen.getByRole("note")).getAllByRole("listitem").map((li) => li.textContent)).toEqual([
        en.single.generateReasons.nagNegativeEmpty,
      ]),
    );
    expect(screen.getByRole("button", { name: en.edit.inpainting.generateButton })).toBeDisabled();
  });
});

describe("EditScreen — Inpainting の Generate", () => {
  it("マスク描画 → アップロード → 席 → 送信 の順に動く", async () => {
    seedBothSlots();
    const { request, onJobSubmitted } = renderInpaint();
    await waitFor(() => expect(screen.getByRole("button", { name: en.edit.inpainting.generateButton })).not.toBeDisabled());

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: en.edit.inpainting.generateButton }));
    await waitFor(() => expect(onJobSubmitted).toHaveBeenCalledWith("job-1"));

    const order = request.mock.calls
      .map(([method, params]) => {
        if (method === "backend.uploadFile") {
          return (params as { filePath?: string }).filePath === MASK_FILE ? "uploadMask" : "uploadTarget";
        }
        if (method === "backend.request") {
          const path = (params as { path: string }).path;
          return path.endsWith("/generate") ? "generate" : null;
        }
        if (method === "timeline.renderMaskVideo") return "renderMask";
        if (method === "timeline.insertProvisional") return "reserve";
        return null;
      })
      .filter((name) => name !== null);
    expect(order).toEqual(["uploadTarget", "renderMask", "uploadMask", "reserve", "generate"]);

    // 席は**対象動画のレイヤー**×窓に置く。
    const reserve = request.mock.calls.find(([m]) => m === "timeline.insertProvisional");
    expect(reserve?.[1]).toMatchObject({ materialLayer: 3, materialFrameStart: 100, materialFrameEnd: 340 });

    const body = generateBody(request);
    expect(body).toMatchObject({
      prompt: "a quiet street",
      width: 1920,
      height: 1152,
      num_frames: 241,
      frame_rate: 30,
      reference_video_id: "vid-1",
      inpaint: { mask_video_id: "mask-1", window_start_sec: 3.333 },
    });
    const loras = (body?.loras ?? []) as Array<{ name: string; strength: number }>;
    expect(loras[0]).toEqual({ name: "in-outpainting", strength: 1 });
    // 画角拡張のブロックは載らない（別の機能）。
    expect(body).not.toHaveProperty("outpaint");
  });

  it("マスクが作れなければ席も取らず送信もしない", async () => {
    seedBothSlots();
    const { request, onJobSubmitted } = renderInpaint(intentFor("inpaint-mask"), {
      maskError: "MASK_SEED_INVALID",
    });
    await waitFor(() => expect(screen.getByRole("button", { name: en.edit.inpainting.generateButton })).not.toBeDisabled());

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: en.edit.inpainting.generateButton }));

    // 「もう一度右クリックしてください」が**トースト**で出て、そこで止まる
    // （F3。実機ゲート G9 でパネルの 1 行は見落とされた）。
    await waitFor(() =>
      expect(within(document.querySelector<HTMLElement>(".toast-stack")!).getByText(en.edit.inpainting.seedGone))
        .toBeTruthy(),
    );
    // パネル側には残っていない（案内は 1 か所だけ）。
    expect(within(panelEl()).queryByText(en.edit.inpainting.seedGone)).toBeNull();
    expect(request.mock.calls.some(([m]) => m === "timeline.insertProvisional")).toBe(false);
    expect(generateBody(request)).toBeUndefined();
    expect(onJobSubmitted).not.toHaveBeenCalled();
  });

  it("送信が失敗したら席を巻き戻す", async () => {
    seedBothSlots();
    const { request } = renderInpaint(intentFor("inpaint-mask"), {
      generateResponse: { status: 422, body: { error: { code: "INPAINT_SOURCE_MISMATCH", message: "nope" } } },
    });
    await waitFor(() => expect(screen.getByRole("button", { name: en.edit.inpainting.generateButton })).not.toBeDisabled());

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: en.edit.inpainting.generateButton }));

    await waitFor(() => expect(screen.getByText("INPAINT_SOURCE_MISMATCH")).toBeTruthy());
    // 未バインドの席を idle へ戻す（放置すると以後の生成が永久にブロックされる）。
    await waitFor(() =>
      expect(request.mock.calls.some(([m]) => m === "timeline.deleteProvisionalByJob")).toBe(true),
    );
  });

  it("puts the comfort-ceiling tick on the frames slider (敵対的レビュー M1)", async () => {
    // 快適上限は「助言」だが、**目盛りが無ければ助言にならない**。線は配信値
    // 42,240 を 1920×1152 のキャンバスで割り戻した値で、`DurationField` の
    // `<datalist>` 1 点として出る。
    seedBothSlots();
    renderInpaint();
    const panel = panelEl();
    await waitFor(() => expect(panel.querySelector("datalist option")).not.toBeNull());
    const option = panel.querySelector<HTMLOptionElement>("datalist option")!;
    // floor(1920/32) * floor(1152/32) = 60*36 = 2160 セル → floor(42240/2160) = 19
    // 潜在枚 → 8*(19-1)+1 = 145 フレーム。
    expect(option.value).toBe("145");
    // スライダーがその datalist を参照していなければ、目盛りは描かれない。
    const slider = within(panel).getAllByRole("slider")[0] as HTMLInputElement;
    expect(slider.getAttribute("list")).toBe(panel.querySelector("datalist")!.id);
    expect(slider.getAttribute("list")).toBe("inpaint-comfort-tick");
  });

  it("reports a target with no backing file as a load failure, not as 'loading' (敵対的レビュー m3)", async () => {
    // `filePath: null` の対象は待っても ready にならない。以前は「読み込み中」の
    // まま固まり、理由の行も `sourceUploading` で止まっていた。
    seedBothSlots(makeItem({ filePath: null }));
    const { request } = renderInpaint();
    await waitFor(() =>
      expect(screen.getByText(en.edit.inpainting.generateReasons.sourceUploadFailed)).toBeTruthy(),
    );
    expect(screen.queryByText(en.edit.inpainting.generateReasons.sourceUploading)).toBeNull();
    // 上げようがないので、アップロードは 1 回も走らない。
    expect(request.mock.calls.some(([m]) => m === "backend.uploadFile")).toBe(false);
  });
});


/**
 * 台帳 §1-124 弾 2: MiniMax H3 の Inpainting の通し。配信の `constraints.inpaint`
 * があるとき、同じ 1 押下（マスク描画 → アップロード → 席 → 送信）が H3 の形で動く:
 * 席とジョブの紐づけは **24fps の枚数** `{numFrames: F, genFps: 24}`、窓（マスクの
 * 長さ）はそれをプロジェクト fps へ切り上げで換算した長さ、送る body は
 * `inpaint.source_video_id` あり・`reference_video_id` と固定 LoRA なし・fps 24・
 * キャンバスは 32 の倍数への切り上げ。フックの規則そのものは
 * `useInpaintForm.h3.test.tsx`、換算の境界は `inpaintWindow.test.ts` が持つ。
 */
describe("EditScreen — Inpainting（MiniMax H3・台帳 §1-124 弾 2）", () => {
  // `bridge/mockBridge.ts` の H3 の配信（`constraints`）と同じ値。
  const H3 = resolveGenerationConstraints({
    num_frames: { step: 17, offset: 5, min: 22, max: 481 },
    dimension_multiple: 32,
    frame_rate: { min: 24, max: 24 },
    sampling: {
      num_inference_steps: { min: 1, max: 50, step: 1, default: 20 },
      shift_video: { min: 1, max: 20, step: 0.1, default: 12 },
      shift_audio: { min: 1, max: 20, step: 0.1, default: 3 },
    },
    chain: {
      overlap_frames: 22,
      source_audio: { strength: { min: 0, max: 1, step: 0.05, default: 0.5 } },
    },
    retake: { audio_strength: { min: 0, max: 1, step: 0.05, default: 0.5 } },
    outpaint: {
      audio_strength: { min: 0, max: 1, step: 0.05, default: 0.5 },
      blend_dilation_stage1: { min: 0, max: 15, step: 1, default: 1 },
    },
    inpaint: {
      audio_strength: { min: 0, max: 1, step: 0.05, default: 0.5 },
      blend_dilation_stage1: { min: 0, max: 15, step: 1, default: 1 },
    },
  });

  function renderH3(
    options: BridgeOptions = {},
    acceleration?: AccelerationSettings,
    prompt = "a quiet street",
  ) {
    const nativeBridge = createBridge(options);
    const onJobSubmitted = vi.fn();
    render(
      <LanguageProvider>
        <ToastProvider>
          <EditScreen
            initialIntent={intentFor("inpaint-mask")}
            prompt={prompt}
            nativeBridge={nativeBridge}
            onJobSubmitted={onJobSubmitted}
            engineLabel="MiniMax H3"
            constraints={H3}
            loraAudioHidden
            {...(acceleration ? { acceleration } : {})}
          />
          <Toasts />
        </ToastProvider>
      </LanguageProvider>,
    );
    return { request: nativeBridge.request as ReturnType<typeof vi.fn>, onJobSubmitted };
  }

  // 裁定 113: Spark-H3's steps note shows under Generate, which stays pressable.
  it("Spark-H3: 小さい対象の動画で注意文 B が出て、Generate は押せ、3 つの欄が飛ぶ", async () => {
    // 480x352 の対象・209 フレームは系列の見積もりが 12,288 に届かない
    // （プロジェクトも同じ解像度にして、解像度の不一致の理由を出さない）。
    seedBothSlots(makeItem({ mediaWidth: 480, mediaHeight: 352 }));
    const { request, onJobSubmitted } = renderH3(
      { project: { width: 480, height: 352 } },
      { ...ACCELERATION_DEFAULTS, sparkH3: true },
    );
    const button = screen.getByRole("button", { name: en.edit.inpainting.generateButton });
    await waitFor(() => expect(button).not.toBeDisabled());
    expect(await screen.findByText(en.sparkH3Notes.videoTooShort)).toHaveClass("warning-banner", "warning-banner-mild");
    expect(screen.queryByText(en.sparkH3Notes.stepsTooFew)).toBeNull();
    await userEvent.setup().click(button);
    await waitFor(() => expect(onJobSubmitted).toHaveBeenCalledWith("job-1"));
    expect(generateBody(request)).toMatchObject({ spark_h3: true, spark_h3_topk_ratio: 0.2, spark_h3_full_steps: 2 });
  });

  // 台帳 §3-280: H3 では空・空白のみプロンプトで Generate を押せず、
  // `GenerateReasonsNote` に空プロンプト理由が表示される。
  it.each([
    ["空文字", ""],
    ["空白のみ", "   "],
  ] as const)("プロンプトが%sなら Generate を押せず空プロンプトの理由が出る（台帳 §3-280）", async (_label, badPrompt) => {
    seedBothSlots();
    renderH3({}, undefined, badPrompt);
    await waitFor(() =>
      expect(within(screen.getByRole("note")).getAllByRole("listitem").map((li) => li.textContent)).toEqual([
        en.single.generateReasons.promptEmpty,
      ]),
    );
    expect(screen.getByRole("button", { name: en.edit.inpainting.generateButton })).toBeDisabled();
  });
});
