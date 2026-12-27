import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ReactNode } from "react";
import { createMockBridge } from "../../bridge/mockBridge";
import { LanguageProvider, useLanguage } from "../../i18n/LanguageContext";
import { JobsProvider } from "../../jobs/JobsContext";
import { ToastProvider } from "../../shell/ToastContext";
import {
  PREFILL_FPS_POLICY_STORAGE_KEY,
  PREFILL_SIZE_POLICY_STORAGE_KEY,
  PrefillPolicyProvider,
} from "../../shell/PrefillPolicyContext";
import { ShowNoteProvider } from "../../shell/NoteArea";
import { holdAnswers, serveLargeSizeLimits } from "../../test/bridgeHelpers";
import { dispatchCreateCommand, resetCreateLiveCommands } from "../../timeline/createLiveCommands";
import type { TimelineSelection } from "../../timeline/menuSelection";
import { SingleScreen } from "./SingleScreen";

// §1-6 拡張 (2026-08-01): 右クリック#2「IC-LoRA参照動画」も、V2V(#1)と同じように
// リボンの範囲だけを切り出してアップロードする。実機症状は「321フレーム素材の
// 31〜120フレームのリボンでIC-LoRAを実行すると、参照が元動画の1〜90フレームに
// なる」で、原因はフル尺のままアップロードしていたこと（パイプラインはファイル
// 先頭から frame_cap 分を読む）。
//
// ここは配線テスト: `SingleScreen` の `prefillMaterial` の受け手（台帳 §1-114 で
// 作り直しなしのライブ経路になった）が `decideSourceTrim` の判定を
// `referenceVideo.uploadPath` のクエリとして渡していることを、実際の
// `SingleScreen` レンダリング越しに固定する。判定そのものの網羅は
// `timeline/sourceTrim.test.ts`（純関数）側。

/** Stands in for the settings panel's language toggle. */
function JapaneseButton() {
  const { setLang } = useLanguage();
  return <button onClick={() => setLang("ja")}>日本語</button>;
}

function Providers({ children, nativeBridge }: { children: ReactNode; nativeBridge: ReturnType<typeof createMockBridge> }) {
  return (
    <LanguageProvider>
      <JapaneseButton />
      <ToastProvider>
        <PrefillPolicyProvider>
          <ShowNoteProvider showNote={() => {}}>
            <JobsProvider nativeBridge={nativeBridge}>{children}</JobsProvider>
          </ShowNoteProvider>
        </PrefillPolicyProvider>
      </ToastProvider>
    </LanguageProvider>
  );
}

/** A #2 selection whose ribbon covers the WHOLE backing file: 121 inclusive
 * frames @30fps ≈ 4.033s of a 4s file, and no playback range reported. Every
 * `decideSourceTrim` guard resolves to "no trim". */
function selectionWholeFile(filePath: string): TimelineSelection {
  return {
    hasRange: true,
    rangeStart: 0,
    rangeEnd: 120,
    selected: [
      {
        layer: 1,
        frameStart: 0,
        frameEnd: 120,
        effectName: "動画ファイル",
        filePath,
        objectName: "a",
        textContent: null,
        mediaWidth: 1280,
        mediaHeight: 720,
        mediaDurationSec: 4,
      },
    ],
    cursorFrame: 0,
    cursorLayer: 1,
    rate: 30,
    scale: 1,
    sampleRate: 44100,
  };
}

/**
 * The owner's real-hardware repro, as a fixture: a 321-frame source at 30fps
 * (10.7s) whose ribbon is frames 31..120 — 90 inclusive frames = 3.0s starting
 * at 1.0s on the source's own time axis. The played window (1.0s..4.0s) matches
 * the ribbon exactly, so `min(span, window)` yields 3.000 either way.
 */
function selectionRibbon31to120(filePath: string): TimelineSelection {
  const base = selectionWholeFile(filePath);
  const item = base.selected[0]!;
  return {
    ...base,
    selected: [
      {
        ...item,
        frameStart: 30,
        frameEnd: 119,
        mediaDurationSec: 10.7,
        hasPlaybackRange: true,
        playbackStartSec: 1.0,
        playbackEndSec: 4.0,
      },
    ],
  };
}

afterEach(() => {
  vi.restoreAllMocks();
  resetCreateLiveCommands();
  window.localStorage.clear();
});

/** Waits until Create's body is mounted (`SingleScreen` shows a loading hint
 * until `/config` resolves). */
async function waitForCreate() {
  await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
}

function mountCreate(
  options: { reactStrictMode?: boolean } = {},
  nativeBridge = createMockBridge({ delayMs: 0 }),
) {
  const requestSpy = vi.spyOn(nativeBridge, "request");
  const rendered = render(
    <Providers nativeBridge={nativeBridge}>
      <SingleScreen
        prompt="a cat riding a skateboard"
        baseUrl={null}
        nativeBridge={nativeBridge}
        highlightedJobId={null}
        onJobSubmitted={() => {}}
        controlLora={null}
        setControlLora={() => {}}
        controlLoraNames={new Set()}
      />
    </Providers>,
    options,
  );
  return { ...rendered, nativeBridge, requestSpy };
}

async function renderCreate() {
  const rendered = mountCreate();
  await waitForCreate();
  return rendered;
}

function prefillReferenceVideo(selection: TimelineSelection) {
  act(() => {
    dispatchCreateCommand({ type: "prefillMaterial", intent: "reference-video", selection });
  });
}

/** The `backend.uploadFile` calls seen so far, as `[method, params]` pairs.
 * Structurally typed on just `mock.calls` so it needs no `MockInstance` generics. */
function uploadCalls(spy: { mock: { calls: unknown[][] } }): unknown[][] {
  return spy.mock.calls.filter((call) => call[0] === "backend.uploadFile");
}

describe("SingleScreen — #2 reference-video ribbon trim (§1-6 拡張)", () => {
  it("R1: passes both trim parameters as toFixed(3) strings for a ribbon that is a window into a longer file", async () => {
    const { requestSpy } = await renderCreate();
    prefillReferenceVideo(selectionRibbon31to120("C:\\v\\ref.mp4"));

    await waitFor(() => expect(uploadCalls(requestSpy).length).toBeGreaterThan(0), { timeout: 5_000 });
    expect(requestSpy).toHaveBeenCalledWith("backend.uploadFile", {
      kind: "video",
      filePath: "C:\\v\\ref.mp4",
      query: { trim_start_sec: "1.000", trim_duration_sec: "3.000" },
    });
  });
});

describe("SingleScreen — the reasons for a right-click's resolution", () => {
  it("are shown in the screen's language, also after switching it", async () => {
    await renderCreate();
    prefillReferenceVideo(selectionWholeFile("C:\\v\\ref.mp4"));

    expect(
      screen.getByText(
        "Set from the selected material's resolution, 1280×720 / Rounded to a multiple of 128 for IC-LoRA",
      ),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "日本語" }));
    expect(
      screen.getByText("選択素材の解像度 1280×720 に合わせて決定 / IC-LoRAのため128の倍数に丸め"),
    ).toBeInTheDocument();
  });
});

describe("SingleScreen — a command sent while /config is still loading", () => {
  it("is kept and applied exactly once when Create mounts", async () => {
    // Strict Mode subscribes twice; the kept command must reach only the first.
    const { requestSpy } = mountCreate({ reactStrictMode: true });
    expect(screen.queryByRole("button", { name: /^generate$/i })).not.toBeInTheDocument();
    prefillReferenceVideo(selectionWholeFile("C:\\v\\early.mp4"));

    await waitForCreate();
    await waitFor(() => expect(uploadCalls(requestSpy)).toHaveLength(1), { timeout: 5_000 });
    expect(uploadCalls(requestSpy)[0]![1]).toMatchObject({ kind: "video", filePath: "C:\\v\\early.mp4" });
  });
});

/** A #2 selection whose ribbon is about 1 s long (30 inclusive frames @30fps)
 * and covers the whole backing file — short enough that the seeded Frames
 * lands well below the form's default. */
function selectionOneSecond(filePath: string): TimelineSelection {
  const base = selectionWholeFile(filePath);
  const item = base.selected[0]!;
  return { ...base, rangeEnd: 29, selected: [{ ...item, frameEnd: 29, mediaDurationSec: 1 }] };
}

// 2026-11-01 (台帳 §1-114 G-7, ruling B): a right-click whose Frames seed
// would strand a keyframe asks with the right-click wording ("Adjust the frame
// count automatically?"). Cancel restores Frames only — the material is
// attached either way.
describe("SingleScreen — right-click shrink confirmation wording (§1-114 G-7)", () => {
  it("a #2 seed that strands a keyframe raises the prefill-worded modal; cancel restores Frames and the reference video is still uploaded", async () => {
    // The fps axis on `material` (the size axis already defaults to it), so no
    // async `project` overwrite re-applies Frames during the test.
    window.localStorage.setItem(PREFILL_FPS_POLICY_STORAGE_KEY, "material");
    const { requestSpy } = await renderCreate();
    const frames = () => document.querySelector<HTMLInputElement>("input[type=number][step='8']")!;
    const framesBefore = frames().value;

    // Two keyframes: the first at 0, the second at the rounded midpoint of
    // the timeline.
    fireEvent.click(screen.getByRole("button", { name: /add keyframe/i }));
    fireEvent.click(screen.getByRole("button", { name: /add keyframe/i }));

    prefillReferenceVideo(selectionOneSecond("C:\\v\\short.mp4"));

    expect(await screen.findByRole("heading", { name: "Adjust the frame count automatically?" })).toBeInTheDocument();
    expect(screen.queryByText("Shorten duration?")).not.toBeInTheDocument();
    expect(Number(frames().value)).toBeLessThan(Number(framesBefore));

    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: /^cancel$/i }));

    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(frames().value).toBe(framesBefore);
    // The material went in regardless of the answer (ruling B).
    await waitFor(() => expect(uploadCalls(requestSpy).length).toBeGreaterThan(0), { timeout: 5_000 });
    expect(uploadCalls(requestSpy)[0]![1]).toMatchObject({ kind: "video", filePath: "C:\\v\\short.mp4" });
  });
});

// 台帳 §1-114: the `project` overwrite of a right-click runs off an async
// `getEditInfo`. Two quick right-clicks can see the answers arrive out of
// order; only the newest right-click's answer may land.
describe("SingleScreen — prefillMaterial `project` overwrite (台帳 §1-114)", () => {
  it("drops a late getEditInfo answer from an older right-click", async () => {
    window.localStorage.setItem(PREFILL_SIZE_POLICY_STORAGE_KEY, "project");
    window.localStorage.setItem(PREFILL_FPS_POLICY_STORAGE_KEY, "project");
    const nativeBridge = createMockBridge({ delayMs: 0 });
    const original = nativeBridge.request.bind(nativeBridge);
    const pending: Array<(value: unknown) => void> = [];
    vi.spyOn(nativeBridge, "request").mockImplementation(((method: string, params: unknown) => {
      if (method === "getEditInfo") {
        return new Promise((resolve) => {
          pending.push((value) => resolve(value as never));
        });
      }
      return (original as (m: string, p: unknown) => Promise<unknown>)(method, params);
    }) as typeof nativeBridge.request);
    render(
      <Providers nativeBridge={nativeBridge}>
        <SingleScreen
          prompt="a cat riding a skateboard"
          baseUrl={null}
          nativeBridge={nativeBridge}
          highlightedJobId={null}
          onJobSubmitted={() => {}}
          controlLora={null}
          setControlLora={() => {}}
          controlLoraNames={new Set()}
        />
      </Providers>,
    );
    await waitForCreate();
    const width = () => (within(document.body).getByRole("slider", { name: /width/i }) as HTMLInputElement).value;

    const selection = selectionWholeFile("C:\\i\\a.png");
    act(() => {
      dispatchCreateCommand({ type: "prefillMaterial", intent: "image-to-video", selection });
    });
    await waitFor(() => expect(pending).toHaveLength(1));
    act(() => {
      dispatchCreateCommand({ type: "prefillMaterial", intent: "image-to-video", selection });
    });
    await waitFor(() => expect(pending).toHaveLength(2));

    // The newer right-click's answer arrives first and lands…
    await act(async () => {
      pending[1]!({ width: 1024, height: 512, rate: 30, scale: 1 });
    });
    await waitFor(() => expect(width()).toBe("1024"));
    // …and the older one, arriving last, is ignored.
    await act(async () => {
      pending[0]!({ width: 640, height: 384, rate: 30, scale: 1 });
    });
    expect(width()).toBe("1024");
  });
});

/** An image of the given size, selected on the timeline. */
function selectionImage(mediaWidth: number, mediaHeight: number): TimelineSelection {
  const base = selectionWholeFile("C:\\i\\a.png");
  return { ...base, selected: [{ ...base.selected[0]!, effectName: "画像ファイル", mediaWidth, mediaHeight }] };
}

function prefillImage(selection: TimelineSelection) {
  act(() => {
    dispatchCreateCommand({ type: "prefillMaterial", intent: "image-to-video", selection });
  });
}

const sizeSlider = (name: RegExp) => (screen.getByRole("slider", { name }) as HTMLInputElement).value;
const referenceReady = () => screen.findByAltText("Reference video", undefined, { timeout: 5_000 });

describe("SingleScreen — a reference video under the `project` size policy", () => {
  it.each([
    { order: "the project's size first", methods: ["getEditInfo", "backend.uploadFile"] },
    { order: "the upload first", methods: ["backend.uploadFile", "getEditInfo"] },
  ])("rounds the project's 1080 up to 1152, and says so ($order)", async ({ methods }) => {
    window.localStorage.setItem(PREFILL_SIZE_POLICY_STORAGE_KEY, "project");
    serveLargeSizeLimits();
    const nativeBridge = createMockBridge({ delayMs: 0, editInfo: { width: 1920, height: 1080 } });
    const { release } = holdAnswers(nativeBridge, methods);
    const landed: Record<string, () => Promise<unknown>> = {
      getEditInfo: async () => {
        await screen.findByText(/^Set from the project settings/);
        // Already on the 128 grid, whether or not the upload has finished.
        expect(sizeSlider(/height/i)).toBe("1152");
      },
      "backend.uploadFile": referenceReady,
    };
    mountCreate({}, nativeBridge);
    await waitForCreate();
    prefillReferenceVideo(selectionWholeFile("C:\\v\\ref.mp4"));

    for (const method of methods) {
      release(method);
      await landed[method]!();
    }

    expect(sizeSlider(/width/i)).toBe("1920");
    expect(sizeSlider(/height/i)).toBe("1152");
    expect(
      screen.getByText("Set from the project settings, 1920×1080 / Rounded to a multiple of 128 for IC-LoRA"),
    ).toBeInTheDocument();
  });
});

describe("SingleScreen — the multiple named for an image's resolution is the one the form is on", () => {
  const cases = [
    // On the 64 grid already, so only the 128 grid moves it.
    { width: 1280, height: 704, alone: "", referenced: " / Rounded to a multiple of 128 for IC-LoRA", rounded: "768" },
    {
      width: 1280,
      height: 720,
      alone: " / Rounded to a multiple of 64",
      referenced: " / Rounded to a multiple of 128 for IC-LoRA",
      rounded: "768",
    },
    // The mock's 1088 limit is 1024 on the 128 grid.
    {
      width: 1920,
      height: 1080,
      alone: " / Rounded to a multiple of 64",
      referenced: " / Rounded to a multiple of 128 for IC-LoRA / Limited to the maximum, 1920×1024",
      rounded: "1024",
    },
  ];
  const reasons = (size: { width: number; height: number }, rest: string) =>
    `Set from the selected material's resolution, ${size.width}×${size.height}${rest}`;

  it.each(cases)("$width×$height sent while a reference video is attached", async (size) => {
    await renderCreate();
    prefillReferenceVideo(selectionWholeFile("C:\\v\\ref.mp4"));
    await referenceReady();
    prefillImage(selectionImage(size.width, size.height));

    expect(await screen.findByText(reasons(size, size.referenced))).toBeInTheDocument();
    expect(sizeSlider(/height/i)).toBe(size.rounded);
  });

  it.each(cases)("$width×$height sent first, the reference video attached afterwards", async (size) => {
    await renderCreate();
    prefillImage(selectionImage(size.width, size.height));
    expect(await screen.findByText(reasons(size, size.alone))).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Choose reference video…" }));
    await referenceReady();

    await waitFor(() => expect(sizeSlider(/height/i)).toBe(size.rounded));
    expect(screen.getByText(reasons(size, size.referenced))).toBeInTheDocument();
  });
});
