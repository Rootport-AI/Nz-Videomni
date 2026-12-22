import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { ToastProvider } from "../../shell/ToastContext";
import type { GenerationPrefill } from "../../timeline/generationPrefill";
import { EditScreen } from "./EditScreen";

// The Edit screen's own piece: Outpainting's Generate follows the server-busy
// gate. Each panel's behaviour lives in `OutpaintingPanel.test.tsx`,
// `EditScreen.inpaint.test.tsx` and `EditScreen.retake.test.tsx`.
//
// The seed field's ♻ button reads the job ledger through `useJobsContext`
// (stubbed below, exactly as `CommonGenerationFields.test.tsx` does, so no
// `JobsProvider` is needed), and the form hook fetches `GET /loras` through the
// app-wide mock bridge, which resolves harmlessly and is guarded by
// `useLoras`'s own mounted-ref.
//
// The screen now also mounts the shared `jobs/JobLedger`, which reads FOUR more
// members off the same context — hence the fuller stub. An empty `jobs` array
// makes the ledger render its "no jobs yet" line, so the cancel/delete halves
// are never actually invoked; they exist so the destructuring finds them.
//
// `serverBusy` is the one member a test needs to move (the Generate gate), so
// it is read through a mutable box; `vi.hoisted` because the `vi.mock` factory
// is hoisted above this file's own statements.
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

afterEach(() => {
  jobsStub.serverBusy = false;
});

function renderEdit(
  initialIntent?: GenerationPrefill,
  prompt?: string,
  subTabsDisabled?: { retake: boolean; outpainting: boolean; inpainting: boolean; alphaGen: boolean },
) {
  // `EditScreen` は Inpainting のマスク失敗をトーストで出すので、`useToasts`
  // が本番と同じく `ToastProvider` の内側で呼ばれている必要がある（外だと
  // `ToastContext.tsx` が throw する）。本番の入れ子は `AppShell` と同じ。
  return render(
    <LanguageProvider>
      <ToastProvider>
        <EditScreen initialIntent={initialIntent} prompt={prompt} subTabsDisabled={subTabsDisabled} />
      </ToastProvider>
    </LanguageProvider>,
  );
}

/** W0: a routed right-click payload, exactly as `AppShell` builds it (the
 * screen only reads `intent`, but the whole `GenerationPrefill` is what the
 * panels' forms consume, so the fixture is the real shape). */
function prefill(intent: string): GenerationPrefill {
  return {
    intent,
    targetMode: "edit",
    selection: {
      hasRange: true,
      rangeStart: 48,
      rangeEnd: 96,
      selected: [
        {
          layer: 1, frameStart: 0, frameEnd: 120, effectName: "動画ファイル",
          filePath: "C:\\v\\a.mp4", objectName: "a", textContent: null,
          mediaWidth: 1920, mediaHeight: 1080, mediaDurationSec: 5,
        },
      ],
      cursorFrame: 48,
      cursorLayer: 1,
      rate: 30,
      scale: 1,
      sampleRate: 44100,
    },
  };
}

describe("EditScreen sub-tabs — base-model feature scope", () => {
  // 2026-08-31: Outpainting was the one Generate button in the app with no
  // server-busy gate — it stayed pressable while a job ran or a model loaded,
  // and the press came back as a failed job in the ledger. It now follows the
  // same convention as Retake/Create/Chain: the button alone is frozen, the
  // form stays editable, and the label says why.
  it("freezes the Outpainting Generate while the server is busy, with the busy label", () => {
    jobsStub.serverBusy = true;
    renderEdit(prefill("outpaint"), "a wide city street");

    expect(screen.queryByRole("button", { name: /^generate$/i })).not.toBeInTheDocument();
    const button = screen.getByRole("button", { name: /^busy…$/i });
    expect(button).toBeDisabled();
  });
});
