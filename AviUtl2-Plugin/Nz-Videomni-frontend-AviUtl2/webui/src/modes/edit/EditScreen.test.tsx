import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { ToastProvider } from "../../shell/ToastContext";
import type { GenerationPrefill } from "../../timeline/generationPrefill";
import { EditScreen } from "./EditScreen";

// 2026-08-09: the Edit tab was promoted from a disabled mock to a real mode,
// and gained a sub-tab row of its own (Retake / Outpainting / Inpainting).
// Inpainting was the mock here until 2026-09-14 (台帳 §3-55), when it grew a
// panel of its own and the mock arm left `EditSubTabs`' types altogether — so
// ALL THREE sub-tabs are live on a base model with no restrictions now. These
// tests cover the SKELETON only: order, the switch, and the deliberate ABSENCE
// of `role="tabpanel"` (7 existing app-level test files take
// `getByRole("tabpanel")` in the singular). The Outpainting panel's own
// behaviour lives in `OutpaintingPanel.test.tsx`, Inpainting's in
// `EditScreen.inpaint.test.tsx`.
//
// Outpainting (2026-08-09) turned that panel from a placeholder into a real
// form, which brought two of its dependencies into this file's render tree:
// the seed field's ♻ button reads the job ledger through `useJobsContext`
// (stubbed below, exactly as `CommonGenerationFields.test.tsx` and the
// GenerationForm tests do, so no `JobsProvider` is needed), and the form hook
// fetches `GET /loras` through the app-wide mock bridge, which resolves
// harmlessly and is guarded by `useLoras`'s own mounted-ref.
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
 * screen only reads `intent`, but the whole `GenerationPrefill` is what W2/W3's
 * panels will consume, so the fixture is the real shape). */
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

// §3-98 P5 / §3-102 — the sub-tab half of the base-model feature scope.
//
// Until the Retake/End source 開通, LTX 2.5 declared BOTH `retake` and
// `outpaint`, so `disabledModesFor`'s `needsAnyOf` greyed the whole Edit TAB and
// no sub-tab was ever reachable to grey. That made the tab-level rule look as
// though it covered this case; it did so by accident. The moment ONE of the two
// opens, the tab goes live and the other sub-tab has to grey on its own.
//
// These tests therefore drive the prop directly rather than through a base
// model: the state they describe is not reachable from any fixture yet, and the
// translation from a server feature name to these booleans is tested where it
// lives (`shell/featureScope.test.ts`'s `editSubTabsDisabledFor`).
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
