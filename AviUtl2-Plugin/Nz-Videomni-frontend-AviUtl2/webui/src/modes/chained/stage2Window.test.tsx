/**
 * §1-14/§3-57 — the Chain screen's stage-2 window opt-in ("finishing pass step")
 * and the comfortable-resolution warning, at both the hook and the rendered-UI
 * level.
 *
 * The geometry itself (token table, preset numbers, the advance-vs-length
 * conversion) is pinned in `shell/tokenBudget.test.ts` against the same table
 * the backend uses. This file is about the FORM behaviour built on top: what
 * gets sent, what blocks Generate, and what the user actually reads on screen.
 */
import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { ReactNode } from "react";
import type { AppConfig } from "../../api/types";
import { createMockBridge } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en } from "../../i18n/strings";
import { JobsProvider } from "../../jobs/JobsContext";
import { ToastProvider } from "../../shell/ToastContext";
import { PrefillPolicyProvider } from "../../shell/PrefillPolicyContext";
import { ShowNoteProvider } from "../../shell/NoteArea";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import { ChainedScreen } from "./ChainedScreen";
import { useChainForm } from "./useChainForm";

function setup(config: AppConfig = FALLBACK_APP_CONFIG) {
  const mockBridge = createMockBridge({ delayMs: 0 });
  const { result } = renderHook(() =>
    useChainForm(config, "a cat riding a skateboard", { nativeBridge: mockBridge }),
  );
  return { result, mockBridge };
}

describe("useChainForm — stage2Window", () => {
  it("sends the field once the user opts into the shorter step", () => {
    const { result } = setup();
    act(() => result.current.setStage2Window("high_resolution"));
    expect(result.current.stage2Window).toBe("high_resolution");
    expect(result.current.buildRequest().stage2_window).toBe("high_resolution");
  });
});

describe("useChainForm — chainWindowOverBudget (§1-14 advisory)", () => {
  it("turns on for a resolution over the budget, and off again on the shorter step", () => {
    const { result } = setup();
    act(() => {
      result.current.setWidth(1216);
      result.current.setHeight(1664);
    });
    // 1216x1664 on the standard window = 43,472 tokens > 40,000.
    expect(result.current.chainWindowOverBudget).toBe(true);
    act(() => result.current.setStage2Window("high_resolution"));
    // ...and 37,544 on the shorter one.
    expect(result.current.chainWindowOverBudget).toBe(false);
  });
});

// ── the served budget + the slider guides (2026-08-12) ──────────────────────
// Only the HOOK can be given a different budget: `ChainedScreen` reads its
// config through `useConfig()` (the app-wide bridge), which has no per-render
// injection point — so everything about a NON-default budget is asserted here,
// through `setup(config)`, and the rendered tests below stay on the default.
describe("useChainForm — the served comfort budget", () => {
  function withBudget(budget: number): AppConfig {
    return {
      ...FALLBACK_APP_CONFIG,
      limits: { ...FALLBACK_APP_CONFIG.limits, chain_comfort_token_budget: budget },
    };
  }

  it("moves the warning line with the served budget", () => {
    const { result } = setup(withBudget(15_000));
    // 1280x768 on standard = 21,120 tokens: comfortable at 40,000, not at 15,000.
    expect(result.current.chainWindowOverBudget).toBe(true);
  });
});

// §3-165: the dropdown label names the recommended 16:9 size at the SAME
// budget and grid the slider guides use, tagged with the loaded engine's name.
describe("useChainForm — stage2WindowLabel (§3-165)", () => {
  const template = en.chained.stage2Window.optionTemplate;

  it("follows the engine's served chain budget for the weight class (LTX 2.5 4bit = 46,376)", () => {
    const mockBridge = createMockBridge({ delayMs: 0 });
    const { result } = renderHook(() =>
      useChainForm(FALLBACK_APP_CONFIG, "p", {
        nativeBridge: mockBridge,
        engineFamily: "ltx25",
        weightClass: "4bit",
        engineLabel: "LTX 2.5",
      }),
    );
    expect(result.current.stage2WindowLabel("standard", template)).toBe("22f (LTX 2.5 1920×1088)");
    expect(result.current.stage2WindowLabel("w46", template)).toBe("46f (LTX 2.5 1344×768)");
    expect(result.current.stage2WindowLabel("w61", template)).toBe("61f (LTX 2.5 1152×640)");
  });

  it("moves onto the 128 grid while a reference video is active (§1-15)", async () => {
    const mockBridge = createMockBridge({ delayMs: 0 });
    const { result } = renderHook(() =>
      useChainForm(FALLBACK_APP_CONFIG, "p", { nativeBridge: mockBridge, engineLabel: "LTX 2.3" }),
    );
    expect(result.current.stage2WindowLabel("w46", template)).toBe("46f (LTX 2.3 1216×704)");
    await act(async () => {
      await result.current.referenceVideo.uploadPath("C:\\v\\ref.mp4", "ref.mp4");
    });
    await waitFor(() => expect(result.current.isReferenceActive).toBe(true));
    expect(result.current.stage2WindowLabel("w46", template)).toBe("46f (LTX 2.3 1152×768)");
  });
});

describe("useChainForm — contextFramesTooLongForWindow (the V2V 422 pre-block)", () => {
  it("blocks Generate for a 145-frame carry-over on the shorter step, once a source is attached", async () => {
    const { result } = setup();
    await act(async () => {
      await result.current.attachSourceByPath("C:\\v\\clip.mp4", "clip.mp4");
    });
    await waitFor(() => expect(result.current.sourceVideo.state.status).toBe("ready"));

    act(() => result.current.setContextFrames(145));
    // Still fine on the standard window (the server's own cap is 145).
    expect(result.current.validityReasons).not.toContain("contextFramesTooLongForWindow");

    act(() => result.current.setStage2Window("high_resolution"));
    expect(result.current.validityReasons).toContain("contextFramesTooLongForWindow");
    expect(result.current.isValid).toBe(false);

    // 137 is the documented ceiling and must pass.
    act(() => result.current.setContextFrames(137));
    expect(result.current.validityReasons).not.toContain("contextFramesTooLongForWindow");
  });
});

// ── rendered UI ─────────────────────────────────────────────────────────────
function Providers({ children, nativeBridge }: { children: ReactNode; nativeBridge: ReturnType<typeof createMockBridge> }) {
  return (
    <LanguageProvider>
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

function renderChain() {
  const nativeBridge = createMockBridge({ delayMs: 0 });
  const rendered = render(
    <Providers nativeBridge={nativeBridge}>
      <ChainedScreen
        prompt="a cat riding a skateboard"
        baseUrl={null}
        nativeBridge={nativeBridge}
        highlightedJobId={null}
        onJobSubmitted={() => {}}
        controlLoraNames={new Set()}
        engineLabel="LTX 2.3"
      />
    </Providers>,
  );
  return { ...rendered, nativeBridge };
}

// ── the guides drawn on the width/height sliders (2026-08-12) ───────────────
// The mock backend's own ceiling is 1920x1088, which is EXACTLY the shorter
// step's recommended pair — so these tests also cover the "a guide may sit on
// the very end of the range" case that the closed-interval draw condition
// exists for. Positions in `%` are never asserted: jsdom computes no layout,
// so only the pixel values carried in `data-marker-value` are checkable here
// (the visual alignment is an owner gate on real hardware).

describe("ChainedScreen — the over-budget advisory", () => {
  function setSize(container: HTMLElement, width: number, height: number) {
    const fields = container.querySelectorAll<HTMLElement>(".size-field-stack .field");
    fireEvent.change(fields[0]!.querySelector<HTMLInputElement>('input[type="range"]')!, {
      target: { value: String(width) },
    });
    fireEvent.change(fields[1]!.querySelector<HTMLInputElement>('input[type="range"]')!, {
      target: { value: String(height) },
    });
  }

  it("states the slowdown as ONE sentence on the default step, without blocking Generate", async () => {
    const { container } = renderChain();
    await screen.findByText(/^clip 1$/i, {}, { timeout: 5_000 });

    // 1920x1088 on the standard step = 44,880 tokens > 40,000. §3-165 removed
    // the "switch to 19" nudge: the banner is the slowdown sentence alone.
    setSize(container, 1920, 1088);
    const banner = await screen.findByText(en.chained.stage2Window.overBudgetWarning);
    expect(banner.textContent).toBe(en.chained.stage2Window.overBudgetWarning);
    // §1-14: advisory, never a gate.
    expect(screen.getByRole("button", { name: en.chained.generateButton })).toBeEnabled();
  });
});
