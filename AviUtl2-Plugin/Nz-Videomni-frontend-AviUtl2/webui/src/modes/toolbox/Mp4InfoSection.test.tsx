import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { NativeBridge } from "../../bridge";
import { MOCK_MP4_INFO_COMMENT, createMockBridge } from "../../bridge/mockBridge";
import type { MockBridgeOptions } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en } from "../../i18n/strings";
import h3Chained from "../../recipe/__fixtures__/h3-chained.json";
import ltxSingleT2v from "../../recipe/__fixtures__/ltx-single-t2v.json";
import type { RecipeLoader } from "../../recipe/useRecipeLoad";
import { Mp4InfoSection } from "./Mp4InfoSection";

// §3-164 (2026-09-24): Toolbox › mp4 info. A dropped or picked video's path
// goes to `POST /utils/mp4-info`; the `comment` string is shown verbatim.
// The mock bridge's rule: a path containing "nometa" has no comment, anything
// else answers with `MOCK_MP4_INFO_COMMENT`.

const t = en.toolbox.mp4info;
const MP4_INFO_PATH = "/api/v1/utils/mp4-info";

function isMp4InfoCall(call: unknown[]): boolean {
  return call[0] === "backend.request" && (call[1] as { path?: string } | undefined)?.path === MP4_INFO_PATH;
}

function setup(options: MockBridgeOptions = {}, wrap?: (bridge: NativeBridge) => NativeBridge) {
  const mock = createMockBridge({ delayMs: 0, ...options });
  const requests = vi.spyOn(mock, "request");
  const nativeBridge = wrap ? wrap(mock) : mock;
  const view = render(
    <LanguageProvider>
      <Mp4InfoSection nativeBridge={nativeBridge} />
    </LanguageProvider>,
  );
  return { ...view, requests };
}

function drop(container: HTMLElement, fileName: string) {
  fireEvent.drop(container.querySelector(".mp4info-drop")!, {
    dataTransfer: { files: [new File([], fileName)] },
  });
}

function textarea(): HTMLTextAreaElement {
  return screen.getByRole("textbox", { name: t.resultLabel }) as HTMLTextAreaElement;
}

describe("Mp4InfoSection", () => {
  it("a dropped video shows its comment verbatim and names the file", async () => {
    const { container, requests } = setup();

    drop(container, "clip.mp4");

    await waitFor(() => expect(textarea().value).toBe(MOCK_MP4_INFO_COMMENT));
    expect(screen.getByText(`${t.fileLabel}: clip.mp4`)).toBeInTheDocument();
    expect(screen.queryByRole("status")).toBeNull();
    // The request carries the resolved local path, nothing else.
    const call = requests.mock.calls.find(isMp4InfoCall);
    expect(call?.[1]).toMatchObject({ method: "POST", body: { path: "C:\\Users\\mock\\Downloads\\clip.mp4" } });
  });

  describe("the load button", () => {
    async function show(comment: string, problem: string | null = null) {
      const recipeLoader = { problem: vi.fn(() => problem), load: vi.fn() } satisfies RecipeLoader;
      const nativeBridge = createMockBridge({ delayMs: 0 });
      vi.spyOn(nativeBridge, "request").mockResolvedValue({ status: 200, body: { comment } });
      const { container } = render(
        <LanguageProvider>
          <Mp4InfoSection nativeBridge={nativeBridge} recipeLoader={recipeLoader} />
        </LanguageProvider>,
      );
      expect(screen.queryByRole("button", { name: /^load into/i })).toBeNull();
      drop(container, "clip.mp4");
      return { recipeLoader, button: await screen.findByRole("button", { name: /^load into/i }) };
    }

    it.each([
      ["Single", ltxSingleT2v, "Load into Single"],
      ["Chained", h3Chained, "Load into Chained"],
    ])("names %s from the record and hands it over", async (_name, record, label) => {
      const { recipeLoader, button } = await show(JSON.stringify(record));
      expect(button).toHaveTextContent(label);
      expect(screen.queryByRole("status")).toBeNull();
      fireEvent.click(button);
      expect(recipeLoader.load).toHaveBeenCalledExactlyOnceWith(
        expect.objectContaining({ prompt: record.request.prompt, seed: record.seed_used }),
      );
    });

    it("is off with the reason next to it when the record cannot be loaded", async () => {
      const { button } = await show("Lavf61.1.100", t.loadProblem.unreadable);
      expect(button).toBeDisabled();
      expect(screen.getByRole("status")).toHaveTextContent(t.loadProblem.unreadable);
    });
  });
});
