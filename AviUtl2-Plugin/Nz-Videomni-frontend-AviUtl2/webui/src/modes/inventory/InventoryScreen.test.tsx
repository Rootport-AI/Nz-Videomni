import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import { createApiClient } from "../../api/client";
import { createMockBridge } from "../../bridge/mockBridge";
import type { MockBridgeOptions } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { JobsProvider } from "../../jobs/JobsContext";
import { ToastProvider, useToasts } from "../../shell/ToastContext";
import { InventoryScreen } from "./InventoryScreen";

const BASE_URL = "http://127.0.0.1:18620";

function setup(overrides: MockBridgeOptions = {}) {
  const mockBridge = createMockBridge({ delayMs: 0, ...overrides });
  const apiClient = createApiClient(mockBridge);
  return { mockBridge, apiClient };
}

function Wrapper({ apiClient, children }: { apiClient: ReturnType<typeof createApiClient>; children: ReactNode }) {
  return (
    <LanguageProvider>
      <ToastProvider>
        <JobsProvider apiClient={apiClient} intervalMs={20}>
          {children}
        </JobsProvider>
      </ToastProvider>
    </LanguageProvider>
  );
}

/** Renders a small harness exposing the latest toast messages alongside the
 * screen, so tests can assert on the "added to prompt" / reload toasts
 * without threading a separate render pass. */
function renderInventory(props: {
  apiClient: ReturnType<typeof createApiClient>;
  prompt?: string;
  onPromptChange?: (value: string) => void;
}) {
  const onPromptChange = props.onPromptChange ?? vi.fn();

  function ToastPeek() {
    const { toasts } = useToasts();
    return (
      <ul data-testid="toast-peek">
        {toasts.map((t) => (
          <li key={t.id}>{t.message}</li>
        ))}
      </ul>
    );
  }

  const utils = render(
    <Wrapper apiClient={props.apiClient}>
      <InventoryScreen
        prompt={props.prompt ?? ""}
        onPromptChange={onPromptChange}
        baseUrl={BASE_URL}
        apiClient={props.apiClient}
        reloadLoras={() => props.apiClient.reloadLoras()}
      />
      <ToastPeek />
    </Wrapper>,
  );
  return { ...utils, onPromptChange };
}

describe("InventoryScreen — LoRA browser", () => {
  it("clicking a style card appends a default-strength tag to the prompt and shows a toast", async () => {
    const { apiClient } = setup();
    const user = userEvent.setup();
    const { onPromptChange } = renderInventory({ apiClient, prompt: "a cat riding a skateboard" });

    await user.click((await screen.findByText("Pixar_Toon")).closest("button")!);

    expect(onPromptChange).toHaveBeenCalledWith("a cat riding a skateboard <lora:Pixar_Toon:1.0:1.0>");
    expect(await screen.findByText(/added <lora:pixar_toon:1\.0:1\.0>/i)).toBeInTheDocument();
  });

  it("clicking a style card that's already tagged is a no-op (no onPromptChange call)", async () => {
    const { apiClient } = setup();
    const user = userEvent.setup();
    const { onPromptChange } = renderInventory({
      apiClient,
      prompt: "a cat <lora:Pixar_Toon:0.7> riding a skateboard",
    });

    await user.click((await screen.findByText("Pixar_Toon")).closest("button")!);

    expect(onPromptChange).not.toHaveBeenCalled();
  });
});
