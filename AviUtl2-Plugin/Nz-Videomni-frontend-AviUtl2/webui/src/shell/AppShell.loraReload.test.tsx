import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { apiClient } from "../api/client";
import type { LoraEntry } from "../api/types";
import { createMockBridge } from "../bridge/mockBridge";
import { en } from "../i18n/strings";
import { AppShell } from "./AppShell";

const row = (name: string, supported: boolean): LoraEntry => ({
  name,
  kind: "style",
  has_thumbnail: false,
  exists: true,
  source: "scan",
  supported,
});

describe("AppShell — Inventory's Reload", () => {
  afterEach(() => vi.restoreAllMocks());

  it("updates the unsupported-LoRA note for a file added or replaced after start-up", async () => {
    let onDisk = [row("Pixar_Toon", true)];
    vi.spyOn(apiClient, "getLoras").mockImplementation(async () => ({ loras: onDisk }));
    const user = userEvent.setup();
    render(<AppShell nativeBridge={createMockBridge({ delayMs: 0 })} />);
    fireEvent.change(await screen.findByPlaceholderText(/describe the video/i), {
      target: { value: "a cat <lora:New_LoRA:1.0>" },
    });
    await user.click(screen.getByRole("tab", { name: "Inventory" }));
    await screen.findByText("Pixar_Toon");
    expect(screen.queryByText(en.single.loraUnsupportedNotice)).not.toBeInTheDocument();

    onDisk = [row("New_LoRA", false)];
    await user.click(screen.getByRole("button", { name: en.inventory.reload }));
    expect(await screen.findByText(en.single.loraUnsupportedNotice)).toBeInTheDocument();

    onDisk = [row("New_LoRA", true)];
    await waitFor(() => expect(screen.getByRole("button", { name: en.inventory.reload })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: en.inventory.reload }));
    await waitFor(() => expect(screen.queryByText(en.single.loraUnsupportedNotice)).not.toBeInTheDocument());
  });
});
