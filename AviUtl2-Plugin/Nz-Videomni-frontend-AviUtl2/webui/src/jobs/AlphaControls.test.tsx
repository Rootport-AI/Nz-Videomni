import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ReactElement } from "react";
import type { ApiClient } from "../api/client";
import type { AlphaChromaRequestBody, AlphaOutputResponse, AlphaThresholds, JobResponse } from "../api/types";
import { LanguageProvider } from "../i18n/LanguageContext";
import { en } from "../i18n/strings";
import { AlphaControls } from "./AlphaControls";
import type { AlphaControlsProps } from "./AlphaControls";

/**
 * Alpha Gen 第 3 弾（出口）: the card's ✂🪣色💾🔁 row, the threshold slider and
 * its number fields (Docs/ALPHAGEN_DESIGN.md §10.2 / §10.3). The preview and
 * the 🎞 insert are `JobCard`'s (see `JobCard.alpha.test.tsx`).
 */
const t = en.jobs.alpha;
const BASE = "http://127.0.0.1:18620";

function alphaJob(overrides: Partial<JobResponse> = {}): JobResponse {
  return {
    job_id: "job-alpha-1",
    status: "completed",
    progress: 1,
    current_step: null,
    total_steps: null,
    stage: null,
    clip: null,
    clip_count: null,
    is_v2v: false,
    joined: false,
    alpha: { rgba: null, chroma: {} },
    created_at: "2026-10-15T00:00:00Z",
    started_at: "2026-10-15T00:00:01Z",
    completed_at: "2026-10-15T00:00:09Z",
    error: null,
    request: {},
    result: {
      video_url: "/api/v1/jobs/job-alpha-1/video",
      duration_seconds: 5,
      resolution: "1280x768",
      file_size_bytes: 1024,
      generation_time_seconds: 8,
      seed_used: 1,
      output_path: "/out/output.mp4",
      metadata_path: "/out/metadata.json",
    },
    ...overrides,
  };
}

function answer(kind: "rgba" | "chroma", thresholds: Partial<AlphaThresholds>, color: string | null): AlphaOutputResponse {
  return {
    job_id: "job-alpha-1",
    kind,
    color,
    transparent_threshold: thresholds.transparent_threshold ?? 7,
    opaque_threshold: thresholds.opaque_threshold ?? 248,
    path: kind === "rgba" ? "outputs/job-alpha-1/rgba.mov" : `outputs/job-alpha-1/chroma_${color}.mp4`,
    reused: false,
  };
}

/** An `ApiClient` whose two exit calls echo the body back as the server would. */
function fakeApi() {
  const exportAlphaRgba = vi.fn(async (_id: string, body?: Partial<AlphaThresholds>) => answer("rgba", body ?? {}, null));
  const exportAlphaChroma = vi.fn(async (_id: string, body: AlphaChromaRequestBody) =>
    answer("chroma", body, body.color),
  );
  const apiClient = { exportAlphaRgba, exportAlphaChroma } as unknown as ApiClient;
  return { apiClient, exportAlphaRgba, exportAlphaChroma };
}

function renderControls(props: Partial<AlphaControlsProps> & { apiClient: ApiClient }) {
  const onViewChange = vi.fn();
  const onBusyChange = vi.fn();
  const ui = (p: Partial<AlphaControlsProps>): ReactElement => (
    <LanguageProvider>
      <AlphaControls
        job={alphaJob()}
        baseUrl={BASE}
        onViewChange={onViewChange}
        onBusyChange={onBusyChange}
        {...props}
        {...p}
      />
    </LanguageProvider>
  );
  const view = render(ui({}));
  return { ...view, onViewChange, onBusyChange, rerenderWith: (p: Partial<AlphaControlsProps>) => view.rerender(ui(p)) };
}

const cut = () => screen.getByRole("button", { name: t.cut });
const bucket = () => screen.getByRole("button", { name: t.bucket });
const colorSelect = () => screen.getByRole("combobox", { name: t.colorLabel });
const save = () => screen.getByRole("button", { name: t.download });
const reset = () => screen.getByRole("button", { name: t.reset });
const transparentField = () => screen.getByRole("spinbutton", { name: new RegExp(t.transparentThreshold) });
const opaqueField = () => screen.getByRole("spinbutton", { name: new RegExp(t.opaqueThreshold) });

function setField(field: HTMLElement, value: string) {
  fireEvent.change(field, { target: { value } });
  fireEvent.blur(field);
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("AlphaControls — ✂", () => {
  it("POSTs the current thresholds and switches to the transparent view with the 💾 note", async () => {
    const { apiClient, exportAlphaRgba } = fakeApi();
    const { onViewChange } = renderControls({ apiClient });
    expect(onViewChange).toHaveBeenLastCalledWith("matte", null);
    fireEvent.click(cut());
    await screen.findByText(t.downloadHint);
    expect(exportAlphaRgba).toHaveBeenCalledWith("job-alpha-1", { transparent_threshold: 7, opaque_threshold: 248 });
    await waitFor(() =>
      expect(onViewChange).toHaveBeenLastCalledWith("rgba", {
        thresholds: { transparent_threshold: 7, opaque_threshold: 248 },
        color: null,
      }),
    );
  });
});

describe("AlphaControls — 🪣 and the color", () => {
  it("same color and thresholds: nothing; a new color alone: nothing until 🪣; same color, new thresholds: made again", async () => {
    const { apiClient, exportAlphaChroma } = fakeApi();
    const { onViewChange } = renderControls({ apiClient });
    // A press while an output is being made is ignored: wait for the button each time.
    const bucketReady = () => waitFor(() => expect(bucket()).toBeEnabled());
    fireEvent.click(bucket());
    await waitFor(() => expect(onViewChange).toHaveBeenLastCalledWith("chroma", expect.anything()));
    await bucketReady();
    fireEvent.click(bucket());
    await act(async () => {});
    expect(exportAlphaChroma).toHaveBeenCalledTimes(1);

    fireEvent.change(colorSelect(), { target: { value: "blue" } });
    await act(async () => {});
    expect(exportAlphaChroma).toHaveBeenCalledTimes(1);
    fireEvent.click(bucket());
    await waitFor(() => expect(exportAlphaChroma).toHaveBeenCalledTimes(2));
    expect(exportAlphaChroma).toHaveBeenLastCalledWith("job-alpha-1", expect.objectContaining({ color: "blue" }));
    await bucketReady();

    setField(transparentField(), "0");
    setField(opaqueField(), "255");
    fireEvent.click(bucket());
    await waitFor(() => expect(exportAlphaChroma).toHaveBeenCalledTimes(3));
    expect(exportAlphaChroma).toHaveBeenLastCalledWith("job-alpha-1", {
      color: "blue",
      transparent_threshold: 0,
      opaque_threshold: 255,
    });
  });
});

describe("AlphaControls — 💾", () => {
  it("even when job.alpha says the MOV exists, 💾 POSTs first (the server decides) and the URL uses the answer's thresholds", async () => {
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    // The server reuses the file it has: `reused: true`, made with 7 / 248.
    const exportAlphaRgba = vi.fn(async () => ({ ...answer("rgba", {}, null), reused: true }));
    const apiClient = { exportAlphaRgba, exportAlphaChroma: vi.fn() } as unknown as ApiClient;
    const { onViewChange } = renderControls({
      apiClient,
      job: alphaJob({ alpha: { rgba: { transparent_threshold: 7, opaque_threshold: 248 }, chroma: {} } }),
    });
    fireEvent.click(save());
    expect(click).not.toHaveBeenCalled(); // not before the answer
    await waitFor(() => expect(click).toHaveBeenCalledTimes(1));
    expect(exportAlphaRgba).toHaveBeenCalledTimes(1);
    expect((click.mock.contexts[0] as HTMLAnchorElement).href).toBe(
      `${BASE}/api/v1/jobs/job-alpha-1/alpha/rgba?v=7-248`,
    );
    await waitFor(() =>
      expect(onViewChange).toHaveBeenLastCalledWith("rgba", {
        thresholds: { transparent_threshold: 7, opaque_threshold: 248 },
        color: null,
      }),
    );
  });
});

describe("AlphaControls — 🔁, busy and failure", () => {
  it("while making, the five controls are disabled and 作成中 shows; the card hears busy true then false", async () => {
    let resolve: (value: AlphaOutputResponse) => void = () => {};
    const exportAlphaRgba = vi.fn(
      () =>
        new Promise<AlphaOutputResponse>((r) => {
          resolve = r;
        }),
    );
    const apiClient = { exportAlphaRgba, exportAlphaChroma: vi.fn() } as unknown as ApiClient;
    const { onBusyChange } = renderControls({ apiClient });
    fireEvent.click(cut());
    expect(await screen.findByText(t.busy)).toBeInTheDocument();
    for (const control of [cut(), bucket(), colorSelect(), save(), reset()]) expect(control).toBeDisabled();
    expect(onBusyChange).toHaveBeenLastCalledWith(true);
    await act(async () => {
      resolve(answer("rgba", {}, null));
    });
    expect(screen.queryByText(t.busy)).not.toBeInTheDocument();
    for (const control of [cut(), bucket(), colorSelect(), save(), reset()]) expect(control).toBeEnabled();
    expect(onBusyChange).toHaveBeenLastCalledWith(false);
  });
});

describe("AlphaControls — the number fields", () => {
  it("transparent is held to 0..opaque, opaque to transparent..255, rounded on blur; equal is allowed", () => {
    const { apiClient } = fakeApi();
    renderControls({ apiClient });
    setField(transparentField(), "300");
    expect(transparentField()).toHaveValue(248);
    setField(transparentField(), "-5");
    expect(transparentField()).toHaveValue(0);
    setField(transparentField(), "12.6");
    expect(transparentField()).toHaveValue(13);
    setField(opaqueField(), "999");
    expect(opaqueField()).toHaveValue(255);
    setField(opaqueField(), "1");
    expect(opaqueField()).toHaveValue(13);
    expect(screen.getByRole("slider", { name: t.opaqueThreshold })).toHaveValue("13");
  });
});
