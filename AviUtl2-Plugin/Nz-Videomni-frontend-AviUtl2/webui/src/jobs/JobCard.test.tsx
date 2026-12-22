import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ReactElement } from "react";
import type { JobResponse } from "../api/types";
import type { NativeBridge } from "../bridge";
import { createMockBridge } from "../bridge/mockBridge";
import { createApiClient } from "../api/client";
import { LanguageProvider } from "../i18n/LanguageContext";
import { recordSourceLocation, resetSourceLocationMap } from "../timeline/sourceLocationMap";
import { markJobInserted, resetProvisionalReservation } from "../timeline/provisionalReservation";
import { JobCard } from "./JobCard";
import { ShowNoteProvider } from "../shell/NoteArea";
import type { ShowNote } from "../shell/NoteArea";
import type { JobCardProps } from "./JobCard";

/** A native bridge stub for the Insert flow. `downloadVideo` returns a fake
 * path and `insertMediaForJob` a fake replaced position, unless `failDownload`
 * is set (to exercise the error state). Every call is recorded so tests can
 * assert the native side was / wasn't invoked. */
function stubBridge({ failDownload = false }: { failDownload?: boolean } = {}) {
  const request = vi.fn((method: string) => {
    if (method === "backend.downloadVideo") {
      return failDownload ? Promise.reject(new Error("disk full")) : Promise.resolve({ filePath: "C:/tmp/out.mp4" });
    }
    // The per-clip 🎞 insert now goes through the single replace-insert RPC.
    if (method === "timeline.insertMediaForJob")
      return Promise.resolve({ ok: true, mode: "replaced", layer: 1, frame: 0, usedFallback: false });
    if (method === "timeline.insertMedia") return Promise.resolve({ inserted: true, layer: 1, frame: 0, usedFallback: false });
    return Promise.resolve({});
  });
  const bridge = { request, requestWithFiles: vi.fn(), on: vi.fn(() => () => {}) } as unknown as NativeBridge;
  return { bridge, request };
}

/** `JobCard` calls `useStrings()`, so every render needs a `LanguageProvider`
 * ancestor. */
function renderWithLanguage(ui: ReactElement) {
  return render(<LanguageProvider>{ui}</LanguageProvider>);
}

/** A minimal `completed` job with a result video, enough for the preview
 * to render. */
function completedJob(): JobResponse {
  return {
    job_id: "job-abcdef12",
    status: "completed",
    progress: 1,
    current_step: null,
    total_steps: null,
    stage: null,
    clip: null,
    clip_count: null,
    is_v2v: false,
    joined: false,
    created_at: "2026-07-17T00:00:00Z",
    started_at: "2026-07-17T00:00:01Z",
    completed_at: "2026-07-17T00:00:09Z",
    error: null,
    request: {},
    result: {
      video_url: "/api/v1/jobs/job-abcdef12/video",
      duration_seconds: 2,
      resolution: "384x256",
      file_size_bytes: 1024,
      generation_time_seconds: 8,
      seed_used: 1,
      output_path: "/out/job-abcdef12.mp4",
      metadata_path: "/out/job-abcdef12.json",
    },
  };
}

const noop = () => {};

function renderCard(props: Partial<JobCardProps> & { job: JobResponse }) {
  return renderWithLanguage(
    <JobCard baseUrl="http://127.0.0.1:18620" isCancelling={false} isDeleting={false} onCancel={noop} onDelete={noop} {...props} />,
  );
}

describe("JobCard autoOpenPreview (U-R1 MJ-4, fixed)", () => {
  it("does NOT auto-open when the job is already completed at mount, even with autoOpenPreview set", () => {
    // Regression case: re-rendering/remounting a card for a job that
    // finished earlier (e.g. a ledger refresh) must not yank a
    // user-closed preview back open. Only an *observed transition* into
    // `completed` should open it (see the next test).
    renderCard({ job: completedJob(), autoOpenPreview: true });
    expect(document.querySelector("video")).toBeNull();
    expect(screen.getByRole("button", { name: /preview/i })).toBeInTheDocument();
  });
});

describe("JobCard Insert cycle (③)", () => {
  it("after a ✅ reset, re-inserting calls timeline.insertMediaForJob but NOT backend.downloadVideo (reuses the remembered path)", async () => {
    const { bridge, request } = stubBridge();
    renderCard({ job: completedJob(), nativeBridge: bridge });

    // First insert: download + the single replace-insert (two calls).
    fireEvent.click(screen.getByRole("button", { name: /^insert$/i }));
    const inserted = await screen.findByRole("button", { name: /^inserted$/i });
    expect(request).toHaveBeenCalledTimes(2);
    expect(request.mock.calls.filter((c) => c[0] === "backend.downloadVideo")).toHaveLength(1);

    // ✅ -> idle reset (no bridge call).
    fireEvent.click(inserted);
    expect(request).toHaveBeenCalledTimes(2);

    // Re-insert (🎞️): skips the download (remembered path reused) and only
    // calls timeline.insertMediaForJob, so AviUtl2's still-open file is never
    // re-downloaded over.
    fireEvent.click(screen.getByRole("button", { name: /^insert$/i }));
    await screen.findByRole("button", { name: /^inserted$/i });
    expect(request.mock.calls.filter((c) => c[0] === "backend.downloadVideo")).toHaveLength(1);
    expect(request.mock.calls.filter((c) => c[0] === "timeline.insertMediaForJob")).toHaveLength(2);
  });
});

/** Drives the mock bridge through a real V2V chain job to completion so the
 * joined flow runs against a realistic `is_v2v: true` completed job. */
async function completedV2VJob(bridge: ReturnType<typeof createMockBridge>): Promise<JobResponse> {
  const apiClient = createApiClient(bridge);
  const accepted = await apiClient.generateChain({
    prompt: "continue this video",
    width: 512,
    height: 320,
    frame_rate: 24,
    seed: -1,
    overlap_frames: 3,
    overlap_strength: 0.5,
    clips: [{ num_frames: 49 }],
    source_video: { video_id: "mock-video-1", context_frames: 25 },
  });
  let job = await apiClient.getJob(accepted.job_id);
  for (let i = 0; i < 20 && job.status !== "completed"; i += 1) job = await apiClient.getJob(accepted.job_id);
  if (job.status !== "completed") throw new Error("mock V2V job never completed");
  return job;
}

describe("JobCard joined insert (I6, JOIN_FEATURE_RESEARCH.md §4.5)", () => {
  beforeEach(() => {
    resetSourceLocationMap();
  });

  it("joined 🎞 inserts at the source tail − trim on the frontmost layer, then removes the marker", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    const apiClient = createApiClient(bridge);
    const job = await completedV2VJob(bridge);
    // Source [0,299] @ projectFps 30 = 10.0s; join trims 7.0s (default 120f@24fps
    // -> 5.0s tail -> mock 12-5). kept 3.0s -> head = 300 - round(3*30) = 210.
    // Frontmost layer = getEditInfo.layerMax (100) + 1 = 101.
    recordSourceLocation(job.job_id, {
      layer: 2,
      frameStart: 0,
      frameEnd: 299,
      filePath: "C:\\src.mp4",
      rate: 30,
      scale: 1,
    });

    renderCard({ job, nativeBridge: bridge, apiClient });
    fireEvent.click(screen.getByRole("button", { name: /join with source/i }));
    await screen.findByRole("button", { name: /^unjoin$/i });
    // Wait for the JobCard's showingJoined state to propagate (the preview swaps
    // to /joined) before inserting, so the 🎞 click takes the joined branch.
    await waitFor(() =>
      expect(document.querySelector("video")?.getAttribute("src")).toContain("/joined"),
    );

    const spy = vi.spyOn(bridge, "request");
    fireEvent.click(screen.getByRole("button", { name: /^insert$/i }));
    await screen.findByRole("button", { name: /^inserted$/i });

    // Joined download (not the plain per-clip output).
    expect(
      spy.mock.calls.some((c) => c[0] === "backend.downloadVideo" && (c[1] as { joined?: boolean }).joined === true),
    ).toBe(true);
    // Positioned insertMedia at the resolved slot.
    const insertCall = spy.mock.calls.find((c) => c[0] === "timeline.insertMedia");
    expect(insertCall?.[1]).toMatchObject({ layer: 101, frame: 210 });
    // Provisional marker auto-removed, source location released.
    expect(
      spy.mock.calls.some(
        (c) => c[0] === "timeline.deleteProvisionalByJob" && (c[1] as { jobId?: string }).jobId === job.job_id,
      ),
    ).toBe(true);
    // The reservation-backed replace-insert is NEVER used for a joined clip.
    expect(spy.mock.calls.some((c) => c[0] === "timeline.insertMediaForJob")).toBe(false);
  });

  it("degrades to a position-less joined insert when no source location is recorded", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    const apiClient = createApiClient(bridge);
    const job = await completedV2VJob(bridge);
    // No recordSourceLocation -> the position can't be resolved.

    renderCard({ job, nativeBridge: bridge, apiClient });
    fireEvent.click(screen.getByRole("button", { name: /join with source/i }));
    await screen.findByRole("button", { name: /^unjoin$/i });
    await waitFor(() =>
      expect(document.querySelector("video")?.getAttribute("src")).toContain("/joined"),
    );

    const spy = vi.spyOn(bridge, "request");
    fireEvent.click(screen.getByRole("button", { name: /^insert$/i }));
    await screen.findByRole("button", { name: /^inserted$/i });

    const insertCall = spy.mock.calls.find((c) => c[0] === "timeline.insertMedia");
    expect(insertCall).toBeDefined();
    // Position-less: no layer/frame passed -> native's cursor placement.
    expect((insertCall?.[1] as { layer?: number }).layer).toBeUndefined();
    expect((insertCall?.[1] as { frame?: number }).frame).toBeUndefined();
  });
});

describe("JobCard Y3 W2 shared ✅ (non-symmetric: manual stays local, W2 shares)", () => {
  // The shared inserted-store is module-level; reset it so each case starts clean.
  beforeEach(() => {
    resetProvisionalReservation();
  });

  it("a W2 filePath prime lets a ✅→🎞 re-insert reuse the file (no re-download)", async () => {
    const { bridge, request } = stubBridge();
    renderCard({ job: completedJob(), nativeBridge: bridge });

    // W2 marks it inserted WITH the already-downloaded path (no bridge call here).
    act(() => markJobInserted("job-abcdef12", "C:/w2-out.mp4"));
    const inserted = await screen.findByRole("button", { name: /^inserted$/i });
    // No download happened from the mark itself.
    expect(request.mock.calls.filter((c) => c[0] === "backend.downloadVideo")).toHaveLength(0);

    // ✅ -> idle reset (clears the shared flag).
    fireEvent.click(inserted);
    const idle = screen.getByRole("button", { name: /^insert$/i });

    // Re-insert (🎞): the W2-primed remembered path is reused, so backend
    // .downloadVideo is NEVER called — only the replace-insert runs.
    fireEvent.click(idle);
    await screen.findByRole("button", { name: /^inserted$/i });
    expect(request.mock.calls.filter((c) => c[0] === "backend.downloadVideo")).toHaveLength(0);
    expect(request.mock.calls.filter((c) => c[0] === "timeline.insertMediaForJob")).toHaveLength(1);
  });

  it("does NOT overwrite an in-progress manual insert (⏳ downloading) when W2 marks the same job", async () => {
    // A bridge whose download never resolves, so the manual insert parks at ⏳.
    const request = vi.fn((method: string) => {
      if (method === "backend.downloadVideo") return new Promise(() => {}); // hangs forever
      if (method === "timeline.insertMediaForJob")
        return Promise.resolve({ ok: true, mode: "replaced", layer: 1, frame: 0 });
      return Promise.resolve({});
    });
    const bridge = { request, requestWithFiles: vi.fn(), on: vi.fn(() => () => {}) } as unknown as NativeBridge;

    renderCard({ job: completedJob(), nativeBridge: bridge });
    const insertBtn = screen.getByRole("button", { name: /^insert$/i });

    // Manual 🎞: download hangs -> the card is stuck at ⏳ (downloading), disabled.
    fireEvent.click(insertBtn);
    await waitFor(() => expect(insertBtn).toBeDisabled());
    expect(insertBtn).toHaveTextContent("⏳");

    // A same-job W2 mark arrives mid-flight: the guard must NOT stomp the ⏳ into
    // ✅ — the in-progress manual insert owns the state until it settles.
    act(() => markJobInserted("job-abcdef12", "C:/w2-out.mp4"));
    expect(screen.queryByRole("button", { name: /^inserted$/i })).toBeNull();
    expect(insertBtn).toHaveTextContent("⏳");
  });
});

describe("JobCard 🎞 cursor-insert fallback note (layer_max+1 retreat)", () => {
  beforeEach(() => {
    resetProvisionalReservation();
  });

  /** A bridge whose replace-insert returns `mode:"inserted"` at layer 11 with the
   * given `usedFallback`. */
  function fallbackBridge(usedFallback: boolean) {
    const request = vi.fn((method: string) => {
      if (method === "backend.downloadVideo") return Promise.resolve({ filePath: "C:/tmp/out.mp4" });
      if (method === "timeline.insertMediaForJob")
        return Promise.resolve({ ok: true, mode: "inserted", layer: 11, frame: 0, usedFallback });
      return Promise.resolve({});
    });
    return { request, requestWithFiles: vi.fn(), on: vi.fn(() => () => {}) } as unknown as NativeBridge;
  }

  function renderWithNote(bridge: NativeBridge, showNote: ShowNote) {
    return render(
      <LanguageProvider>
        <ShowNoteProvider showNote={showNote}>
          <JobCard
            job={completedJob()}
            baseUrl="http://127.0.0.1:18620"
            isCancelling={false}
            isDeleting={false}
            onCancel={noop}
            onDelete={noop}
            nativeBridge={bridge}
          />
        </ShowNoteProvider>
      </LanguageProvider>,
    );
  }

  it("shows the frontmost-layer warning note (1-based layer) when the insert retreated", async () => {
    const showNote = vi.fn<ShowNote>();
    renderWithNote(fallbackBridge(true), showNote);
    fireEvent.click(screen.getByRole("button", { name: /^insert$/i }));
    await screen.findByRole("button", { name: /^inserted$/i });
    expect(showNote).toHaveBeenCalledTimes(1);
    expect(showNote).toHaveBeenCalledWith("warning", expect.stringMatching(/frontmost layer 12/));
  });
});
