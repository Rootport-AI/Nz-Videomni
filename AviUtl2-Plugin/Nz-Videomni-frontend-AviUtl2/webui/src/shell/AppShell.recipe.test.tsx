import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { apiClient, createApiClient } from "../api/client";
import type { GenerateChainRequest, GenerateRequest } from "../api/types";
import { TIMELINE_MENU_INVOKED_EVENT } from "../bridge";
import type { ResultOf } from "../bridge";
import { createMockBridge } from "../bridge/mockBridge";
import type { MockBridge } from "../bridge/mockBridge";
import { en } from "../i18n/strings";
import h3Chained from "../recipe/__fixtures__/h3-chained.json";
import h3Single from "../recipe/__fixtures__/h3-single.json";
import h3SinglePiH3 from "../recipe/__fixtures__/h3-single-pih3.json";
import ltxChained from "../recipe/__fixtures__/ltx-chained.json";
import ltxSingleA2v from "../recipe/__fixtures__/ltx-single-a2v.json";
import ltxSingleLora from "../recipe/__fixtures__/ltx-single-lora.json";
import ltxSingleT2v from "../recipe/__fixtures__/ltx-single-t2v.json";
import serverDefaults from "../recipe/__fixtures__/server-defaults.json";
import { resetCreateLiveCommands } from "../timeline/createLiveCommands";
import { resetExtractObjectAudioChain } from "../timeline/extractObjectAudio";
import {
  getChainDirty,
  getReservationState,
  getSingleHasMaterial,
  resetProvisionalReservation,
} from "../timeline/provisionalReservation";
import { readStoredAcceleration } from "./accelerationSettings";
import { AppShell } from "./AppShell";

// Toolbox › mp4 info → Single / Chained, end to end through the fixture server.
// The records are real `metadata.json` files (`recipe/__fixtures__`).

type User = ReturnType<typeof userEvent.setup>;

const t = en.toolbox.mp4info;
const TIMEOUT = { timeout: 5_000 };

interface VideoRecord {
  seed_used: number;
  models: { base_model: string };
  request: object;
}

const panel = () => screen.getByRole("tabpanel");
const promptBox = () => screen.getByPlaceholderText<HTMLTextAreaElement>(/describe the video/i);
const LOADED = /^Loaded the generation conditions/;
const loadedNote = (more = LOADED) => screen.findByText((text) => LOADED.test(text) && more.test(text), {}, TIMEOUT);
const dialog = (kind: keyof typeof en.dialogs) => screen.findByRole("dialog", { name: en.dialogs[kind].title }, TIMEOUT);
const answer = async (user: User, kind: keyof typeof en.dialogs, button: string) =>
  user.click(within(await dialog(kind)).getByRole("button", { name: button }));

/** The app on `baseModel`, with a server whose mp4 info answers `record`. */
async function setup(record: object, baseModel = "LTX23") {
  const mock = createMockBridge({ delayMs: 0 });
  const inner = mock.request.bind(mock) as (method: string, params: unknown) => Promise<unknown>;
  let shown = record;
  const request = vi.fn(async (method: string, params: unknown): Promise<unknown> =>
    (params as { path?: string } | undefined)?.path === "/api/v1/utils/mp4-info"
      ? { status: 200, body: { comment: JSON.stringify(shown) } }
      : inner(method, params),
  );
  const bridge: MockBridge = { ...mock, request: request as unknown as MockBridge["request"], emit: mock.emit.bind(mock) };
  const user = userEvent.setup();
  render(<AppShell nativeBridge={bridge} apiClient={createApiClient(bridge)} />);
  await screen.findByRole("button", { name: /^generate$/i }, TIMEOUT);
  const select = (await screen.findByRole("combobox", { name: /base model/i })) as HTMLSelectElement;
  await waitFor(() => expect(select.value).toBe("LTX23"));
  if (baseModel !== "LTX23") {
    await user.selectOptions(select, baseModel);
    await waitFor(() => {
      expect(select.value).toBe(baseModel);
      expect(select).toBeEnabled();
    }, TIMEOUT);
  }

  /** Drops a video on the mp4 info card and waits for its load button. */
  const openVideo = async (next: object = record) => {
    shown = next;
    await user.click(screen.getByRole("tab", { name: "Toolbox" }));
    await user.click(screen.getByRole("tab", { name: en.toolbox.subTabs.mp4info }));
    fireEvent.drop(document.querySelector(".mp4info-drop")!, {
      dataTransfer: { files: [new File([], "clip.mp4")] },
    });
    await waitFor(() =>
      expect(screen.getByRole<HTMLTextAreaElement>("textbox", { name: t.resultLabel }).value).toBe(JSON.stringify(next)),
    );
    const button = screen.getByRole("button", { name: /^load into/i });
    await waitFor(() => expect(button).toBeEnabled(), TIMEOUT);
    return button;
  };
  const goTo = (tab: RegExp) => user.click(screen.getByRole("tab", { name: tab }));
  return { bridge, request, user, openVideo, goTo };
}

/** Attaches a reference video on the visible Single screen. */
async function attachReferenceVideo(user: User) {
  await user.click(within(panel()).getByText(/reference video \(ic-lora\)/i, { selector: "summary" }));
  await user.click(await within(panel()).findByRole("button", { name: "Choose reference video…" }, TIMEOUT));
  await within(panel()).findByRole("button", { name: "Change reference video…" }, TIMEOUT);
}

function cursorSelection(): ResultOf<"timeline.getSelection"> {
  return {
    hasRange: false,
    rangeStart: 0,
    rangeEnd: 0,
    selected: [],
    cursorFrame: 100,
    cursorLayer: 3,
    rate: 30,
    scale: 1,
    sampleRate: 44100,
  };
}

function videoSelection(): ResultOf<"timeline.getSelection"> {
  return {
    ...cursorSelection(),
    selected: [
      {
        layer: 1,
        frameStart: 0,
        frameEnd: 120,
        effectName: "動画ファイル",
        filePath: "C:\\v\\a.mp4",
        objectName: "a",
        textContent: null,
        mediaWidth: 1280,
        mediaHeight: 720,
        mediaDurationSec: 4,
      },
    ],
  };
}

function audioSelection(): ResultOf<"timeline.getSelection"> {
  const [video] = videoSelection().selected;
  return {
    ...cursorSelection(),
    selected: [{ ...video!, effectName: "音声ファイル", filePath: "C:\\a\\voice.wav", mediaWidth: 0, mediaHeight: 0 }],
  };
}

function imageSelection(): ResultOf<"timeline.getSelection"> {
  const [video] = videoSelection().selected;
  return {
    ...cursorSelection(),
    selected: [{ ...video!, effectName: "画像ファイル", filePath: "C:\\i\\a.png", mediaDurationSec: 0 }],
  };
}

/** Records what the screens submit; the request never settles. */
function captureSubmits() {
  const single = vi.spyOn(apiClient, "generate").mockImplementation(() => new Promise(() => {}));
  const chain = vi.spyOn(apiClient, "generateChain").mockImplementation(() => new Promise(() => {}));
  const generate = async (user: User) => {
    const button = await screen.findByRole("button", { name: /^generate$/i }, TIMEOUT);
    await waitFor(() => expect(button).toBeEnabled(), TIMEOUT);
    await user.click(button);
  };
  return {
    single: async (user: User): Promise<GenerateRequest> => {
      await generate(user);
      await waitFor(() => expect(single).toHaveBeenCalled(), TIMEOUT);
      return single.mock.lastCall![0];
    },
    chain: async (user: User): Promise<GenerateChainRequest> => {
      await generate(user);
      await waitFor(() => expect(chain).toHaveBeenCalled(), TIMEOUT);
      return chain.mock.lastCall![0];
    },
  };
}

describe("AppShell — loading a recorded video's conditions", () => {
  beforeEach(() => {
    window.localStorage.clear();
    resetProvisionalReservation();
    resetCreateLiveCommands();
    resetExtractObjectAudioChain();
  });
  afterEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
  });

  describe("round trip: the screen sends the recorded request again", () => {
    // What is not compared, by name. A field that drops out unnoticed fails.
    /** Materials: never loaded. */
    const MATERIALS = [
      "conditioning_images",
      "references",
      "reference_video_id",
      "source_video",
      "source_audio",
      "end_source",
    ];
    const CLIP_MATERIALS = ["conditioning_images", "references", "source_audio"];
    /** Settings that do not change the picture, or only fit it to the VRAM. */
    const OWN_SETTINGS = [
      "block_swap_prefetch",
      "keep_resident",
      "keep_resident_embeddings",
      "fused_gguf_dequant_kernel",
      "keep_reference_latents",
      "keep_text_conditioning",
      "te_combined_read",
      "embed_mp4_metadata",
      "vram16_mode",
      "dynamic_prompts_enabled",
      "dynamic_prompts_link_seed",
      "dynamic_prompts_write_template",
    ];
    /** Fixed by the server; the screen has no such field for this video. */
    const LTX_STEPS = ["num_inference_steps"];
    const PI_H3_SAMPLING = ["num_inference_steps", "shift_video", "shift_audio"];
    /** Single sends a video with sound as a one-clip chain, and as a plain
     * request until the sound is attached again. */
    const ONE_CLIP_CHAIN = [
      "clips",
      "retake",
      "latent_anchor",
      "overlap_frames",
      "overlap_strength",
      "overlap_pixel_frames",
      "chunked_upsample",
      "stage2_window",
    ];

    function comparable(request: object, excluded: readonly string[]): unknown {
      const { clips, ...rest } = request as Record<string, unknown> & { clips?: object[] };
      const without = (value: object, names: readonly string[]) =>
        Object.fromEntries(Object.entries(value).filter(([key]) => !names.includes(key)));
      const kept = without(clips ? { ...rest, clips: clips.map((clip) => without(clip, CLIP_MATERIALS)) } : rest, excluded);
      // An omitted optional field and a recorded null are the same.
      return JSON.parse(JSON.stringify(kept, (_key, value: unknown) => (value === null ? undefined : value)));
    }

    /** Loads the record, answers "Yes" to its Settings question if there is one,
     * and compares what Generate then sends. */
    async function expectRoundTrip(
      record: VideoRecord,
      route: "single" | "chain",
      excluded: readonly string[],
      { request = record.request, beforeSubmit }: { request?: object; beforeSubmit?: (user: User) => Promise<void> } = {},
    ) {
      const submits = captureSubmits();
      const { user, openVideo } = await setup(record, record.models.base_model);
      await user.click(await openVideo());
      await waitFor(() => expect(screen.queryByRole("dialog") ?? screen.queryByText(LOADED)).not.toBeNull(), TIMEOUT);
      const yes = screen.queryByRole("button", { name: "Yes" });
      if (yes) await user.click(yes);
      await loadedNote();
      await beforeSubmit?.(user);

      const sent = await submits[route](user);

      for (const name of excluded) expect(request).toHaveProperty(name);
      expect(comparable({ ...serverDefaults[route === "chain" ? "chain" : "generate"], ...sent }, excluded)).toEqual(
        comparable({ ...request, seed: record.seed_used }, excluded),
      );
    }

    const SINGLE = [...MATERIALS.filter((name) => name !== "source_video" && name !== "end_source"), ...OWN_SETTINGS];
    const CHAIN = [...MATERIALS.filter((name) => name !== "conditioning_images" && name !== "references"), ...OWN_SETTINGS];

    it("LTX Single: text to video", async () => {
      await expectRoundTrip(ltxSingleT2v, "single", [...SINGLE, ...LTX_STEPS]);
    }, 20_000);

    it("LTX Single: LoRAs, a control LoRA and the reference strengths", async () => {
      await expectRoundTrip(ltxSingleLora, "single", [...SINGLE, ...LTX_STEPS], { beforeSubmit: attachReferenceVideo });
    }, 20_000);

    it("LTX Single: a video with sound", async () => {
      const { request } = ltxSingleA2v;
      await expectRoundTrip(ltxSingleA2v, "single", [...CHAIN, ...LTX_STEPS, ...ONE_CLIP_CHAIN], {
        request: { ...request, num_frames: request.clips[0]!.num_frames, conditioning_images: [], references: [] },
      });
    }, 20_000);

    it("MiniMax H3 Single", async () => {
      await expectRoundTrip(h3Single, "single", SINGLE);
    }, 20_000);

    it("MiniMax H3 Single: pi-H3", async () => {
      await expectRoundTrip(h3SinglePiH3, "single", [...SINGLE, ...PI_H3_SAMPLING]);
    }, 20_000);

    it("LTX Chained", async () => {
      await expectRoundTrip(ltxChained, "chain", CHAIN);
    }, 20_000);

    it("MiniMax H3 Chained", async () => {
      await expectRoundTrip(h3Chained, "chain", CHAIN);
    }, 20_000);
  });

  it("the overwrite question comes before the Settings one, and cancelling it changes nothing", async () => {
    const { user, openVideo } = await setup(ltxSingleT2v);
    fireEvent.change(promptBox(), { target: { value: "my own prompt" } });
    const load = await openVideo();

    await user.click(load);
    const overwrite = await dialog("recipeOverwrite");
    await user.click(within(overwrite).getByRole("button", { name: "Cancel" }));

    expect(screen.queryByRole("dialog")).toBeNull();
    expect(promptBox().value).toBe("my own prompt");
    expect(screen.getByRole("tab", { name: "Toolbox" })).toHaveAttribute("aria-selected", "true");

    await user.click(load);
    await answer(user, "recipeOverwrite", "OK");
    await dialog("recipeSettings");
    expect(promptBox().value).toBe("my own prompt");
  }, 20_000);

  it("the Settings question lists each change, and closing it (= No) loads the rest", async () => {
    const submits = captureSubmits();
    const { user, openVideo } = await setup(ltxSingleT2v);
    await user.click(await openVideo());

    const question = await dialog("recipeSettings");
    expect(question).toHaveTextContent("Attention: sage attention → sdpa");
    expect(question).toHaveTextContent("VAE (video decode): Default → PrunaVAED");
    await user.keyboard("{Escape}");

    await screen.findByText(
      "Loaded the generation conditions. This video uses materials (images: 1). Attach them again.",
      {},
      TIMEOUT,
    );
    const sent = await submits.single(user);
    expect(sent).toMatchObject({ prompt: "A blue lighthouse at dusk", width: 960, height: 576, seed: 78944367 });
    expect(sent.attention_backend ?? "sage").toBe("sage");
    expect(sent.vae_mode ?? "default").toBe("default");
  }, 20_000);

  it.each([
    ["Single", h3Single, "single"],
    ["Chained", h3Chained, "chain"],
  ] as const)("%s: the recorded steps stay when the load turns pi-H3 off", async (_name, record, route) => {
    const submits = captureSubmits();
    const { user, openVideo } = await setup(h3SinglePiH3, "MiniMaxH3");
    await user.click(await openVideo());
    await answer(user, "recipeSettings", "Yes");
    await waitFor(() => expect(readStoredAcceleration().piH3).toBe("v15_4steps"));

    await user.click(await openVideo(record));
    await answer(user, "recipeOverwrite", "OK");
    await answer(user, "recipeSettings", "Yes");
    await loadedNote(/materials/);
    expect(readStoredAcceleration().piH3).toBe("off");

    const { num_inference_steps, shift_video, shift_audio } = record.request;
    expect(await submits[route](user)).toMatchObject({ num_inference_steps, shift_video, shift_audio });
  }, 20_000);

  it("a Single that holds a reference video keeps the recorded size and lets the video go", async () => {
    const submits = captureSubmits();
    const { user, openVideo, goTo } = await setup(ltxSingleT2v);
    await goTo(/^single$/i);
    await attachReferenceVideo(user);

    await user.click(await openVideo());
    await answer(user, "recipeOverwrite", "OK");
    await answer(user, "recipeSettings", "No");
    await loadedNote();

    const sent = await submits.single(user);
    expect(sent).toMatchObject({ width: 960, height: 576, crop_output: { width: 960, height: 540 } });
    expect(sent.reference_video_id ?? null).toBeNull();
  }, 20_000);

  it.each([
    ["a keyframe on LTX", ltxSingleT2v, "LTX23", "imageToVideo", () => imageSelection()],
    ["a Reference audio on MiniMax H3", h3SinglePiH3, "MiniMaxH3", "audioToVideo", () => audioSelection()],
  ] as const)("Single lets go of %s", async (_name, record, baseModel, action, selection) => {
    const submits = captureSubmits();
    const { bridge, user, openVideo } = await setup(record, baseModel);
    act(() => bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action, selection: selection() }));
    await waitFor(() => expect(getSingleHasMaterial()).toBe(true), TIMEOUT);

    await user.click(await openVideo());
    await answer(user, "recipeOverwrite", "OK");
    await answer(user, "recipeSettings", "No");
    await loadedNote();

    await waitFor(() => expect(getSingleHasMaterial()).toBe(false));
    const sent = await submits.single(user);
    expect(sent.conditioning_images ?? []).toEqual([]);
    expect(sent.references ?? []).toEqual([]);
  }, 20_000);

  describe("right-clicks and loads do not mix", () => {
    it("Chained: a load drops the right-clicked video, and a right-click drops the load", async () => {
      const submits = captureSubmits();
      const { bridge, user, openVideo } = await setup(ltxChained);
      const extendVideo = () =>
        act(() => bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "extendVideo", selection: videoSelection() }));

      extendVideo();
      await waitFor(() => expect(getChainDirty()).toBe(true), TIMEOUT);
      await user.click(await openVideo());
      await answer(user, "recipeOverwrite", "OK");
      await loadedNote();
      const sent = await submits.chain(user);
      expect(sent.source_video ?? null).toBeNull();
      expect(sent.clips.map((clip) => clip.num_frames)).toEqual([121, 97, 145]);

      extendVideo();
      await answer(user, "chainDiscard", "OK");
      await waitFor(() => expect(panel().querySelectorAll(".clip-card")).toHaveLength(1), TIMEOUT);
    }, 30_000);

    it("Chained: a video right-clicked while the Settings question is open does not come along", async () => {
      const submits = captureSubmits();
      const record = { ...ltxChained, request: { ...ltxChained.request, attention_backend: "sdpa" } };
      const { bridge, user, openVideo } = await setup(record);
      await user.click(await openVideo());
      await dialog("recipeSettings");
      act(() => bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "extendVideo", selection: videoSelection() }));
      await waitFor(() => expect(getChainDirty()).toBe(true), TIMEOUT);
      await answer(user, "recipeSettings", "No");
      await loadedNote();

      const sent = await submits.chain(user);
      expect(sent.source_video ?? null).toBeNull();
      expect(sent.clips.map((clip) => clip.num_frames)).toEqual([121, 97, 145]);
    }, 20_000);

    it("a right-click's question takes the place of the load's, which then loads nothing", async () => {
      const { bridge, user, openVideo } = await setup(ltxSingleT2v);
      act(() => bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "extendVideo", selection: videoSelection() }));
      await waitFor(() => expect(getChainDirty()).toBe(true), TIMEOUT);
      fireEvent.change(promptBox(), { target: { value: "my own prompt" } });
      await user.click(await openVideo());
      await dialog("recipeOverwrite");

      act(() => bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "extendVideo", selection: videoSelection() }));
      await answer(user, "chainDiscard", "Cancel");

      expect(screen.queryByRole("dialog")).toBeNull();
      expect(promptBox().value).toBe("my own prompt");
      expect(screen.queryByText(LOADED)).toBeNull();
    }, 20_000);

    it.each([
      ["LTX23", ltxSingleT2v],
      ["MiniMaxH3", h3SinglePiH3],
    ])("Single on %s: a right-click's sound that arrives after the load is dropped", async (baseModel, record) => {
      const submits = captureSubmits();
      const { bridge, request, user, openVideo } = await setup(record, baseModel);
      const serve = request.getMockImplementation()!;
      let deliverSound = () => {};
      request.mockImplementation(async (method, params) => {
        if (method === "timeline.extractAudio") await new Promise<void>((resolve) => (deliverSound = resolve));
        return serve(method, params);
      });
      act(() => bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "audioToVideo", selection: audioSelection() }));
      await waitFor(() => expect(request).toHaveBeenCalledWith("timeline.extractAudio", expect.anything()), TIMEOUT);

      await user.click(await openVideo());
      await answer(user, "recipeSettings", "No");
      await loadedNote();
      await act(async () => {
        deliverSound();
        await new Promise((resolve) => setTimeout(resolve, 50));
      });

      expect(getSingleHasMaterial()).toBe(false);
      const sent = await submits.single(user);
      expect(sent.prompt).toBe(record.request.prompt);
    }, 30_000);

    it.each(["arrives", "fails"])("Chained: a long audio that %s after the load leaves its note alone", async (outcome) => {
      const { bridge, request, user, openVideo } = await setup(ltxChained);
      const serve = request.getMockImplementation()!;
      let settle = () => {};
      request.mockImplementation(async (method, params) => {
        if (method === "timeline.extractAudio") {
          await new Promise<void>((resolve, reject) => {
            settle = outcome === "arrives" ? resolve : () => reject(new Error("silent range"));
          });
        }
        return serve(method, params);
      });
      act(() => bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "audioToLongA2v", selection: audioSelection() }));
      await waitFor(() => expect(request).toHaveBeenCalledWith("timeline.extractAudio", expect.anything()), TIMEOUT);

      await user.click(await openVideo());
      await answer(user, "recipeOverwrite", "OK");
      await loadedNote();
      await act(async () => {
        settle();
        await new Promise((resolve) => setTimeout(resolve, 50));
      });

      expect(screen.getByText(LOADED)).toBeInTheDocument();
    }, 30_000);
  });

  it("a load during a generation leaves the job and its place on the timeline alone", async () => {
    const { bridge, request, user, openVideo, goTo } = await setup(ltxChained);
    const client = createApiClient(bridge);
    vi.spyOn(apiClient, "generate").mockImplementation(client.generate);
    await goTo(/^single$/i);
    act(() => bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "textToVideoHere", selection: cursorSelection() }));
    await waitFor(() => expect(getReservationState().phase).toBe("reserved"), TIMEOUT);
    fireEvent.change(promptBox(), { target: { value: "a cat riding a skateboard" } });
    const generate = screen.getByRole("button", { name: /^generate$/i });
    await waitFor(() => expect(generate).toBeEnabled(), TIMEOUT);
    await user.click(generate);
    await waitFor(() => expect(getReservationState().phase).toBe("generating"), TIMEOUT);
    const seat = { ...getReservationState() };

    for (const record of [ltxChained, ltxSingleA2v]) {
      await user.click(await openVideo(record));
      await answer(user, "recipeOverwrite", "OK");
      await waitFor(() => expect(promptBox().value).toContain(record.request.prompt), TIMEOUT);
    }

    expect(getReservationState()).toEqual(seat);
    await waitFor(async () => expect((await client.getJob(seat.jobId!)).status).toBe("completed"), { timeout: 15_000 });
    expect(request.mock.calls.filter(([method]) => method === "timeline.deleteProvisionalByJob")).toEqual([]);
  }, 40_000);
});
