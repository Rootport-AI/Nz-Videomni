/**
 * Single source for all UI copy, in two dictionaries (English/Japanese, M7b:
 * "日英2言語、既定英語"). `en` is the historical M1-M6 copy verbatim; `ja` is
 * its Japanese translation, following the terminology fixed by
 * `Mock/AVIUTL2_DESIGN_BRIEF.md` §1 (プロンプト/シード/クリップ/画風LoRA/
 * 制御LoRA/予約, etc.). Both dictionaries must expose exactly the same set of
 * keys — `ja` is typed as `Strings`, so `npm run typecheck` enforces it — so
 * `i18n/LanguageContext.tsx`'s `useStrings()` can swap between them without
 * any call site needing to change.
 */

import type { MaterialKind } from "../timeline/menuRouting";

/** The one run-lock sentence the three batch panels share (Batch A2V, Batch
 * i2v-long, Batch v2v-ref-long): it names no other panel, so it stays right
 * whichever of them holds the lock. */
const BATCH_LOCKED_BY_OTHER_EN =
  "Another batch is running. Only one batch can run at a time — wait for it to finish, or stop that batch.";
const BATCH_LOCKED_BY_OTHER_JA =
  "別のバッチが実行中です。バッチは同時に 1 つしか実行できません。終わるまで待つか、そのバッチを停止してください。";

/** Batch Chained: MiniMax H3 (裁定 119): the *2V mark of an image row — 🖼
 * WITH the emoji variation selector (U+FE0F), so WebView2 draws it in colour
 * rather than as a plain glyph. The one copy: the row table and the *2V
 * header's hover (`batchV2vRefLong.table.v2vTitle`) both read it. */
export const OPENING_IMAGE_ICON = "\u{1F5BC}\u{FE0F}";

export const en = {
  /** Header BASE MODEL dropdown, in the old static "Nz-Videomni" title's spot.
   * Really wired since the multi-engine groundwork (§3-97 P7): picking an entry
   * runs `POST /pipeline/load` for that base model right away, and on any
   * failure the selection returns to the base model still loaded
   * (`shell/useBaseModels.ts`, `Docs/MULTI_ENGINE_DESIGN.md` §6).
   *
   * The OPTION LABELS are not in here — they are the server's
   * `base_models[].display_name` ("LTX 2.3", …), so adding a base model is a
   * descriptor change on the server and nothing else. The `ltx23`/`ltx25`
   * literals this block used to carry were removed with the mock they served. */
  toolVersion: {
    ariaLabel: "Base model",
    /** Stand-in label while the list has not arrived, or on a backend too old
     * to declare any base model. */
    unknown: "Base model",
    /** Option label for a base model with NO weights on disk. */
    optionNotInstalled: (displayName: string): string => `${displayName} (not installed)`,
    /** Option label for a partial install — some categories are still missing,
     * so it is selectable but the server will refuse it with the specifics. */
    optionPartial: (displayName: string): string => `${displayName} (partly installed)`,
    switched: (displayName: string): string => `Switched to ${displayName}.`,
    /** Guard 2: no request was made — putting weights on disk is a batch
     * file's job, never the server's (§6.2). Names the batch file: it really
     * exists now (`install-<id>.bat`, 台帳 §3-111), so the vaguer
     * "follow the setup guide" wording would only make the user hunt for a
     * name this screen already knows. */
    notInstalled: (displayName: string, installer: string): string =>
      `${displayName} is not installed. Double-click ${installer} in the backend folder to download its weight files, then restart AviUtl2 and pick it again.`,
    /** Guard 1: 409 JOB_BUSY. */
    switchFailedBusy: "Cannot switch the base model while a job is running.",
    /** Guard 3: 409 PIPELINE_LOADING. */
    switchFailedLoading: "The server is still loading a model. Wait for it to finish, then try again.",
    /** 422: `reason` is the server's own `detail`, shown verbatim. */
    switchFailedRejected: (reason: string): string => `Could not switch the base model: ${reason}`,
    /** Anything else (unknown id, transport failure, unexpected status). */
    switchFailed: (message: string): string => `Could not switch the base model: ${message}`,
  },
  connection: {
    checking: "Connecting…",
    connected: (pluginVersion: string): string => `Connected (${pluginVersion})`,
    disconnected: "Native bridge not available",
  },
  editInfo: {
    button: "Get edit info",
    buttonBusy: "Fetching…",
    heading: "Edit info",
    empty: "No edit info fetched yet.",
    fields: {
      width: "Width",
      height: "Height",
      rate: "Frame rate",
      scale: "Scale",
      sampleRate: "Sample rate",
      frame: "Frame",
    },
  },
  error: {
    heading: "Error",
  },
  serverStatus: {
    checking: "Connecting…",
    bridgeUnavailable: "Native bridge not available",
    offline: "Server offline",
    online: "Server online",
    busy: "Busy",
    /** `GET /status`'s `state === "loading"` — the server is rebuilding its
     * worker, which takes minutes and must not read as "ready" (§6.5). */
    loadingModels: "Loading models…",
    error: "Status error",
    retry: "Retry",
  },
  modes: {
    toolbox: "Toolbox",
    single: "Single",
    chained: "Chained",
    edit: "Edit",
    inventory: "Inventory",
    /** §3-98 P5: tooltip on a tab greyed out because the LOADED base model's
     * engine cannot run it. Names no specific feature on purpose — the tab is
     * the unit the user sees, and the server's own 422 spells out the detail
     * for anything that still gets submitted. */
    unsupportedByBaseModel: "Not available on the selected base model. Switch the base model in the header to use this tab.",
  },
  /** Edit mode (2026-08-09): the tab was promoted from a disabled mock to a
   * real one, and now hosts its own sub-tab row (`subTabs` below).
   * Outpainting is a real panel (`Docs/PENDING_TASKS_CLOSED.md`
   * §3-70, filed as §1-13 at the time); Retake became one with §1-17, and
   * Inpainting — the last disabled mock under this tab — became one with
   * §3-55 (2026-09-14). Every sub-tab is a real panel now.
   * None of them has a prompt field of its own — the ones that take a prompt
   * read the shared `promptBar` above the tabs, exactly as Create/Chain do
   * (Alpha Gen takes none: the server fixes it). The sub-tab LABELS are
   * deliberately identical in en/ja, matching the `modes.*` main-tab labels
   * (owner decision, 2026-08 tab rename); only the prose below is translated.
   * Groundwork for `Docs/PENDING_TASKS_CLOSED.md` §3-70 (Outpainting, filed as
   * §1-13 at the time). */
  edit: {
    subTabsAriaLabel: "Edit tool",
    subTabs: {
      retake: "Retake",
      outpainting: "Outpainting",
      inpainting: "Inpainting",
      alphaGen: "Alpha Gen",
    },
    /** The tooltip on a sub-tab the LOADED base model's engine cannot run, one
     * line per sub-tab — the same shape `chained.unavailableOnBaseModel` uses
     * for its material panels, and for the same reason: the Edit TAB is live
     * here (the engine can run another sub-tab), so a generic "unsupported"
     * would leave the user guessing which part is out of scope.
     *
     * 2026-09-14 (§3-55): Inpainting has a line of its own now. It used to be
     * the one sub-tab with NO tooltip, because "not built yet" was true of it
     * on every base model and its own absence of a panel already said so; with
     * the panel built, the only reason it can grey is the same one the other
     * sub-tabs grey for, so it gets the same treatment. */
    unavailableOnBaseModel: {
      retake:
        "Retake is not available on the selected base model. Switch the base model in the header to use it.",
      outpainting:
        "Outpainting is not available on the selected base model. Switch the base model in the header to use it.",
      inpainting:
        "Inpainting is not available on the selected base model. Switch the base model in the header to use it.",
      /** Alpha Gen 第 2 弾. The three above name no base model — which one runs
       * them is the server's fact, not the sentence's. alphaGen is the exception:
       * its LoRA is LTX 2.5-only, a fixed fact (owner ruling 2026-10-14). */
      alphaGen: "Alpha Gen (background transparency) is available only on LTX 2.5.",
    },
    retake: {
      heading: "Retake",
      /** Rewritten 2026-08-10 (owner feedback ⑥): now names the 73-frame floor,
       * because a window at (or near) that floor barely differs from the
       * original — the single most common "why did nothing change?" report.
       * §1-123: the floor is passed in (`useRetakeForm.minWindowFrames`). */
      summary: (minFrames: number): string =>
        `Regenerates the selected section of a video. Anything outside the selection is left untouched. (${minFrames} frames minimum. Too short a section barely differs from the original.)`,
      /** §1-17 F2: the range band (`modes/edit/RangeBand.tsx`). Four layers —
       * the whole material, the retake window, the two glue strips inside the
       * window, and the two drag handles — plus the readout line, the
       * at-the-limit note and the one-line glue explanation. */
      rangeBand: {
        label: "Section to retake",
        startHandle: "Start of the retake",
        endHandle: "End of the retake",
        startValueText: (frame: number, seconds: string): string => `Start: frame ${frame} (${seconds}s)`,
        endValueText: (frame: number, seconds: string): string => `End: frame ${frame} (${seconds}s)`,
        /** The readout's MAIN line (owner feedback ③, 2026-08-10): where on the
         * TIMELINE the retake lands, which is what the user actually asked for.
         * Frame numbers are 1-origin, matching AviUtl2's own UI
         * (`Docs/RIGHTCLICK_REDESIGN_SPEC.md` §6-3) — the caller adds the +1.
         * Built by `RetakePanel` (it needs the material-seconds ↔ project-frames
         * mapping that only `useRetakeForm` has) and handed to `RangeBand` as a
         * function, so it keeps updating mid-drag. */
        /** The trailing note spells out the window grid (owner feedback,
         * 2026-08-10): the window snaps to those lengths, so the numbers here
         * rarely match the range that was selected frame for frame. §1-123: the
         * grid is passed in (`constraints.frameGrid`: LTX 8/1, MiniMax H3 17/5). */
        placementReadout: (startFrame: number, endFrame: number, gridStep: number, gridOffset: number): string =>
          `Redoing frames ${startFrame} to ${endFrame} of the timeline. (Window lengths are always a multiple of ${gridStep}, plus ${gridOffset}.)`,
        /** The readout's SUB line, in brackets under the main one. */
        readout: (frames: number, seconds: string): string => `(a ${frames}-frame window, ${seconds}s)`,
        maxNote: (maxFrames: number): string =>
          `The window can be at most ${maxFrames} frames long, so it cannot be stretched any further.`,
        glueNote:
          "The striped strips at both ends of the window are the join: the original footage stays there so the retaken part blends into what comes before and after. Only the part between them is regenerated, and the strips cannot be moved on their own.",
      },
      /** F5: the panel proper. `idle` is the manual-tab-switch state — Retake
       * has no material picker of its own, so without a right-click there is
       * nothing to show. */
      idle: "Right-click the object on the timeline, select the range you want to redo, and choose “Redo the selected range”.",
      /** 🔁 (owner feedback batch 2, 2026-08-10): the material and the range
       * were dropped, but every setting below is still on screen and waiting
       * for the next right-click. Width/height are called out because they are
       * the ONE pair that does NOT carry over — they follow the new material's
       * own size (owner decision ①). */
      awaitingSource:
        "The material was cleared. Right-click the object on the timeline, select the range you want to redo, and choose “Redo the selected range”. The settings below are kept as they are (width and height will follow the new material).",
      /** ❌ / 🔁, the two icon buttons on the material card. ❌ throws the whole
       * retake away (settings included); 🔁 keeps the settings and waits for the
       * next right-click. */
      clearButton: "Clear this retake and reset the settings",
      resetSourceButton: "Redo a different section (keeps these settings)",
      sourceHeading: "Material",
      sourceThumbAlt: "Video attached",
      uploading: "Loading the material…",
      /** Material card (owner feedback ②, 2026-08-10). `seconds` is the length
       * of the part of the file this ribbon actually PLAYS (not the file's whole
       * duration — those differ on a head-trimmed object, and the band above
       * draws the played part). `frames` is that length at the panel's own frame
       * rate, which is why the "at Nfps" is spelled out: the material's true
       * frame rate is not obtainable from AviUtl2 (known limitation), so this is
       * a conversion, not a reading. `width`/`height` are `0` when unknown
       * (`bridge/types.ts`) — the resolution is then left off entirely. */
      sourceReadout: (
        fileName: string,
        seconds: string,
        frames: number,
        fps: number,
        width: number,
        height: number,
      ): string => {
        const size = width > 0 && height > 0 ? `, ${width} x ${height}` : "";
        return `${fileName} — ${seconds}s, ${frames} frames (at ${fps}fps)${size}`;
      },
      /** The material is fixed at right-click time — there is deliberately no
       * way to swap it here, because the window was measured against THAT
       * object's place on the timeline. */
      sourceFixedNote: "The material comes from the object you right-clicked and cannot be swapped here.",
      loadFailed: "The material could not be loaded. Please close this tab and try the right-click again.",
      /** The upload came back without the trim actually applied — the window
       * would be measured against the wrong part of the file, so Generate is
       * blocked rather than silently redoing the wrong section. */
      trimFailed:
        "Only part of this object is used on the timeline, but the material could not be cut to that part. Redoing it would work on the wrong section, so this cannot continue.",
      audioHeading: "What to redo",
      audioBoth: "Picture and sound",
      audioVideoOnly: "Picture only (keep the original sound)",
      /** §1-123: on a base model that publishes `constraints.retake` (MiniMax
       * H3) one Strength slider for the middle of the window's sound replaces
       * the two radios above. */
      audioStrengthLabel: "Audio Strength",
      audioStrengthHint: "0 regenerates the sound. 1 keeps the original sound.",
      /** のりしろ hint (1 line, plan §2). The "these are calibrated values and
       * cannot be changed" half was dropped 2026-08-10 (owner feedback ⑥) — the
       * absence of a knob already says it, and `rangeBand.glueNote` covers the
       * "you cannot move them yourself" part where it is actually relevant. */
      glueHint: (headFrames: number, tailFrames: number): string =>
        `The join keeps ${headFrames} frames at the front and ${tailFrames} at the back.`,
      noticesHeading: "Before you press Generate",
      noticeDifferent:
        "The redone section becomes a different take. It will not match the original frame for frame, even with the same prompt.",
      noticeGlueQuality:
        "The join keeps the original picture, but it is decoded and re-encoded once, so its quality changes very slightly.",
      noticeSilentAudio:
        "If the material has no sound in this section, choosing “Picture and sound” will invent sound for it. Choose “Picture only” to keep it silent.",
      /** §1-123: {@link noticeSilentAudio}'s twin for the Strength slider. */
      noticeSilentAudioStrength:
        "With Strength at 0, sound may be added to parts that were silent.",
      /** §1-123: the yellow note shown instead of the red error card only when
       * the server answers 422 `RETAKE_VIDEO_NO_AUDIO` (the material has no
       * audio track at all). Separate from {@link noticeSilentAudio}, which is
       * about a track that exists but is silent in this section. */
      noAudioWarning: "This video has no audio track. Set “What to redo” to “Picture and sound”.",
      /** §1-123: {@link noAudioWarning}'s twin for the Strength slider (MiniMax H3). */
      noAudioStrengthWarning: "This video has no audio track. Set “Audio Strength” to 0.",
      /** checkStale: the timeline moved between the right-click and Generate.
       * A warning only — it never blocks. */
      staleWarning:
        "The timeline selection has changed since this panel opened. The range shown here is the one that will be redone.",
      generateButton: "Redo the selected range",
      generatingButton: "Submitting…",
      /** Gate messages, rendered by the shared `GenerateReasonsNote`. */
      generateReasons: {
        sourceMissing: "The material has not loaded yet.",
        sourceUploading: "Waiting for the material to finish loading.",
        sourceUploadFailed: "The material could not be loaded.",
        sourceTrimFailed: "The material could not be cut to the part used on the timeline.",
        rangeUnusable:
          "The selected range cannot be turned into a window on this object. Please select a range inside the part of the object that actually plays.",
        outOfMaterial: "The material is too short for the shortest redo window.",
      },
    },
    outpainting: {
      heading: "Outpainting",
      sourceHeading: "Material",
      sourceHint: "Drag and drop a video file here.",
      /** Alt text for the play-glyph placeholder shown once a video is attached
       * (`shell/thumbnailPlaceholders.VIDEO_PLACEHOLDER_DATA_URL`). */
      sourceThumbAlt: "Video attached",
      chooseButton: "Choose source video",
      changeButton: "Change source video",
      uploadingButton: "Uploading…",
      clearButton: "Clear source video",
      none: "No source video selected.",
      sourceReadout: (width: number, height: number, seconds: string): string =>
        `${width} x ${height} px, ${seconds}s`,
      padsHeading: "How much to add",
      padLeft: "Left",
      padRight: "Right",
      padTop: "Top",
      padBottom: "Bottom",
      /** 設計方針書 §5-B: the note that goes directly under the four sliders.
       * §1-125: takes the canvas grid (LTX 128, MiniMax H3 32), like Retake's
       * grid-taking lines (DEVLOG §163.4). */
      gridNote: (multiple: number): string => `The width and height must both be multiples of ${multiple} pixels.`,
      /** 設計方針書 §5-D (2026-08-12): the opt-in that mirrors each pad onto its
       * opposite side, so the original video stays centred. Label only — no hint
       * line, keeping §5-C-6's「画面の文字を増やさない」intact. */
      centeringLabel: "Keep centered",
      /** マスクブラー (2026-08-09). The slider is in dilation STEPS internally
       * (0-15, the server's own range) but every number the user sees is in
       * full-resolution pixels — `steps x canvas long side / 64`. */
      blurLabel: "Mask blur",
      blurZero: "0 px (no dilation)",
      /** Mandatory copy (blend band), now quoting the REAL width for this
       * canvas rather than the old fixed "150 px" (which was only ever right at
       * 1920 px). Users must know that band is NOT untouched original footage.
       *
       * ONE sentence (owner, 2026-08-09): the "raise this when the mask's green
       * survives" advice used to be a second line of its own (`blurGreenNote`)
       * directly below, which read as two separate paragraphs about the same
       * slider. It is now a parenthetical here, and that key is gone. */
      blendNote: (px: number): string =>
        `About ${px} px inward from the edge of the extension, the mask blur blends the original video and the added area together so that they merge (if the green of the mask is left showing in the added area, raise the mask blur).`,
      /** Non-blocking warning: at this width the two opposing bands meet, so
       * essentially the whole original video is inside the blend. */
      blurWarning: "At this value almost the whole of the original video becomes part of the blend.",
      /** §1-125: {@link blendNote}'s twin for an engine that keeps the original
       * video's tokens fixed and pastes its pixels back (MiniMax H3). No mask, so
       * no green advice; the band mixes the original's edge with the generated
       * picture, and 0 keeps the original untouched. */
      featherNote: (px: number): string =>
        `About ${px} px inward from the edge of the original video, the mask blur mixes the original video's edge with the generated picture so that they merge. To keep the original video exactly as it is, set it to 0.`,
      /** §1-125: the source-audio Strength slider (MiniMax H3). Same meaning as
       * Retake's `audioStrengthLabel` / `audioStrengthHint`. */
      audioStrengthLabel: "Audio Strength",
      audioStrengthHint: "0 regenerates the sound. 1 keeps the original sound.",
      /** §1-125: the yellow note shown instead of the red error card only when
       * the server answers 422 `OUTPAINT_VIDEO_NO_AUDIO` (the source video has
       * no audio track and Audio Strength is above 0). Retake's
       * `noAudioStrengthWarning` twin. */
      noAudioStrengthWarning: "This video has no audio track. Set “Audio Strength” to 0.",
      canvasReadout: (width: number, height: number): string => `Generating at ${width} x ${height} px`,
      /** Frame count, shown next to the frame rate under the duration slider. */
      numFramesLabel: "Frames",
      previewAlt: (
        canvasWidth: number,
        canvasHeight: number,
        sourceWidth: number,
        sourceHeight: number,
      ): string =>
        `Preview: an extended canvas of ${canvasWidth} by ${canvasHeight} pixels, holding the original ${sourceWidth} by ${sourceHeight} pixel video.`,
      previewLegendSource: "Blue rectangle: the original video's size",
      previewLegendCanvas: "Blue line: the size of the video after extension",
      previewLegendBlend: (px: number): string =>
        `Dashed line: the area where the pixels are kept (about ${px} px inside the edge)`,
      /** 設計方針書 §4-5: a warning, never a block. */
      comfortWarning: (tokens: number): string =>
        `At this size and length the generation comes to roughly ${tokens} units of work, which is past the point where this machine usually starts running short of video memory. It will still run, but it may be slow. Reduce the amount added, or shorten the length.`,
      /** Edit専用のspill警告文言（修正1, 2026-08-09）。Single側の
       * `single.spillWarning` とは独立のキー — Single の文言は変更しない方針
       * のため分離した。中身は「2〜4倍」の事実自体は共通だが、断定を避けた
       * 言い回しにしている（オーナー指定）。 */
      spillWarning: "Generation may slow down 2-4x.",
      generateButton: "Generate",
      generatingButton: "Generating…",
      generateReasons: {
        sourceMissing: "Attach the video you want to extend.",
        sourceUploading: "Wait for the source video upload to finish.",
        sourceUploadFailed: "The source video could not be uploaded. Choose the file again.",
        sourceTrimFailed:
          "The source video's range could not be cut out. The plugin may be out of date — update it, or pick the file again to run with the whole video.",
        mediaInfoUnknown:
          "The source video's size and length could not be read. Choose the file again, or use a video in a different format.",
        padsZero: "Add at least some amount on one of the four sides.",
        /** 2026-08-11: the pad sliders moved to 1px steps, so the canvas can now
         * land off the grid (LTX 128; §1-125 MiniMax H3 32 — the lines take
         * the grid as an argument). Width and height are deliberately SEPARATE
         * lines — `GenerateReasonsNote` de-dupes on the resolved sentence, so a
         * single shared line would stay put after only one of the two was
         * fixed (owner decision; see `outpaintGeometry.outpaintReasons`). */
        canvasWidthOffGrid: (multiple: number): string => `The width must be a multiple of ${multiple}.`,
        canvasHeightOffGrid: (multiple: number): string => `The height must be a multiple of ${multiple}.`,
        /** 2026-08-11 (第2弾): the 4096 ceiling is a message too, now that the
         * pad inputs no longer cap themselves against the opposite side. Split
         * into width and height for the same reason as the grid lines above. */
        canvasWidthTooLarge: "The width can be at most 4096 pixels.",
        canvasHeightTooLarge: "The height can be at most 4096 pixels.",
        innerTooSmall: (minSide: number): string =>
          `The original video must be at least ${minSide} pixels on both sides. Use a larger video.`,
        loraMissing: (loraName: string): string =>
          `The "${loraName}" control adapter is not installed on the server. Install it, then reload the list on the Inventory screen.`,
      },
    },
    /** 台帳 §3-55 Inpainting (2026-09-14): the sub-tab's own copy. It is the
     * FIRST panel in the app fed by two separate right-clicks (a 部分フィルタ
     * for the mask, a video to repaint), so a good half of these lines exist to
     * say which of the two is still missing and what to right-click to supply
     * it. The mask video itself is never named to the user: the plugin makes it
     * out of the 部分フィルタ and neither the timeline nor this panel ever shows
     * it (owner decision D7). */
    inpainting: {
      heading: "Inpainting",
      summary:
        "Repaints only what is inside a 部分フィルタ (partial filter) box, leaving the rest of the picture untouched. Right-click the partial filter and the video to repaint on the timeline and send each of them to this screen. (To place a partial filter: right-click the timeline → Add media object → Screen effects → Partial filter.)",
      /** The manual-tab-switch state: nothing has been right-clicked yet. */
      idle: "Right-click the partial filter on the timeline and choose “🎯 Partial filter → 🖌 Use as the Inpainting mask”, then right-click the video and choose “🎬 Video → 🎬 Inpaint this video”. Either order works.",
      clearButton: "Clear this inpainting and reset the settings",

      partialFilterHeading: "Partial filter (the mask)",
      partialFilterNone:
        "Supply the partial filter to use as the mask from the timeline's right-click menu.",
      /** The three values the design doc (`Docs/INPAINTING_DESIGN.md` §3.1)
       * settles on: layer, frame range, and the number of 中間点 (midpoints) on
       * the filter. Layer and frame numbers are 1-origin, matching AviUtl2's own
       * UI (`Docs/RIGHTCLICK_REDESIGN_SPEC.md` §6-3) — the caller adds the +1.
       * No file name and no thumbnail: a partial filter is not a material. */
      partialFilterReadout: (layer: number, startFrame: number, endFrame: number, midpoints: number): string =>
        `Layer ${layer}, frames ${startFrame}-${endFrame}, ${midpoints} midpoint(s)`,

      targetHeading: "Video to repaint",
      targetNone: "No video yet. Right-click one on the timeline.",
      targetThumbAlt: "Video attached",
      uploading: "Loading the video…",
      targetReadout: (width: number, height: number, seconds: string): string =>
        `${width} x ${height} · ${seconds}s`,
      loadFailed: "The video could not be loaded. Please try the right-click again.",
      trimFailed:
        "Only part of this object is used on the timeline, but the video could not be cut to that part. Repainting it would work on the wrong section, so this cannot continue.",

      /** The frames field (the shared `DurationField`, 9-481 on the 8n+1 grid).
       * Its comfort marker is advisory and never blocks — owner decision D12. */
      framesLabel: "Frames",
      comfortWarning: (tokens: number): string =>
        `At this size and length the generation comes to roughly ${tokens} units of work, which is past the point where this machine usually starts running short of video memory. It will still run, but it may be slow. Shorten the length, or use a smaller video.`,
      /** The window readout, 1-origin like every other frame number on screen. */
      windowReadout: (startFrame: number, endFrame: number): string =>
        `Repainting frames ${startFrame} to ${endFrame} of the timeline.`,
      windowShifted:
        "The partial filter sits near the end of the video, so the window has been moved earlier to fit.",
      /** Owner decision D3: the frames field is FREE, so a window shorter than
       * the partial filter is allowed — it just cannot repaint the whole of it.
       * A note, never a block. */
      windowNotCoveredNote:
        "The number of frames given is shorter than the partial filter. The tail end of the video will not be inpainted.",

      /** マスク周囲の「のりしろ」 — the two blend dilation steps (0-15, default
       * 5 / 2) the panel now sends on every request. The note's pixel figure
       * comes from STAGE 2 (`VERIFICATION_LOG.md` §105.3: `r2 × long side ÷ 64
       * + 18px`); with no target video measured there is no long side to
       * multiply, so the number drops out of the sentence. */
      blend: {
        heading: "Blend margin around the mask",
        stage1Label: "Stage-1",
        stage2Label: "Stage-2",
        note: (px: number): string => `About ${px}px around the mask becomes the blend margin.`,
        noteUnknown:
          "Strength of the blend margin that eases the mask into the surrounding video. Its width is derived from the target video's longer side in pixels.",
      },
      /** §1-124 (MiniMax H3): the ONE blend-steps slider that replaces the two
       * Stage-1/Stage-2 boxes. Label, zero label and the audio slider's copy are
       * Outpainting's (`edit.outpainting.blurLabel` / `blurZero` /
       * `audioStrengthLabel` / `audioStrengthHint`); only these lines are
       * Inpainting's own. The pixel figure is `steps × canvas long side ÷ 64`,
       * rounded — no fixed "+18" term on this engine. */
      h3BlendNote: (px: number): string => `About ${px}px outward from the edge of the mask is blended into the original video.`,
      h3BlendNoteUnknown:
        "Blends the edge of the mask into the original video. The width is derived from the target video's longer side in pixels.",
      /** §1-124: the selected base model always generates at a fixed fps; the
       * frames field counts frames at that fps and the result is placed on the
       * timeline converted to the project's frame rate. */
      h3FixedFpsNote: (fps: number): string =>
        `The selected base model always generates at ${fps} fps (the result is placed on the timeline converted to the project's frame rate).`,

      /** のりしろ (glue) — a DISABLED mock in this increment (owner decision
       * D4). The controls are placed now so the shape of the finished feature is
       * visible; none of them does anything. */
      glueHeading: "Whether to use a temporal “glue” margin",
      glueYes: "Yes",
      glueNo: "No",
      glueFramesLabel: "Glue length in frames",
      glueNote:
        "“No” is recommended for removing an object; “Yes” for changing an object's colour. With the glue on, the result joins smoothly onto the video before the inpainted section (at the cost of making the object harder to remove).",

      /** The three progress lines of the Generate press (owner decision D8: the
       * mask is rendered and uploaded there, with no button of its own). */
      maskRendering: "Rendering the mask…",
      maskRenderingProgress: (index: number, total: number): string =>
        `Rendering the mask… ${index} / ${total} frames`,
      maskUploading: "Sending the mask…",

      /** `MASK_SEED_INVALID`: the partial filter is gone from where it was. */
      seedGone: "The partial filter could not be found.",
      /** `MASK_BUSY`: the ONE timeline job slot is taken — it is shared with
       * object tracking. */
      maskBusy: "Object tracking or a mask render is already running.",
      /** Every other mask failure, native's own `MASK_FAILED` included. */
      maskFailed: "The mask could not be created. Please try again.",
      /** 台帳 §1-124 弾 2: the yellow note shown instead of the red error card
       * only when the server answers 422 `INPAINT_VIDEO_NO_AUDIO` (the source
       * video has no audio track and Audio Strength is above 0). Outpainting's
       * `noAudioStrengthWarning` twin. */
      noAudioStrengthWarning:
        "The source video has no audio track. Set “Audio Strength” to 0, or use a video with sound.",

      noticesHeading: "Before you press Generate",
      /** The three lines the 段0 spike turned up, in the order they matter while
       * writing a prompt. Lines 1-2 are the spike's own findings (a subject left
       * half outside the box is repainted back INTO the frame from the context
       * that stayed; a negative instruction does not remove anything), and the
       * third is the standing caution about the filter's own blur. Kept as ONE
       * group so the panel renders them as a list and nothing can drift out of
       * order. (A fourth line, about naming something visible outside the mask,
       * was dropped on the owner's call after the 2026-09-14 real-device gate.) */
      promptNotes: {
        coverWholeSubject:
          "Cover the WHOLE subject with the partial filter — down to the legs and the tips of the feet — and take in its shadow, its reflection and where it meets the ground. Anything left outside the box drags the repaint back towards it.",
        writePositively:
          "To remove something, say what should be there INSTEAD, in the positive — “an empty lawn”, not “no people”. Negative instructions have no effect.",
        blurIgnored:
          "The partial filter's own “blur” has no effect on the mask (the server puts the edge blending in).",
      },
      /** 右クリックが中途に飛び込んだときの断り文 (m1). Also used when a 追尾
       * right-click arrives while a mask render holds native's shared timeline
       * slot — the run in the way is the same one either way. */
      busyRightClick:
        "A mask render or a submission is in progress. Please wait for it to finish and try again.",

      generateButton: "Inpaint",
      generatingButton: "Submitting…",

      /** Gate messages, rendered by the shared `GenerateReasonsNote`. */
      generateReasons: {
        partialFilterMissing: "Right-click the partial filter you want to use as the mask.",
        targetMissing: "Send the video to inpaint from the timeline's right-click menu.",
        sourceUploading: "Waiting for the video to finish loading.",
        sourceUploadFailed: "The video could not be loaded.",
        sourceTrimFailed: "The video could not be cut to the part used on the timeline.",
        mediaInfoUnknown:
          "The video's size could not be read. Try the right-click again, or use a video in a different format.",
        /** Owner decision D5, with the real numbers substituted. The server runs
         * the very same check and answers 422, so this is the WebUI's half of a
         * rule that holds on both sides — it never stretches anything to fit. */
        resolutionMismatch: (
          filterWidth: number,
          filterHeight: number,
          targetWidth: number,
          targetHeight: number,
        ): string =>
          `The partial filter's resolution (= the project's resolution) and the video's resolution must match. Match the project resolution to the video in AviUtl2's Scene Settings, then right-click the partial filter again. (partial filter = ${filterWidth}*${filterHeight}px, video = ${targetWidth}*${targetHeight}px, which do not match)`,
        /** NOT the same thing as `windowNotCoveredNote` above, which is a note:
         * this one fires when the window cannot be PLACED inside the video's
         * ribbon at all (owner decision D3: 収まらなければ生成不可). */
        windowNotCovered: "This window does not fit inside the video. Reduce the number of frames.",
        maskRendering: "Waiting for the mask render to finish.",
      },
    },
    /** Alpha Gen 第 2 弾 (2026-10-13): the matte panel (`modes/edit/AlphaGenPanel.tsx`).
     * The design is the backend's `Docs/ALPHAGEN_DESIGN.md` §9. */
    alphaGen: {
      heading: "Alpha Gen (matte)",
      summary: "Makes a black-and-white matte video from a video. White = keep, black = transparent.",
      sourceHeading: "Source video",
      dropHint: "Drop a video here, or right-click a video on the timeline to send it.",
      sourceThumbAlt: "Video attached",
      chooseButton: "Choose source video",
      changeButton: "Change source video",
      clearButton: "Clear source video",
      /** The source's frame rate, display only: the matte keeps it unchanged. */
      fpsLabel: "Source fps",
      fpsUnknown: "Unknown",
      /** Where the matte starts. A right-click sends the object's 再生位置; a
       * drop or 📁 starts at the head of the file. */
      startFromPlayback: (seconds: string): string =>
        `From ${seconds}s into the source (the playback position)`,
      startFromHead: "From the start of the video",
      framesLabel: "Frames",
      framesRecommend: "Recommended: 121 frames or fewer",
      secondsText: (seconds: string): string => `About ${seconds}s`,
      /** Under the slider, only past the comfort line with light mode on (the
       * server shrinks there). Light mode off uses `single.comfortWarningSmart`. */
      lightModeShrinkWarning: "In light mode this setting is made smaller and scaled back to the original size.",
      lightModeLabel: "Light mode (faster, but the edges are less accurate)",
      lightModeSmallWarning: "In light mode, background removal is less accurate on small videos (under 1280*768).",
      oversizeNote: "Above 1920*1088, the background transparency becomes less accurate.",
      /** Toast: the frame count was cut down to what the source actually has. */
      framesAdjusted: "The frame count was adjusted automatically.",
      uploadFailed: "The video could not be uploaded.",
      generateButton: "Make matte",
      generatingButton: "Submitting…",
      uploadingButton: "Uploading…",
      /** Why Generate is greyed (`GenerateReasonsNote`). */
      reasons: {
        sourceMissing: "Choose a source video.",
        sourceTooShort: "The video is too short (at least 9 frames are needed).",
        uploading: "Waiting for the video upload to finish.",
      },
    },
    /** Shared by every placeholder panel under Edit. */
    comingSoon: "Under construction. This panel is only the frame of the screen — there is nothing to operate here yet.",
  },
  promptBar: {
    label: "Prompt",
    placeholder: "Describe the video you want to generate…",
    dynamicBadge: "Dynamic",
  },
  /** NAG (Normalized Attention Guidance, 2026-07-28): the shared negative-
   * prompt accordion rendered once below the prompt bar, outside any tab —
   * Create/Chain/Batch/Edit all read the same `NagSettings` (`shell/NagAccordion.tsx`).
   * `onBadge` is intentionally identical in both languages (owner decision). */
  nag: {
    heading: "Negative Prompt",
    onBadge: "【🔴ON】",
    textLabel: "Negative prompt",
    enableLabel: "non-CFG Negative",
    methodNag: "NAG",
    methodVsf: "VSF",
    methodVsfHint: "Practical range is 1.5-5. Note: 0 does not disable VSF - uncheck the non-CFG Negative box to turn it off.",
    /** `title` of the greyed NAG radio while the loaded base model's engine
     * cannot run the NAG method (`nag` in its `unsupported_features`). */
    methodNagUnavailableHint: "The NAG method is not available on this base model (only VSF is).",
    scaleLabel: "NAG scale",
    vsfScaleLabel: "VSF scale",
    advancedHeading: "Advanced",
    tauLabel: "NAG tau",
    alphaLabel: "NAG alpha",
    resetTooltip: "Reset the sliders to their defaults.",
  },
  chained: {
    heading: "Chained",
    /** Auto-detected mode badge shown at the top of the Chain tab — reflects
     * whether a V2V source video is attached vs. a from-scratch chain (no
     * source video, `chain.sourceInput.none`). Read-only status, not a
     * clickable tab: the mode follows source-video attachment. */
    modeBadge: {
      v2v: "Continue video (V2V)",
      scratch: "New chain (no source)",
    },
    configFallbackWarning:
      "Could not reach the server to load presets/limits — using built-in defaults. Values may not match the running server.",
    /** §3-102 (LTX 2.5 Chained, first stage): one line per material panel the
     * LOADED base model's engine cannot use, shown next to the greyed panel.
     * The Chained tab itself is live here — only these attachments are out of
     * scope — so every line names the ONE thing that is unavailable and the one
     * way out (switch the base model in the header), in the same shape
     * `batch.unavailableOnBaseModel` already uses for its whole panel. */
    unavailableOnBaseModel: {
      sourceVideo:
        "Start source is not available on the selected base model. Chained generation itself still works — switch the base model in the header to attach a video.",
      sourceAudio:
        "Generating from an audio track (A2V) is not available on the selected base model. Chained generation itself still works — switch the base model in the header to attach audio.",
      endSource:
        "End source is not available on the selected base model. Chained generation itself still works — switch the base model in the header to attach an end material.",
      referenceVideo:
        "Reference video (control IC-LoRA) is not available on the selected base model. Chained generation itself still works — switch the base model in the header to attach an IC-LoRA reference.",
      /** The clips' keyframes (feature `chain_start_image`). Shown in every
       * clip card in place of the keyframe controls. No shipped engine
       * publishes the name; the line is the mechanism. */
      startImage:
        "Keyframes are not available on the selected base model. Chained generation itself still works — switch the base model in the header to use images.",
    },
    /** Sprint 2 item 9: chain preset dropdown (`config.generation_presets`),
     * mirroring Create's `strings.single.presets` naming. */
    presets: {
      label: "Presets",
      placeholder: "Choose a preset…",
    },
    /** 台帳 §1-308: the Latent anchor accordion (MiniMax H3 only,
     * `modes/chained/LatentAnchorAccordion.tsx`). The Japanese labels and
     * hovers are the owner's wording (裁定 117 ⑥, the ramp hover ⑭); the English was approved by the owner. */
    latentAnchor: {
      heading: "Latent anchor",
      /** The heading text's hover. */
      headingHint: "As more clips are chained, the colour tone can grow stronger. This corrects it.",
      /** The heading checkbox's accessible name (it has no visible label of its own). */
      enableLabel: "Use Latent anchor",
      /** The line shown at the top of the accordion body while it cannot be used, one per reason (server order: pi-H3, one clip). */
      unavailable: {
        piH3: "Not available while pi-H3 is on.",
        singleClip: "Not available with a single clip.",
      },
      strengthLabel: "Correction strength",
      strengthHint: "How closely to bring the colour tone to clip 1's. Higher strength may blur fine detail.",
      rampLabel: "Blend-in span",
      /** The なじませ区間's hover; `frames` is the clips' overlap. */
      rampHint: (frames: number): string =>
        `The span until the correction reaches full strength. Prevents sudden colour-tone changes at the clip seams and blends them in naturally. (The first and last ${frames} frames cannot be selected.)`,
      windowLabel: "Colour reference range",
      windowHint: "The part of clip 1 the colour correction uses as its reference.",
      /** The two thumbs' accessible names. */
      windowStartLabel: "Colour reference range start",
      windowEndLabel: "Colour reference range end",
      /** A thumb's `aria-valuetext` (a frame number, 1-based). */
      frameValueText: (frame: number): string => `Frame ${frame}`,
      /** The window's read-out beside the slider. */
      windowRangeText: (start: number, end: number): string => `${start}–${end}`,
      capHeading: "Correction limits",
      capContrastLabel: "Intensity",
      capContrastHint: "Keeps the contrast and saturation correction from going too far.",
      capColorLabel: "Tint",
      capColorHint: "Keeps the brightness and hue correction from going too far.",
    },
    clipsHeading: "Clips",
    /** §1-109: the checkbox at the right end of the Clips heading (MiniMax H3
     * only) that shows every clip's Reference accordion and sends its cards. */
    referencesToggleLabel: "References",
    addClipButton: "Add clip",
    removeClipButton: "Remove clip",
    clipLabel: (index: number): string => `Clip ${index + 1}`,
    /** Each clip card's keyframes (`modes/chained/ClipKeyframes.tsx`). */
    clipKeyframes: {
      toggleLabel: "Keyframes",
      carriedOverHint: (frames: number): string =>
        `The first ${frames} frames are carried over from the previous clip, so images can't be placed there.`,
      blockedBySourceVideo: "Clip 1 can't use images while a start source is set.",
    },
    clipPromptLabel: "Unique prompt",
    clipPromptPlaceholder: "Add a unique prompt to this clip.",
    clipNumFramesLabel: "Duration",
    /** Ruling 84-6 (§1-106): the one-line note under a clip's duration when the
     * seam in front of it does not land on an audio-latent boundary. Plain
     * text in the default colour — not a warning, and never a Generate gate. */
    audioDriftNote: "The audio may drift slightly.",
    /** §1-16 長尺A2V: the "🎵 which part of the track does this clip cover?"
     * badge in a clip card's header, shown only while an audio file is attached
     * (`useChainForm.audioSegmentWindowsForClips` supplies one window per clip).
     * Seconds arrive already rounded to two decimals by `ClipCard`. */
    clipAudioWindow: {
      label: (startSec: string, endSec: string): string => `🎵 Audio ${startSec}s – ${endSec}s`,
      tooltip:
        "The part of the audio this clip covers. It overlaps slightly with the neighbouring clip (the crossfade at the seam).",
    },
    /** §1-120 (MiniMax H3): the badge on the Audios card that holds the
     * distributed long audio, inside a clip's Reference accordion — the part
     * of the long audio this clip uses (`S_i / fps` to `(S_i + F_i) / fps`,
     * recomputed from the clip lengths on every render). Seconds arrive
     * already rounded to two decimals. */
    clipReferenceA2vWindow: {
      label: (startSec: string, endSec: string): string => `🎵 Window ${startSec}s – ${endSec}s`,
      tooltip: (overlapFrames: number): string => `Overlaps the neighbouring clip by ${overlapFrames} frames.`,
    },
    clipReferenceFollow: {
      label: "Use the same references for the following clips",
      a2vBlocked: "A clip has Audio to video on.",
      followedNote: (index: number): string => `Clip ${index + 1}'s references are used.`,
    },
    minClipsError: (min: number): string => `At least ${min} clips are required (no source video attached).`,
    maxClipsReached: (max: number): string => `Maximum ${max} clips reached.`,
    totalFramesLabel: (total: number, max: number): string => `Total input: ${total} / ${max} frames`,
    totalFramesExceeded: (max: number): string => `Total frames across all clips must not exceed ${max}.`,
    outputFramesLabel: (frames: number, seconds: number): string =>
      `Predicted output: ≈${seconds.toFixed(1)}s (${frames} frames)`,
    /** 素材（末尾）v2 (2026-08-15): the BREAKDOWN form of `outputFramesLabel`,
     * used instead of it while an end source contributes a band. The screen
     * falls back to the plain label when `tail` is 0, so a chain without an end
     * source reads exactly as it always has. */
    outputFramesWithTailLabel: (frames: number, seconds: number, tailFrames: number, tailSeconds: number): string =>
      `Predicted output: ≈${seconds.toFixed(1)}s (${frames} frames) — the last ${tailSeconds.toFixed(1)}s (${tailFrames} frames) are the material`,
    overlapHeading: "Seam blending",
    overlapFramesLabel: "Seam blend width",
    overlapStrengthLabel: "Seam blend strength",
    /** The radios in the seam-blend section's place on MiniMax H3: how many
     * frames neighbouring clips share. */
    clipOverlapLabel: "Clip overlap (frames)",
    /** One choice of MiniMax H3's two frame radio groups (`clipOverlapLabel`,
     * `sourceVideo.contextFramesLabel`). */
    framesReadout: (frames: number, seconds: number): string => `${frames}f(≈${seconds.toFixed(2)}s)`,
    chunkedUpsampleLabel: "Chunked upsample",
    chunkedUpsampleHint:
      "Upsamples in memory-saving chunks so long chains don't run out of GPU memory. Recommended to leave on.",
    /** §1-14/§3-57 stage-2 window (`GenerateChainRequest.stage2_window`).
     * Copy rework (owner decision, 2026-08-09): earlier this was DELIBERATELY
     * free of the words "window"/"tile"/"latent", presenting the choice as a
     * duration the finishing pass steps by (seconds derived live from the
     * form's frame rate). The owner has since decided the opposite: the user
     * should see this as the LENGTH of the clip stage-2 cuts the draft into
     * (`vTile`, in latent frames — not the `vAdv` advance the old copy used),
     * spelled out plainly as "latent frames", with fixed approximate seconds
     * (24fps assumption, `Math.round`-free — see the literals below) rather
     * than a live frameRate-derived readout. §3-165 (owner decision
     * 2026-09-24): with the 15-step ladder every option shares ONE template,
     * {@link optionTemplate}; the numbers in it (latent frames and the
     * recommended 16:9 size at the served budget) are computed by
     * `shell/tokenBudget.ts`'s `stage2WindowOptionLabel`, and the engine name
     * is the selected base model's `/models` `display_name`. */
    stage2Window: {
      label: "Stage-2 (upscale pass) clip length",
      /** `{frames}` = vTile, `{engine}` = base-model display name,
       * `{width}×{height}` = the recommended 16:9 size for that window. When no
       * size fits, `stage2WindowOptionLabel` shows just `{frames}f`. */
      optionTemplate: "{frames}f ({engine} {width}×{height})",
      /** Two paragraphs, separated by a blank line (`\n\n`) — rendered as two
       * stacked `.field-hint` <p>s by `ChainedScreen.tsx` so the break survives
       * (that element doesn't set `white-space`, so a literal `\n` alone would
       * collapse). */
      hint:
        "A longer clip length means fewer seams, but each segment is heavier to process. Going above the resolution shown in the option's label may slow generation down because of VRAM overflow.\n\n[How it works] LTX 2.3 generation goes through three stages: Stage-1 (generate a low-resolution draft), Stage-2 (upscale the draft), then VAE decode. In chained-clip generation, Stage-1 joins your specified clip lengths into one long draft video. That draft is too long to upscale all at once in Stage-2, so it is split into fixed-length segments from the start, each upscaled separately, then rejoined. This dropdown is where you set the length used for that split — measured in latent-representation frames, not real time.",
      /** Shown when the current resolution exceeds the comfortable budget on
       * the currently-selected step. Advisory — Generate stays enabled.
       * Rewritten (修正3, 2026-08-09) to drop the seconds-based phrasing (the
       * option labels above no longer read as durations either), then split in
       * two (owner decision, 2026-08-12): this sentence states ONLY the
       * consequence and is shown on every step. §3-165 removed the old
       * "switch to 19" nudge — the option labels now carry each step's
       * recommended size instead. */
      overBudgetWarning: "Generation may slow down because of VRAM overflow.",
    },
    /** The source VIDEO the chain continues (V2V), rendered by
     * `modes/chained/SourceInputPanel.tsx`. Its counterpart at the other end
     * is {@link chained.endSource}, below the clip list. */
    sourceInput: {
      heading: "Start source",
      note: "Generates a video that continues from the attached video.",
      chooseButton: "Choose video…",
      changeButton: "Change…",
      uploadingButton: "Uploading…",
      /** Detaches the video, returning the screen to from-scratch mode. */
      clearButton: "Clear",
      none: "No source selected.",
      videoPlaceholderAlt: "Source video",
      /** The attached file's name line, with the material's pixel size appended
       * (owner request 2026-08-10: it is what the width/height sliders below
       * are being matched against). Same shape as Retake's `sourceReadout`: the
       * size is dropped entirely — name only — when it isn't known, which is
       * `null`/`0` from `useChainForm.sourceMediaSize` (probe failed, or the
       * file reports no dimensions). */
      sourceReadout: (fileName: string, width: number, height: number): string =>
        width > 0 && height > 0 ? `${fileName} — ${width} x ${height}` : fileName,
    },
    sourceVideo: {
      contextFramesLabel: "Context frames",
      contextFramesHint: (frames: number): string => `${frames} frames carried over from the source video.`,
      contextFramesError: "Context frames must be less than the first clip's duration.",
    },
    /** 素材（末尾）: the mirror image of `sourceInput` above — ONE image or video
     * the generated chain must END with (`GenerateChainRequest.end_source`),
     * rendered by `modes/chained/ChainEndSourcePanel.tsx` inside its own
     * accordion directly below the clip list.
     *
     * 窓内モード (2026-08-17): the card came back after the 2026-08-16
     * 非露出化. What changed underneath is that the material is frozen onto the
     * LAST 8 FRAMES OF THE CLIP rather than appended after it, so the output no
     * longer gets longer — which is what every readout below now says.
     *
     * The card shows AT MOST ONE note at a time (a single always-mounted line,
     * so it never reflows) — the keys below are listed in that priority order:
     * the two conflicts, the two length failures, the still-image warning, the
     * attached video's anchor readout, then the unattached hint. The quality
     * warning is NOT part of that rotation: it is its own banner below the note,
     * because it is about the CLIP rather than about the material. */
    endSource: {
      /** Also the `<summary>` text of the accordion `ChainedScreen` wraps the
       * panel in (`showHeading={false}` on the panel itself then). */
      heading: "End source",
      /** 2026-08-16 (owner wording): one sentence for what the card does, the
       * exact mirror of `sourceInput.note`'s own new sentence. */
      note: "Generates a video that ends with the attached material (video or image).",
      chooseButton: "Choose image or video…",
      changeButton: "Change…",
      uploadingButton: "Uploading…",
      /** Deliberately NOT "Clear" — `chained.sourceInput.clearButton` uses that
       * exact text and both cards are mounted on the same screen at once, so a
       * screen reader (and a `getByRole` query) would see two identically-named
       * buttons. Same reasoning as `referenceVideo`'s own "Remove reference
       * video". */
      clearButton: "Remove end source",
      none: "No end source attached.",
      videoPlaceholderAlt: "End source video",
      /** A READOUT of the fixed anchor, not a control's label — the v1
       * `contextFramesLabel` slider caption is gone with the slider. 窓内モード:
       * the parenthesis is the headline, since the whole point of the change is
       * that attaching material no longer lengthens the result. */
      contextFramesHint: (frames: number): string =>
        `The last ${frames} frames of the generated video are frozen onto the start of the material (the video does not get longer).`,
      /** Image-only. The exact sentence agreed with the owner — the still image
       * is frozen for the API minimum of 8 frames. */
      stillImageNote: "The last 8 frames will be a still image.",
      /** Priority 3: the attached VIDEO is below the 9-frame floor (the 8-frame
       * anchor plus the causal VAE's keyframe primer), so it cannot supply the
       * anchor at all. */
      tooShortNote: "The end source needs to be 9 frames or longer.",
      /** 窓内モード品質警告: shown BELOW the priority note, not inside it — it is
       * about the CLIP's length rather than the material's, so it can be true at
       * the same time as any of the readouts above. `maxFrames` is one stage-2
       * window in pixel frames (169 standard / 145 high-resolution), and the
       * sentence names it twice on purpose: once as the boundary that was
       * crossed, once as the value to type in.
       *
       * 逆順Chained (2026-08-18, second stage): SINGLE-CLIP ONLY
       * (`useChainForm`'s `endSourceQualityLimitFrames` now gates on
       * `clips.length === 1`) — the ceiling is based on クリップ1本のときの
       * 実験結果 (§62's reconnaissance experiment ran the window-internal case
       * exclusively), so it says nothing about a multi-clip reverse chain and
       * is silent there rather than mis-warning. */
      qualityWarning: (maxFrames: number): string =>
        `Past ${maxFrames} frames, the generated video loses quality.`,
      /** §1-22 (owner wording, 2026-08-18): the multi-clip counterpart of
       * `qualityWarning` above — shown on the REVERSE chain only
       * (`useChainForm`'s `isReverseEndSource`: material in the end slot, 2+
       * clips, and NO start source; a `bridge` chain carries no warning),
       * regardless of any single clip's length. Mutually exclusive with
       * `qualityWarning`'s own trigger (`endSourceQualityLimitFrames` only
       * ever fires at `clips.length === 1`) — see
       * `useChainForm.endSourceMultiClipQualityWarning`'s doc comment. */
      multiClipQualityWarning:
        "Chaining multiple clips together with an end source attached lowers the quality of the generated result.",
      /** のりしろ既定値1 (2.6(e), 逆順Chained second stage): shown while 素材
       * （末尾）meets a 2nd (or later) clip — the moment `overlapFrames` gets
       * nudged to 1 on the user's behalf. States that the value is still a
       * plain slider, not a locked-in setting. */
      reverseOverlapHint: "The seam blend width was set to 1 for this multi-clip end source. You can still change it.",
      /** Priority 4: the material's length could not be established at all
       * (the server reported none and the attach carried no measurement). Says
       * what to DO, since there is nothing to fix about the file itself. */
      lengthUnknownNote: "The length of the end source could not be determined. Attach it again, or use a different file.",
      /** If the material has an audio track, it is now always frozen into the
       * tail along with the video (バッチ3・2026-08-18: the anchor's audio is
       * no longer generated independently — it's carried in whenever present).
       * Materials without audio, and still images, fall back to independent
       * generation for the tail, same as before. Unconditionally rendered, so
       * the wording must stay correct for every material type. */
      audioModeNote:
        "If the material has audio, it is carried into the tail as well (materials without audio, and still images, generate audio independently).",
      /** バッチ1 (2026-08-18): the anchor's fixed-strength slider
       * (`end_source.strength`). `overlapStrength`'s exact label pattern. */
      strengthLabel: "End source strength",
      /** Stage-2 always re-hard-freezes regardless of `strength`, so the
       * sentence can flatly promise the final frame — only the APPROACH to it
       * (Stage-1's blend) is what softens. Audio (バッチ3・2026-08-18) is
       * hard-frozen unconditionally and never follows `strength` at all. */
      strengthHint:
        "At 1.00 the ending matches the material exactly. Lower values blend into it more loosely (the final frame is still exactly the material — and audio always stays exactly the material, regardless of strength).",
      /** Priority 1/2 (errors). Deliberately the SHORT form, matching
       * `sourceAudio`/`referenceVideo`'s own conflict lines; the
       * Generate-reasons note below the button carries the remedy. */
      conflictsWithAudio: "An end source and a2v can't be combined.",
      conflictsWithReference: "An end source and IC-LoRA can't be combined.",
    },
    /** §1-16 長尺A2V: Chain's own audio slot (`modes/chained/ChainAudioPanel.tsx`),
     * the multi-clip counterpart of Create's `create.sourceAudio`. One track is
     * attached to the WHOLE chain and the server assigns each clip its own slice
     * of it; the ↔️ button re-lays the clip list over the measured length.
     *
     * The card shows AT MOST ONE note at a time (a single always-mounted line,
     * so the panel never reflows) — the keys below are listed in that priority
     * order: hard attach error, V2V conflict, unmeasurable length, the 24-clip
     * ceiling, then a plain leftover-tail note. */
    sourceAudio: {
      /** W3 レイアウト再構成 (2026-08-11): this is now also the `<summary>`
       * text of the accordion `ChainedScreen` wraps `ChainAudioPanel` in
       * (`showHeading={false}` on the panel itself then, so the text isn't
       * doubled) — matches `single.sourceAudio.heading`'s own wording
       * verbatim rather than the previous chain-specific "(long A2V)" gloss. */
      heading: "Audio to video (A2V)",
      note: "Attach one audio file and each clip is automatically assigned its own part of it. Can't be combined with a source video (V2V).",
      audioPlaceholderAlt: "Audio file",
      chooseButton: "Choose audio file…",
      changeButton: "Change audio file…",
      uploadingButton: "Uploading…",
      clearButton: "Remove audio",
      none: "No audio file attached.",
      /** The ↔️ auto-fit button. Named in `chain.generateReasons.audioTooShort`/
       * `chainLayoutInvalid` and in the two failure toasts, so all four must be
       * changed together if this label ever changes. */
      adjustButton: "↔️Adjust the duration",
      /** The slider feeding the auto-fit: the length every clip it is free to
       * resize gets (8n+1, `chainUtils.ADDED_CLIP_FRAMES_DEFAULT` = 257). */
      addedClipFramesLabel: "Added clip length",
      /** Hard attach rejection (`audioAttachError === "tooLong"`): longer than the
       * biggest chain that can exist. The seconds are derived from the current
       * frame rate / seam width (`chainUtils.maxChainAudioLatents`). */
      tooLongError: (maxSeconds: number): string =>
        `The audio is too long. Chained can handle about ${maxSeconds} seconds at most (24 clips x 481 frames). Use a shorter file.`,
      /** Both slots filled. Deliberately the SHORT form — the Generate-reasons
       * note below the button carries the "remove one of them" remedy. */
      conflictsWithSourceVideo: "V2V and A2V can't be combined.",
      probeFailed:
        "Couldn't read the audio length. Auto-adjust is unavailable (the server checks the length instead).",
      /** Owner feedback 2026-08-10: both notes open with the SAME "why" clause
       * (the video is shorter than the audio) — the 24-clip-ceiling variant only
       * adds the remedy. Keeping the openings identical is deliberate: seeing
       * one note replaced by the other must never read as two different
       * diagnoses. */
      atMaxClipsNote: (unusedSeconds: string): string =>
        `The video is not long enough, so about ${unusedSeconds}s at the end of the audio won't be used. Raise the added clip length, or use a shorter audio file.`,
      surplusNote: (unusedSeconds: string): string =>
        `The video is not long enough, so about ${unusedSeconds}s at the end of the audio won't be used.`,
      /** One per `audioFit.AudioFitOutcome`. `adjusted`/`cappedAtMaxClips` share
       * the success line; the two failures each name a concrete way out —
       * `cannotFit` MUST mention lowering the slider, because the resolver's
       * smallest possible chain is the slider value (Step F1 hand-off). */
      fitToast: {
        adjusted: (durationSec: number): string =>
          `Adjusted the clips to match the ${durationSec.toFixed(2)}s audio.`,
        alreadyFits: "The clips already match the audio length.",
        cannotFit:
          "Couldn't adjust. The clips are too long for the audio, or the added clip length is too large. Remove a clip, or lower the added clip length.",
        noFlexibleClips:
          "Couldn't adjust. Every clip has been edited by hand, so there is no card left to change. Add a clip.",
      },
      /** §1-120: the distribute mode (MiniMax H3 with
       * `constraints.chain.source_audio`) — the audio is put, uncut, into one
       * Audios card of every clip's Reference accordion. `distributeButton` is
       * named in `longTooShortWarning` and two Generate reasons, so all of
       * them change together. */
      h3: {
        distributeButton: "Distribute to each clip",
        probeFailed:
          "Couldn't read the audio length. Distributing puts the audio into each clip without changing the clip lengths (the server checks the length instead).",
        unusedTailNote: (unusedSeconds: string): string =>
          `The video is not long enough, so about ${unusedSeconds}s at the end of the audio won't be used.`,
        /** On the clip's Audios card holding the long audio, when the clip ends
         * past the audio's end. */
        longTooShortWarning: "The audio is too short. Press \"Distribute to each clip\".",
        toast: {
          distributed: (durationSec: number): string =>
            `Distributed the ${durationSec.toFixed(2)}s audio to each clip.`,
          distributedUnknownLength:
            "Distributed the audio to each clip (its length is unknown, so the clip lengths were left as they are).",
          tooShortForChain:
            "The audio is too short for Chained (at least 2 clips are needed). Use A2V on Single for short audio.",
          /** Clips with no free Audios card: nothing was overwritten. */
          noFreeSlot: (clipNumbers: readonly number[]): string =>
            clipNumbers.length === 1
              ? `Clip ${clipNumbers[0]} has no free audio card, so the audio was not put there. That clip's references are sent as they are.`
              : `Clips ${clipNumbers.join(", ")} have no free audio card, so the audio was not put there. Those clips' references are sent as they are.`,
        },
      },
      /** §1-120: the y/n shown only when the distribution shortens or removes a
       * clip the user has edited. Clip numbers are 1-based. */
      confirm: {
        title: "Change the clips?",
        body: (shrunk: readonly { clip: number; from: number; to: number }[], removed: readonly number[]): string => {
          const parts: string[] = [];
          for (const s of shrunk) parts.push(`clip ${s.clip} will be shortened from ${s.from} to ${s.to} frames`);
          if (removed.length === 1) parts.push(`clip ${removed[0]} will be removed`);
          else if (removed.length > 1) parts.push(`clips ${removed.join(", ")} will be removed`);
          const text = parts.length > 1 ? `${parts.slice(0, -1).join(", ")}, and ${parts[parts.length - 1]}` : (parts[0] ?? "");
          return `${text.charAt(0).toUpperCase()}${text.slice(1)}.`;
        },
        confirmLabel: "Yes",
        cancelLabel: "No",
      },
    },
    /** §1-15 (clip-wise IC-LoRA reference), plan F3/F7: Chain's own reference-
     * video card (`modes/chained/ChainReferencePanel.tsx`) — ONE video attached
     * to the whole chain, sliced by frame number so each clip's stage-1 pass
     * gets its own window of it. Structured like `sourceAudio` above (a
     * card-wide drop target, 🔁 clear / 📁 choose, a thumbnail, one
     * always-mounted priority note) but with no auto-fit button and no seconds
     * readout — the slicing is by FRAME NUMBER, so a duration would only invite
     * the wrong mental model (`fpsNote` says so directly).
     *
     * The always-mounted note (`chain-reference-note`) shows AT MOST ONE line,
     * in this priority order: `conflictsWithSourceVideo` (error) >
     * `probeFailed` > `shortReferenceNote` (attached and fine) > `none`
     * (unattached). Labels/hints deliberately reuse `single.referenceVideo`'s
     * wording where the two panels say the exact same thing (the strength
     * sliders, the control-LoRA picker) — duplicated here rather than shared
     * cross-namespace since the two forms hold independent material. */
    referenceVideo: {
      /** W3 レイアウト再構成 (2026-08-11): this is now also the `<summary>`
       * text of the accordion `ChainedScreen` wraps `ChainReferencePanel` in
       * (`showHeading={false}` on the panel itself then) — matches
       * `single.referenceVideo.heading`'s own wording verbatim rather than
       * the previous chain-specific "(multi-clip IC-LoRA)" gloss. */
      heading: "Reference video (IC-LoRA)",
      /** Always-mounted, regardless of attach state — the slicing is by FRAME
       * NUMBER (not seconds), which is easy to get wrong if the reference and
       * the generated video run at different frame rates. */
      fpsNote:
        "We recommend using the same frame rate for the reference video and the generated video: the reference is read frame by frame, not by seconds.",
      videoPlaceholderAlt: "Reference video",
      chooseButton: "Choose reference video…",
      changeButton: "Change reference video…",
      uploadingButton: "Uploading…",
      /** Deliberately NOT "Clear" — `chained.sourceInput.clearButton` uses
       * that exact text and both cards are mounted on the same screen at
       * once, so a screen reader (and a `getByRole` query) would see two
       * identically-named buttons. Same reasoning as `sourceAudio`'s own
       * "Remove audio". */
      clearButton: "Remove reference video",
      /** The attached file's measured pixel size, e.g. "1280×768". Only shown
       * once `referenceMediaSize` is known — no duration counterpart (see the
       * card's own doc comment for why). */
      resolutionLabel: (width: number, height: number): string => `${width}×${height}`,
      controlLoraLabel: "Control LoRA",
      controlLoraNoneOption: "Select a control LoRA…",
      controlLoraStrengthLabel: "Control LoRA strength",
      conditioningAttentionStrengthLabel: "Conditioning attention strength",
      referenceVideoStrengthLabel: "Reference video strength",
      /** Priority 1 (error): the V2V source video and the reference video are
       * mutually exclusive — deliberately the SHORT form, matching
       * `sourceAudio.conflictsWithSourceVideo`; the Generate-reasons note below
       * the button (`referenceConflictsWithSourceVideo`) carries the remedy.
       * "v2v (video extension)" / "IC-LoRA" is the shared terminology for this
       * conflict pair on this screen (2026-08-11 owner feedback) — both the
       * short form here and the remedy form below use it, so the same
       * conflict is never described in two different vocabularies. */
      conflictsWithSourceVideo: "v2v (video extension) and IC-LoRA can't be combined.",
      /** Priority 2: the ready upload's resolution could not be read
       * (`referenceMediaSize === null` while `status === "ready"`). */
      probeFailed: "Couldn't read the reference video's resolution.",
      /** Priority 3: attached, measured, no conflict — a static reminder (no
       * numbers to fill in, since the server does the actual frame-count
       * accounting; the FE only knows the clip layout, not the reference's own
       * frame count until it is probed for a duration this panel doesn't
       * probe for). */
      shortReferenceNote:
        "If the reference video is shorter than the generated duration, the remainder generates without a reference.",
      /** Priority 4: nothing attached yet. */
      none: "No reference video attached.",
      /** Plan F5: `.warning-banner-mild` (amber, non-blocking, never added to
       * `validityReasons`) shown next to the stage-2 `overBudgetWarning` above
       * when a reference is active AND the longest clip would exceed the
       * stage-1 comfort token budget (`shell/tokenBudget.ts`'s
       * `isChainStage1OverBudget`) at the current resolution. */
      stage1OverBudgetWarning:
        "A clip is too long: VRAM spill may slow down generation. We recommend shortening each clip's frame count or lowering the video resolution.",
    },
    /** W7: Chain-only Generate-disabled reasons (`GenerateReasonsNote`, below the
     * button). `promptEmpty`/`dimensionsOffGrid`/`cropInvalid` reuse Create's
     * `create.generateReasons`; the total-frames/source-not-ready reasons
     * reuse the existing field-adjacent banners (`totalFramesExceeded`/
     * `sourceVideo.contextFramesError`), and the count reason uses
     * `minClipsError`, which only this list shows. `uploadInFlight`
     * is the single reason the three overlapping source gates normalize to
     * (R3). §1-15's reference lines that Create words identically
     * (`referenceNeedsLoras`/`attachReferenceVideo`/`referenceUploading`) are
     * likewise NOT duplicated here — only the Chain-specific ones are. */
    generateReasons: {
      clipFramesOffGrid: "Set each clip's frame count to a valid value.",
      uploadInFlight: "Wait for the upload to finish.",
      clipTooShortForOverlap: (n: number): string =>
        `With the current SEAM BLEND settings, each clip requires at least ${n} frames.`,
      /** §1-6 ゲートB: the range of the source video that will actually be used
       * is shorter than `context_frames` (the server would 422). */
      sourceVideoTooShortForContext:
        "The range used from the source video is too short for the number of carried-over frames. Use a longer range, or lower the carried-over frame count.",
      /** §1-6: the trim was requested but not applied — the stored upload is the
       * whole file, so generating would continue from the wrong footage. */
      sourceTrimFailed:
        "The source video's range could not be cut out. The plugin may be out of date — update it, or pick the file again to run with the whole video.",
      /** §1-14/§3-57: the selected finishing-pass step cannot hold this many
       * carried-over frames (the server would 422). */
      contextFramesTooLongForWindow: (maxFrames: number): string =>
        `With the current Stage-2 clip length, at most ${maxFrames} frames can be carried over from the source video. Lower the carried-over frame count, or choose a longer clip length.`,
      /** §1-16 長尺A2V. `audioUploading` is deliberately absent — that code reuses
       * `create.generateReasons.audioUploading` verbatim, since it is the exact
       * same sentence about the exact same upload. */
      audioConflictsWithSourceVideo:
        "V2V and A2V can't be combined. Remove either the source video or the audio.",
      audioNotReady: "Attach the audio file again (the upload failed).",
      audioTooShort: "The audio is too short. Shorten the video, or press ↔️Adjust the duration.",
      audioTooShortForChain: "Use Single for short audio — Chained needs at least 2 clips.",
      audioTooLong: "The audio is too long for Chained. Use a shorter file.",
      chainLayoutInvalid:
        "This clip layout doesn't align with the audio timeline at this frame rate. Press ↔️Adjust the duration, or change a clip length.",
      /** §1-120 (MiniMax H3's distribute mode), composed by `ChainedScreen`
       * (`h3ChainAudio.h3ChainA2vReasons`). The V2V clash reuses
       * `audioConflictsWithSourceVideo` verbatim so the note shows one line. */
      chainA2vReferencesOff: "An audio file is attached. Turn References on.",
      chainA2vNotDistributed:
        "The audio has not been distributed to the clips. Press \"Distribute to each clip\", or remove the audio with 🔁.",
      chainA2vAudioTooShort: "The audio is too short. Press \"Distribute to each clip\".",
      clipA2vAudioTooShort: (clipNumbers: readonly number[]): string =>
        clipNumbers.length === 1
          ? `The audio of clip ${clipNumbers[0]} is too short. Use a longer audio, or lower the frame count.`
          : `The audio of clips ${clipNumbers.join(", ")} is too short. Use longer audio, or lower the frame counts.`,
      clipKeyframesInvalid: (clipNumbers: readonly number[]): string =>
        `${clipNumbers.length === 1 ? "Clip" : "Clips"} ${clipNumbers.join(", ")}: some images are out of range or share a position. Move or remove them.`,
      clipA2vAudioMissing: (clipNumbers: readonly number[]): string =>
        clipNumbers.length === 1
          ? `Clip ${clipNumbers[0]}: attach the audio to use for Audio to video.`
          : `Clips ${clipNumbers.join(", ")}: attach the audio to use for Audio to video.`,
      /** §1-15 参照動画: the Chain-specific reference lines. The "choose a
       * control LoRA" / "attach a reference video" / "wait for the upload"
       * cases reuse `create.generateReasons` verbatim (same rule, same
       * remedy) — see `modes/chained/generateReasonMessages.ts`. */
      referenceNotReady: "Attach the reference video again (the upload failed).",
      /** §1-15 W4 (2026-08-11): the reference-slot twin of `sourceTrimFailed`
       * above — the right-click route asked for the object's ribbon range but
       * the response did not confirm the cut, so the stored upload is the whole
       * file. Worded as `referenceNotReady`'s sibling (same slot, same remedy)
       * rather than reusing Create's longer sentence. */
      referenceTrimFailed: "Attach the reference video again (its range could not be cut out).",
      referenceConflictsWithSourceVideo:
        "v2v (video extension) and IC-LoRA can't be combined. Remove either one.",
      referenceDimensionsOffGrid:
        "With a reference video attached, the width and height must both be multiples of 128. Set them to valid values.",
      /** Owner decision 2026-08-11: depth adapters are blocked on Chain
       * UNCONDITIONALLY (not only past one clip) — deliberately stricter than
       * the server, which still accepts depth on a single-clip chain. The
       * dropdown still lists depth adapters; this is a generate-time block,
       * not a removed option. */
      depthChainUnsupported: "An unimplemented IC-LoRA adapter is selected.",
      /** 素材（末尾）: one line per end-source code. Every one of them names a
       * concrete way out, like the audio/reference blocks above. */
      endSourceUploading: "Wait for the end source upload to finish.",
      endSourceNotReady: "Attach the end source again (the upload failed).",
      endSourceTrimFailed: "Attach the end source again (its range could not be cut out).",
      endSourceConflictsWithAudio: "An end source and a2v can't be combined. Remove either one.",
      endSourceConflictsWithReference: "An end source and IC-LoRA can't be combined. Remove either one.",
      /** The v1 geometry lines (`endContextFramesInvalid` /
       * `…TooLongForWindow` / `…TooLongForClip`) are gone with the rules they
       * explained; these replace them. The first two say the same thing as the
       * CARD's own note — deliberately, per the existing convention that the card
       * states the fact and this note below the button states the fix. */
      endSourceTooShort: "The end source needs to be 9 frames or longer. Use a longer video.",
      endSourceLengthUnknown:
        "The length of the end source could not be determined. Attach it again, or use a different file.",
      /** 窓内モード: only reachable on a SINGLE-clip chain (逆順Chained,
       * 2026-08-18, exempts 2+ clips from this floor — see
       * `endSourceAudioOverlapBudget` below for what replaces it there). */
      endSourceNeedsOverlap:
        "An end source can't be used with a seam blend width of 1. Set the seam blend width to 2 or more.",
      /** 逆順Chained (2026-08-18, second stage): the 2+-clip counterpart of
       * `endSourceNeedsOverlap` — the audio-overlap budget mirror
       * (`chainUtils.endSourceAudioOverlapOk`). Same remedy, worded generically
       * since the exact width that fixes it depends on frame rate and clip
       * length. */
      endSourceAudioOverlapBudget:
        "This end source's clip lengths leave no audio overlap budget for the joins. Raise the seam blend width.",
      /** §1-106: `clipTooShortForOverlap`'s twin on MiniMax H3 (no seam blend
       * setting exists there to blame): the first clip's floor, then every
       * later clip's. */
      clipTooShortForFixedOverlap: (first: number, later: number): string =>
        `Make the first clip at least ${first} frames long, and every later clip at least ${later} frames long.`,
      /** §1-106: material left in a panel the selected base model has
       * closed (attached before a base-model switch). */
      materialInClosedPanel:
        "Material that cannot be used on the selected base model is still attached. Remove it.",
    },
    generateButton: "Generate",
    generatingButton: "Generating…",
    /** U-R1: Generate button label while another job is already running. */
    busyButton: "Busy…",
  },
  /** Batch A2V (webui-B): the collapsible "run A2V overnight against a whole
   * folder of audio files" panel embedded in the Create screen. Mirrors
   * `Nz-Videomni/gradio_ui/ui.py`'s batch accordion copy (`L("batch_*")`
   * keys), condensed to what `BatchSection.tsx`/`BatchTable.tsx` need. Width/
   * height/fps/seed field labels are intentionally NOT duplicated here — the
   * panel reuses `create.size`/`create.duration`/`create.seed`/
   * `chain.chunkedUpsampleLabel` verbatim. */
  batch: {
    heading: "Batch A2V",
    /** Required on-screen notice (owner decision 2026-07-19): summarizes what
     * the batch actually does and where its output lands. */
    notice:
      "Creates one video for each audio file in the selected folder, all in a single run. (output folder will be automatically created next to the audio data folder)",
    wavDir: {
      label: "Audio folder",
      button: "Choose audio folder…",
      /** D1: the only place the panel tells the user that an image folder on
       * its own is a valid input, and what it then does. */
      none: "No audio folder selected. (Choosing only an image folder switches to i2v mode, which makes one video per image.)",
    },
    imgDir: {
      label: "Image folder (optional)",
      button: "Choose image folder…",
      none: "No image folder selected — a row's own image falls back to the audio folder.",
    },
    outDir: {
      label: "Output folder",
      button: "Choose output folder…",
      auto: (path: string): string => `Auto: ${path}`,
      none: "No output folder yet — choose an audio folder or an image folder first.",
    },
    promptMode: {
      label: "How the additional prompt is used",
      add: "Add to the prompt",
      replace: "Replace the prompt",
    },
    /** N7 (PENDING §6): shared keyframe(s) backing `Shared`-image rows —
     * mirrors Create/Chain's `create.keyframes` panel, reused verbatim via
     * `KeyframesPanel`. */
    sharedKeyframes: {
      /** Batch A2V Shared spec change (2026-07-18): rows whose Image column
       * is "Shared" now always use the first image from the Single screen's
       * KEYFRAMES panel as frame 0; any further keyframes there are ignored. */
      note: "Rows whose Image column is \"Shared\" use the first image in the Single screen's KEYFRAMES panel as frame 0. Any images after the first are not used.",
      missingWarning:
        "At least one row uses the Shared image, but the Single screen's KEYFRAMES panel has no image yet. Add at least one image there to use Shared.",
    },
    scanButton: "Scan folder",
    scanningButton: "Scanning…",
    scanError: (message: string): string => `Scan failed: ${message}`,
    table: {
      queue: "#",
      wav: "Audio file",
      duration: "Duration",
      image: "Image",
      prompt: "Additional prompt",
      stat: "Status",
      output: "Output",
      resetButton: "Reset to Waiting",
      empty: "No rows yet — choose an audio folder or an image folder and scan it.",
      /** D2: an i2v row has no audio file at all, so its audio cell states the
       * mode instead. The column heading stays "Audio file". */
      i2vRowLabel: "i2v mode",
      /** N5 "A1: プロンプト直接編集" — the per-row additional prompt
       * `<input>`'s aria-label. */
      promptInputLabel: "Additional prompt",
      /** N5 "A2: 共通プロンプト流し込み" — button that overwrites a row's
       * additional prompt with the panel's own prompt verbatim. */
      copyCommonPromptButton: "Use the prompt",
      /** N5 "A3: 行別画像割当" — the row image `<select>`'s aria-label. */
      imageSelectLabel: "Row image",
    },
    stat: {
      waiting: "Waiting",
      generating: "Generating",
      done: "Done",
      failed: "Failed",
      skip: "Skip",
    },
    summary: (done: number, total: number): string => `${done} / ${total} done`,
    currentRow: (wav: string): string => `Processing: ${wav}`,
    startButton: "Start batch",
    runningButton: "Running…",
    stoppingButton: "Stopping…",
    stopButton: "Stop",
    /** U4 guard 1: the shared width/height (owned by the Single form now) must
     * be multiples of 64, or every row 422s. Blocks Start. */
    resolutionOffGrid: (multiple: number): string =>
      `Width and height must be multiples of ${multiple}. Fix the size on the Single form above before starting.`,
    /** U4 guard 2: the FPS and DURATION in effect at scan time were baked into
     * each row's frame count — if either changed since, the rows are stale.
     * Blocks Start. */
    fpsMismatch: "The FPS or DURATION differs from when the folder was scanned. Frame counts will be recalculated automatically with the current values when the batch starts.",
    /** U4 guard 3: a reference video (IC-LoRA, 128 grid) is active on the
     * Single form. Warning only — does not block Start. */
    icLoraActiveWarning: "A reference video (IC-LoRA) is active on the Single form, so the batch uses its 128-grid resolution.",
    /** §1-7 相互ロック: the shared run lock (`shell/runLock.ts`) is held by
     * another batch panel. Blocks Start. */
    lockedByOther: BATCH_LOCKED_BY_OTHER_EN,
    /** §1-7 相互ロック 第2段: the backend is occupied — its single job slot is
     * taken, or a model load is in flight — the same gate Batch i2v-long's
     * `blockReasons.jobActive` states. The KEY keeps its original name (it is
     * the block-reason code the form pushes); only the copy covers both. */
    jobActive: "The server is busy: another job is running, or a model is being loaded. Only one runs at a time — wait for it to finish before starting the batch.",
    /** Runnable rows whose composed prompt (Single prompt + the row's
     * Additional prompt, `<lora:>` tags stripped) is empty. Blocks Start. */
    promptEmptyRows: (queues: string): string =>
      `These rows would be sent with an empty prompt: ${queues}. Write a prompt on the Single form above, or in each row's Additional prompt column.`,
    /** §3-98 P5: the loaded base model's engine declares a feature the panel
     * needs as unsupported. Disables the whole panel; engine-neutral wording,
     * since which feature is missing is not something the user can act on. */
    unavailableOnBaseModel: "The batch panel is not available for this base model. Switch the base model in the header to use it.",
    /** Skip badge tooltips (owner decision 2026-07-19), keyed by
     * `BatchRow.skipReason` (`manifestMerge.ts`). Skip rows are excluded from
     * re-judging on Start, so raising DURATION/lowering FPS alone does not
     * bring an `over-cap` row back — the row must be manually re-queued
     * with 🔁 first, which is why that step is spelled out here. */
    skipReasons: {
      "wav-only-alpha": "Not a .wav file, or its length could not be read.",
      "over-cap":
        "Audio is longer than the current DURATION limit. Raise DURATION (or lower FPS), press 🔁 to re-queue the row, then start.",
    },
  },
  /** Batch i2v-long (§1-7): the collapsible "one long video per image" panel
   * embedded in the CHAIN screen (Batch A2V, above, lives in Create — the two
   * are deliberately kept apart). Every generation parameter comes from the
   * Chained form itself, so — exactly like `batch` — no size/duration/seed
   * field labels are duplicated here. */
  batchI2vLong: {
    /** 2026-07-30 owner feedback: the panel is explicitly labelled a prototype,
     * and the two long explanatory paragraphs that used to sit here (`notice` /
     * `chainSettingsNote`) were removed — the behaviour they described (do not
     * close the window, what Stop does, "settings come from the Chained
     * form") is documented in `Docs/BATCH_I2V_WORKORDER.md` instead. */
    heading: "Batch i2v-long (prototype)",
    /** Per-image output length readout. NEVER use a `Clip n/m` wording here —
     * `App.chained.test.tsx` selects clip cards with `/Clip \d\/\d/`. */
    chainSummary: (clips: number, frames: number, seconds: number): string =>
      `${clips} clips · ${frames} frames · ~${Math.round(seconds)}s per image`,
    imgDir: {
      label: "Image folder",
      button: "Choose image folder…",
      none: "No image folder selected.",
    },
    outDir: {
      label: "Output folder",
      button: "Choose output folder…",
      auto: (path: string): string => `Auto: ${path}`,
      none: "No output folder yet — choose an image folder first.",
    },
    /** 2026-07-30 owner feedback: there is no batch-wide extra prompt any more
     * (writing one was no different from editing the prompt itself) —
     * each ROW has its own additional prompt column, and this one radio pair
     * says how that additional prompt combines with the main prompt.
     * Same wording shape as Batch A2V's `batch.promptMode`. */
    promptMode: {
      label: "How the additional prompt is used",
      add: "Add to the prompt",
      replace: "Replace the prompt",
    },
    scanButton: "Scan folder",
    scanningButton: "Scanning…",
    scanError: (message: string): string => `Scan failed: ${message}`,
    table: {
      queue: "#",
      image: "Image",
      prompt: "Additional prompt",
      stat: "Status",
      output: "Output",
      resetButton: "Reset to Waiting",
      empty: "No rows yet — choose an image folder and scan it.",
      /** The per-row additional prompt `<input>`'s aria-label (Batch A2V's
       * `batch.table.promptInputLabel` equivalent). */
      promptInputLabel: "Additional prompt",
      /** 📝: overwrites a row's additional prompt with the main prompt
       * verbatim — the counterpart of Batch A2V's
       * `batch.table.copyCommonPromptButton`. */
      copyChainPromptButton: "Use the prompt",
    },
    stat: {
      waiting: "Waiting",
      generating: "Generating",
      done: "Done",
      failed: "Failed",
    },
    summary: (done: number, total: number): string => `${done} / ${total} done`,
    currentRow: (image: string): string => `Processing: ${image}`,
    startButton: "Start batch",
    runningButton: "Running…",
    stoppingButton: "Stopping…",
    stopButton: "Stop",
    /** Every reason Start is disabled, listed one by one — an opaque "the
     * chain settings are invalid" would leave the user with no way to find out
     * what to fix. Chain's own `validityReasons` are expanded alongside these
     * through `chain.generateReasons`/`create.generateReasons`. */
    blockReasons: {
      imgDirMissing: "Choose the image folder to run.",
      outDirMissing: "Choose an output folder.",
      noRows: "Scan the image folder first.",
      noRunnableRows: "Every row has finished. Press 🔁 on a row to run it again.",
      sourceVideoAttached:
        "A source video is attached to the Chained form. Clear it — each image has to start its own chain, so the video would replace every image.",
      /** §1-16 長尺A2V: the audio counterpart of `sourceVideoAttached`. The batch
       * strips `source_audio` from every row it sends, so an attached track would
       * silently do nothing — better to say so than to run the whole batch
       * without the audio the user attached. */
      sourceAudioAttached:
        "An audio file is attached to the Chained form. Remove it — this batch generates from images only and does not send the audio.",
      /** §1-15 参照動画: the reference-video counterpart of the two lines above.
       * The batch strips `reference_video_id` (and both strengths) from every
       * row it sends, so an attached reference would silently do nothing. */
      referenceVideoAttached:
        "Remove the IC-LoRA reference video — this batch generates from images only.",
      /** 素材（末尾）v2: the end-slot counterpart of the three lines above. The
       * batch strips `end_source` from every row it sends, so an attached
       * material would silently do nothing — and every result would be shorter
       * than the Chained form's predicted output claimed. */
      endSourceAttached:
        "Remove the end source — this batch generates from images only, and does not send the end material.",
      clipsTooFew: "Chained needs at least 2 clips when no source video is attached. Add a clip.",
      promptEmpty: "Fill the main prompt, or a row's own Additional prompt column.",
      unknownLoraTag: "The prompt has a LoRA name that does not exist. Fix or remove the tag.",
      jobActive: "The server is busy: another job is running, or a model is being loaded. Wait for it to finish.",
      /** The shared run lock (`shell/runLock.ts`) is held by another batch
       * panel — only one batch runs at a time. */
      lockedByOther: BATCH_LOCKED_BY_OTHER_EN,
    },
    /** Row-aware variant of the `promptEmpty` block reason above: once the
     * folder has been scanned the panel knows exactly WHICH rows are at fault,
     * so it names them. Kept out of `blockReasons` (plain sentences consumed
     * by `GenerateReasonsNote`) because it is a function. */
    promptRowIssues: {
      empty: (queues: string): string =>
        `These rows would be sent with an empty prompt: ${queues}. Fill the main prompt, or each row's Additional prompt column.`,
    },
    /** Advisory notes — none of these blocks Start. */
    notes: {
      seedFixed: "The seed is fixed, so every image is generated with the same seed. Set the seed to -1 on the Chained form to vary it per image.",
      clipImagesIgnored: "Images on the Chained form's clips are not used — each row's own image becomes the opening frame.",
      concurrency: "Only one batch runs at a time, and Generate on the Chained form is unavailable while this batch is running.",
    },
  },
  /** Batch Chained: MiniMax H3 (裁定 119; the key keeps the former name, Batch
   * v2v-ref-long. MiniMax H3, Chain screen): one chain per row, each row taking
   * its start source — an opening video (v2v) or an opening image (i2v) — and
   * its reference files from folders. "Start source" copy fits both kinds;
   * "opening video" copy is about video rows only. Clip and row numbers passed
   * in here are the DISPLAY numbers (1-based). The field names are not copy —
   * they are `referenceTag(kind, slot)` (`<Picture 1>`). */
  batchV2vRefLong: {
    heading: "Batch Chained: MiniMax H3",
    videoDir: {
      label: "Start source folder",
      button: "Choose start source folder…",
      none: "No start source folder selected.",
    },
    joined: "Joined",
    refFolders: {
      heading: (filled: number): string => `Reference folders (${filled})`,
      frameTitle: (clipNo: number): string => `Clip ${clipNo}`,
      frameTotal: (filled: number, max: number): string => `(${filled}/${max})`,
      pictureCount: (filled: number, max: number): string => `Image folders (${filled}/${max})`,
      videoCount: (filled: number, max: number): string => `Video folders (${filled}/${max})`,
      audioCount: (filled: number, max: number): string => `Audio folders (${filled}/${max})`,
      fieldButton: "Choose folder…",
      addPicture: "Add image folder",
      addVideo: "Add video folder",
      addAudio: "Add audio folder",
      addFrame: "Add clip",
      removeFrame: "Remove this clip's folders",
      /** ❌ of a default field (`name` = its `clipFieldLabel`). */
      clearField: (name: string): string => `Clear the path of ${name}`,
      /** ❌ of an added field. */
      removeField: (name: string): string => `Remove the field ${name}`,
      fillFollowing: "Use the same reference files for the following clips",
      unusedFrames: (clipNo: number): string =>
        `The folders for clip ${clipNo} and later are not used (they still count toward the number of rows).`,
    },
    outDir: {
      label: "Output folder",
      button: "Choose output folder…",
      auto: (path: string): string => `Auto: ${path}`,
      none: "No output folder set yet. (Note: if you scan with this field left empty, it is filled in automatically.)",
    },
    scanButton: "Scan folders",
    scanningButton: (done: number, total: number): string => `Scanning… ${done}/${total}`,
    scanError: (message: string): string => `Scan failed: ${message}`,
    emptyField: (label: string): string => `${label}: no files of a supported format. This field is not used.`,
    allFieldsEmpty: "None of the folders has files of a supported format.",
    table: {
      clipCount: (clips: number): string => `Chained clips: ${clips}`,
      promptMode: {
        label: "How the main prompt is used:",
        add: "Add to the prompt",
        replace: "Replace the prompt",
      },
      queue: "#",
      baseFile: (label: string): string => `${label} file name`,
      sourceLabel: "Start source",
      clipFieldLabel: (clipNo: number, tag: string): string => `Clip ${clipNo} ${tag}`,
      v2v: "*2V",
      /** The *2V header's hover. */
      v2vTitle: `🎬 = v2v, continue the video / ${OPENING_IMAGE_ICON} = i2v, generate a video from the image`,
      mainPrompt: "Main prompt edit",
      stat: "Status",
      output: "Output",
      mainPromptInputLabel: "Main prompt edit",
      expandRow: "Show this row's clips",
      collapseRow: "Hide this row's clips",
      copyChainPromptButton: "Use the prompt",
      resetButton: "Reset to Waiting",
      empty: "No rows yet — choose the folders and scan them.",
    },
    summary: (done: number, total: number): string => `${done} / ${total} done`,
    currentRow: (name: string): string => `Processing: ${name}`,
    clipCard: {
      title: (clipNo: number): string => `Clip ${clipNo}`,
      promptMode: {
        label: "Clip prompt:",
        add: "Add",
        replace: "Replace",
      },
      promptInputLabel: "Clip prompt",
      referenceButton: (filled: number, max: number): string => `Reference ${filled}/${max}`,
    },
    stat: {
      waiting: "Waiting",
      generating: "Generating",
      done: "Done",
      failed: "Failed",
      skip: "Skip",
    },
    ignoredClips: (clipNos: readonly number[]): string =>
      clipNos.length > 1
        ? `Clips ${clipNos.join(", ")} have reference files that are not used.`
        : `Clip ${clipNos.join(", ")} has reference files that are not used.`,
    rowBlockReasons: {
      noSourceSingleClip: "2 or more clips are needed (except for v2v).",
      sourceTooShort: (frames: number): string => `The opening video is shorter than ${frames} frames.`,
      clip0TooShort: (minFrames: number): string =>
        `With an opening video, clip 1 needs at least ${minFrames} frames.`,
      fileTooLarge: (name: string, limitMb: number): string => `${name} is over the ${limitMb} MB limit.`,
      noMaterial: "This row has no material (neither a start source nor any reference is assigned).",
    },
    blockReasons: {
      notScanned: "Scan the folders first.",
      scanStale: "The folders changed after the scan. Scan them again.",
      outDirMissing: "Choose an output folder.",
      noRunnableRows:
        "There are no rows to run. 🚫 rows are skipped. Press 🔁 on a finished row to put it back to Waiting.",
      fl2vaLoaded: "Load a Ref2VA model or a Hybrid model. The FL2VA model loaded now cannot use Reference.",
      sourceAudioAttached: "An audio file is attached to the Chained form. This batch does not use it — remove it.",
      promptEmpty: "Fill the main prompt, or a row's Main prompt edit column.",
      unknownLoraTag: "The prompt has a LoRA name that does not exist. Fix or remove the tag.",
      jobActive: "The server is busy: another job is running, or a model is being loaded. Wait for it to finish.",
      lockedByOther: BATCH_LOCKED_BY_OTHER_EN,
    },
    promptRowIssues: {
      empty: (rowNos: readonly number[]): string =>
        `These rows would be sent with an empty prompt: ${rowNos.join(", ")}. Fill the main prompt, or each row's Main prompt edit column.`,
    },
    joinFailed: (message: string): string => `Join failed: ${message}`,
    startButton: "Start batch",
    runningButton: "Running…",
    stoppingButton: "Stopping…",
    stopButton: "Stop",
    notes: {
      seedFixed: "The seed is fixed, so every row is generated with the same seed. Set the seed to -1 on the Chained form to vary it per row.",
      concurrency: "Only one batch runs at a time, and Generate on the Chained form is unavailable while this batch is running.",
    },
  },
  inventory: {
    heading: "LoRA",
    reload: "🔁Reload",
    reloading: "Reloading…",
    reloadToast: (total: number, styles: number, controls: number): string =>
      `Reloaded LoRAs: ${total} total (${styles} style, ${controls} control).`,
    /** 台帳 §1-104: `dir` is the server's `lora_dir` (it follows the active
     * base model). */
    emptyLoras: (dir: string): string => `No LoRAs found. Drop files into ${dir} and Reload.`,
    /** 台帳 §1-104: the badge on a card the server marks `supported: false`. */
    unsupportedBadge: "Unsupported",
    loadError: "Could not load the LoRA list.",
    loadingLoras: "Loading LoRAs…",
    addedToast: (name: string): string => `Added <lora:${name}:1.0> to the prompt.`,
    historyHeading: "History",
    historyNote: "Job history is in-memory on the server — it's cleared on restart.",
    historyEmpty: "No completed jobs yet.",
    noPromptPlaceholder: "(no prompt)",
  },
  jobs: {
    heading: "Jobs",
    empty: "No jobs yet — generated clips will appear here.",
    status: {
      queued: "Queued",
      running: "Running",
      completed: "Completed",
      failed: "Failed",
      cancelled: "Cancelled",
    },
    preview: "Preview",
    closePreview: "Close preview",
    /** ⑤ seed shown in a job card header when the job's seed is unknown. */
    seedRandom: "random",
    insert: "Insert",
    downloading: "Downloading…",
    inserting: "Inserting…",
    inserted: "Inserted",
    cancel: "Cancel",
    cancelling: "Cancelling…",
    delete: "Delete",
    deleting: "Deleting…",
    toastCompleted: (jobId: string): string => `Job ${jobId.slice(0, 8)} completed.`,
    toastFailed: (jobId: string): string => `Job ${jobId.slice(0, 8)} failed.`,
    toastCancelled: (jobId: string): string => `Job ${jobId.slice(0, 8)} was cancelled.`,
    /** M6: chain progress badge, `clip`/`clip_count` from `JobResponse` (1-based). */
    clipBadge: (clip: number, count: number): string => `Clip ${clip}/${count}`,
    /** M6: V2V join flow (Docs/API_REFERENCE.md §3.17/§3.18). */
    join: "Join with source",
    /** N6/I5: crossfade-length dropdown shown next to the join button. Only
     * the *audio* is crossfaded (`JoinRequestBody.handle_crossfade_ms`,
     * Docs/API_REFERENCE.md §3.17) — the label says so honestly. */
    crossfadeLabel: "Audio crossfade",
    crossfadeOption: (ms: number): string => `${ms} ms`,
    /** I5: source tail-keep trim length, offered as a frame count (converted to
     * `source_tail_seconds` at the generated video's fps). */
    trimLengthLabel: "Source tail to keep",
    trimLengthOption: (frames: string, sec: string): string => `${frames} frames (≈${sec}s)`,
    joining: "Joining…",
    joinRetry: "Retry join",
    /** I5: revert the local joined view back to the pre-join buttons without
     * touching the server (the joined.mp4 is left in place). */
    unjoin: "Unjoin",
    /** V2V Join: the source's own fps (`sourceFps`) genuinely differed from the
     * generated video (`videoFps`) and was converted during the join. */
    joinSourceFpsNote: (sourceFps: string, videoFps: string): string =>
      `The source video's frame rate (${sourceFps}) did not match the generated video (${videoFps}), so it was converted during the join.`,
    /** V2V Join: the source was re-encoded to the generated video's format
     * (e.g. a resolution difference) even though the fps matched. */
    joinNormalizedNote:
      "The source video was re-encoded to match the generated video's format during the join.",
    /** V2V Join: advisory shown when the project fps (`projectFps`) differs from
     * the generated video (`videoFps`), recommending they be kept aligned. */
    joinProjectFpsAdvice: (projectFps: string, videoFps: string): string =>
      `Keeping the project and generated-video frame rates aligned is recommended (project ${projectFps} / video ${videoFps}).`,
    insertJoined: "Insert joined video",
    genericFailure: "Generation failed.",
    /** Alpha Gen 第 3 弾（出口）: the ✂🪣色💾🔁 row and the threshold slider on
     * an Alpha Gen job's card (`jobs/AlphaControls.tsx`,
     * Docs/ALPHAGEN_DESIGN.md §10.2 / §10.3). The color names are shown as
     * they are (white / red / …). */
    alpha: {
      cut: "Make the transparent video (ProRes 4444)",
      bucket: "Make a chroma-key video filled with the chosen color",
      colorLabel: "Color",
      download: "Download the transparent video (MOV)",
      reset: "Back to the matte",
      busy: "Making…",
      downloadHint: "The transparent video (MOV) can be downloaded with 💾.",
      thresholdsChanged: "The mask threshold settings were changed.",
      transparentThreshold: "Transparent threshold",
      transparentThresholdTitle: "At or below this value is fully transparent",
      opaqueThreshold: "Opaque threshold",
      opaqueThresholdTitle: "At or above this value is fully opaque",
    },
  },
  /** W2/W3 (⬇ right-click quick-insert): toasts for the two right-click
   * "insert a generated result" commands. W2 (`insertProvisionalResult`) inserts
   * a reservation object's OWN finished result via the same replace-insert the
   * 🎞 button uses; W3 (`insertLatestResultHere`) inserts the most recent
   * completed result at the right-click position as a plain insert (the
   * provisional stays). Kept beside the job toasts (`jobs.toast*`) since they are
   * likewise transient job-result feedback. */
  menuInsert: {
    /** W2 (a): the right-clicked object is not a Nz-Videomni reservation object. */
    notProvisional: "Right-click a Nz-Videomni reservation object.",
    /** W2 (b): no job in the ledger matches this reservation object (e.g. a
     * never-generated reservation, or a job cleared on the server). */
    jobNotFound: "No job matching this reservation object was found.",
    /** W2 (c) success: the completed result was inserted (replace-insert). */
    inserted: "Inserted the generated result.",
    /** W2 (c) failure: the download/insert threw. */
    insertFailed: "Could not insert the generated result.",
    /** W2 (d): the job is still queued/running. */
    notReady: "This job is still generating. Please try again after it completes.",
    /** W2 (e): the job failed or was cancelled, so there is no result. */
    jobFailed: "This job did not finish successfully, so there is no result to insert.",
    /** W3 (0 completed): there is no completed job to insert. */
    noCompleted: "There is no completed generation result to insert yet.",
    /** W3 success: the latest completed result was inserted at the cursor. */
    insertedLatest: "Inserted the latest generation result.",
    /** W3 failure: the download/insert threw. */
    insertLatestFailed: "Could not insert the latest generation result.",
    /** W3: the right-click position could not be resolved, so nothing was
     * inserted (avoids dropping the clip somewhere unexpected). */
    noCursor: "Could not determine the insert position.",
  },
  single: {
    heading: "Single",
    configFallbackWarning:
      "Could not reach the server to load presets/limits — using built-in defaults. Values may not match the running server.",
    loadingConfig: "Loading configuration…",
    /** 台帳 §1-104: under Generate when a LoRA in the prompt is marked
     * unsupported by the server's list. Informational — never blocks. */
    loraUnsupportedNotice: "This LoRA's format is not supported. It may have no effect.",
    spillWarning: "Generation slows down 2-4x beyond this point.",
    /** Smart comfort marker (2026-08-18): shown INSTEAD of `spillWarning`
     * above whenever the marker itself is the smart per-resolution ceiling
     * (`useGenerationForm`'s `isComfortMarkerSmart`) rather than the coarse
     * `spill_free_frames` fallback — the "2-4x" figure above was measured
     * against LTX 2.3's DEFAULT configuration, and does not hold in the
     * configurations where a smart line can be drawn at all (LTX 2.5 on any
     * acceleration settings; LTX 2.3 with every acceleration toggle on for
     * 4bit / Q6_K, on any settings for 8bit — see
     * `shell/comfortTable.ts`'s `resolveComfortRow`). Named with a `Smart`
     * suffix specifically to avoid two unrelated existing keys: `single.size.
     * comfortMarkerTitle` (the Chained screen's resolution-slider guide
     * tooltip — a different feature entirely) and `edit.comfortWarning`
     * (Outpainting's own token-budget warning, a different workload/budget —
     * see `shell/outpaintBudget.ts`'s `resolveOutpaintComfortBudget`).
     * The text is DELIBERATELY identical to Chained's `overBudgetWarning`
     * below (same wording for the same kind of warning) — a text-anchored
     * search for this string will hit both keys. */
    comfortWarningSmart: "Generation may slow down because of VRAM overflow.",
    /** Ledger §1-119: shown INSTEAD of the two above while the marker is
     * MiniMax H3's sequence-rows line (`useGenerationForm`'s
     * `isComfortMarkerRowsLine`, picked in `GenerationForm`). H3's comfort
     * boundary is a generation failure (out of VRAM), not a slowdown — the
     * backend's `Docs/COMFORT_LIMIT_TABLE.md` §17 / §18. */
    comfortWarningOutOfMemory: "Beyond this point generation is expected to fail (out of VRAM).",
    size: {
      label: "Size",
      width: "Width",
      height: "Height",
      getFromAviUtl2: "Get size from AviUtl2",
      gettingFromAviUtl2: "Fetching…",
      /** Tooltips for the two resolution guides the Chain screen draws on these
       * sliders (2026-08-12). They live here, next to `width`/`height`, because
       * `CommonGenerationFields.SizeFields` renders them — Create and Retake
       * pass no guides and never show either.
       *
       * The two must not be confused: the first is a RECOMMENDED POINT (the
       * balanced near-16:9 pair), so a dimension above it can still be
       * comfortable once the other one comes down; the second is the real
       * per-axis ceiling AT THE OTHER DIMENSION'S CURRENT VALUE and moves as
       * that value moves. The first also names the finishing pass explicitly,
       * because a reference video's own load falls on Stage-1 and has a
       * separate advisory of its own. */
      comfortMarkerTitle: (px: number): string =>
        `Recommended limit for the finishing pass (Stage-2): ${px}px — the balanced, near-16:9 point. Lowering the other dimension can keep you comfortable above this line. It does not cover the Stage-1 load of a reference video.`,
      limitMarkerTitle: (px: number): string =>
        `Comfortable maximum for this dimension at the other dimension's current value: ${px}px.`,
    },
    /** N1: opt-in output crop (`crop_output`). Shared verbatim by Create
     * (`GenerationForm.tsx`) and Chain (`ChainedScreen.tsx`) — both render
     * `CommonGenerationFields.CropOutputField`, which reads this namespace
     * directly rather than a separate `chain.crop`, mirroring how
     * `SizeFields`/`FrameRateSeedFields` already reuse `create.size`/
     * `create.duration`/`create.seed` across both screens. */
    crop: {
      label: "Crop output",
      hint: "Crops the final video to a smaller region after generation. Must be 32 or more, and no larger than the current width/height.",
      width: "Crop width",
      height: "Crop height",
    },
    duration: {
      label: "Duration",
      fps: "FPS",
      /** Tooltip on the disabled fps field while the loaded
       * base model runs at one fixed rate (`constraints.frame_rate`). */
      fpsFixedTooltip: (fps: number): string => `The selected base model always generates at ${fps} fps.`,
    },
    seed: {
      label: "Seed",
      hint: "-1 = random",
      randomTooltip: "Randomize seed",
      reuseTooltip: "Reuse last seed",
    },
    presets: {
      label: "Presets",
      placeholder: "Select a preset…",
      /** U-R2: `<optgroup>` headings shown when the preset list spans 2+
       * orientations (see `modes/single/PresetDropdown.tsx`'s `sortPresets`). */
      orientation: {
        landscape: "Landscape",
        square: "Square",
        portrait: "Portrait",
      },
    },
    /** M7b: permanently disabled CFG-scale placeholder
     * (Mock/AVIUTL2_DESIGN_BRIEF.md §5-2 / §11); Create shows `sampling` below
     * in its place while the loaded base model publishes
     * `constraints.sampling`. Never
     * enabled, never submitted — see `modes/single/CommonGenerationFields.tsx`'s
     * `ReservedFields`. (`negativePrompt` lived here too until NAG unlocked a
     * real, sent negative prompt, 2026-07-28 — see `nag.*` above instead.) */
    cfgScale: {
      label: "CFG scale",
    },
    reservedNote: "The selected base model does not use CFG (reserved for future use)",
    /** The three sampling sliders shown in place
     * of the CFG placeholder while the loaded base model publishes
     * `constraints.sampling` (`CommonGenerationFields.tsx`'s `SamplingFields`). */
    sampling: {
      steps: "Steps",
      shiftVideo: "Shift (video)",
      shiftAudio: "Shift (audio)",
      /** Ruling 107: the tooltip on the three rows while the Settings panel's
       * pi-H3 choice fixes them (the server fills these values). */
      fixedTooltip: "Fixed because pi-H3 is enabled in Settings",
    },
    /** Notes for the parts of Create the loaded base
     * model's engine cannot use (greyed, not hidden). Same shape as
     * `chained.unavailableOnBaseModel`. */
    unavailableOnBaseModel: {
      sourceAudio:
        "Generating from an audio track (A2V) is not available on the selected base model. Switch the base model in the header to attach audio.",
    },
    keyframes: {
      label: "Keyframes (I2V)",
      /** Live "N / max" counter shown next to the keyframes heading, e.g.
       * "2 / 5" — purely numeric, so the same format works for both
       * languages. */
      count: (count: number, max: number): string => `${count} / ${max}`,
      captureButton: "Capture current frame",
      chooseFileButton: "Choose image file…",
      maxReached: (max: number): string => `Maximum ${max} keyframes reached.`,
      frameIdxLabel: "Frame",
      strengthLabel: "Strength",
      removeButton: "Remove",
      uploading: "Uploading…",
      modeT2V: "T2V",
      modeI2V: (count: number): string => `I2V (${count} keyframe${count === 1 ? "" : "s"})`,
      modeA2V: "A2V",
      /** U2: shown on the mode badge while a reference video (IC-LoRA) is
       * active — explains the switch to the 128-multiple resolution grid. */
      modeICLora: "IC-LoRA",
      /** Keyframe timeline rework (2026-07-18): aria-label for the whole
       * timeline bar. */
      timelineLabel: "Keyframe timeline",
      /** Keyframe timeline rework (2026-07-18): aria-label for an individual
       * pin on the timeline (1-based index). */
      pinAriaLabel: (index: number): string => `Keyframe ${index}`,
      /** Keyframe timeline rework (2026-07-18): a pin's on-screen label and
       * `aria-valuetext` — `seconds` arrives pre-formatted (one decimal) from
       * the caller. */
      pinValueText: (frame: number, seconds: string): string => `${frame}f / ${seconds}s`,
      /** Keyframe timeline rework (2026-07-18): the gap label shown between
       * two adjacent pins on the timeline. */
      intervalLabel: (frames: number, seconds: string): string => `${frames}f / ${seconds}s`,
      /** Keyframe card polish (2026-07-18): badge shown on the keyframe card
       * at position 0. LTX 2.3's engine treats position 0 differently from
       * every later keyframe — position 0 replaces the initial latent, so the
       * start frame comes out pixel-exact, while position 1+ only guides the
       * generation (no exact-match guarantee). This badge communicates that
       * asymmetry to the user. */
      startFrameFixedBadge: "Start frame (fixed)",
      /** Keyframe timeline rework (2026-07-18): the "Add keyframe" button's
       * label, with a live count/max. */
      addKeyframeButton: (count: number, max: number): string => `Add keyframe ( ${count} / ${max} )`,
      /** Keyframe timeline rework (2026-07-18): shown when Add is disabled
       * because there's no free frame left after the last keyframe. */
      addNoRoomHint: "No room left after the last keyframe. Move or remove a keyframe to add another.",
      /** Keyframe timeline rework (2026-07-18): hint on a keyframe card that
       * has no image attached yet. */
      emptyCardHint:
        "No image yet — drop an image here or use the buttons in the top-right corner. This keyframe will be skipped when generating.",
      /** Keyframe timeline rework (2026-07-18): shown while dragging a pin
       * that will be snapped to a different frame once collisions with other
       * pins are resolved. */
      willLandAt: (frame: number): string => `will land at ${frame}`,
      /** Keyframe timeline rework (2026-07-18): reason text next to a
       * disabled Generate button when one or more keyframes sit past the
       * current duration. */
      outOfRangeGenerateHint:
        "Some keyframes are beyond the current duration. Shorten, move, or remove them to generate.",
      /** Keyframe timeline rework (2026-07-18): confirmation modal shown when
       * shortening the duration would delete out-of-range keyframes.
       * `prefillTitle`/`prefillBody` (2026-11-01): the same dialog when the
       * shrink comes from a right-click prefill seeding the frame count
       * (`PendingShrink.origin === "prefill"`) — the material is attached
       * either way; only the frame-count adjustment is asked. The body stays
       * neutral about WHY that count was chosen (it may come from the
       * material's length or from the comfort ceiling). */
      shrinkModal: {
        title: "Shorten duration?",
        body: (numFrames: number, count: number): string =>
          `Shortening the duration to ${numFrames} frames will delete ${count} keyframe(s) that fall outside the new range.`,
        prefillTitle: "Adjust the frame count automatically?",
        prefillBody: (numFrames: number, count: number): string =>
          `The right-click will set the frame count to ${numFrames} frames. ${count} keyframe(s) outside the new range will be deleted.`,
        applyButton: "Apply",
        cancelButton: "Cancel",
      },
    },
    /** IC-LoRA (`referenceVideo` right-click) reference-clip block. N3 adds
     * the loras-required warning + the two opt-in strength sliders; N2 adds
     * the control-LoRA dropdown + its "requires a reference video" warning —
     * both mirror Chain's `chain.referenceVideo` copy of the same shape. */
    referenceVideo: {
      heading: "Reference video (IC-LoRA)",
      icLoraNote: "IC-LoRA is /generate-only. Please choose a reference video.",
      /** depth-control/deblur adapters (§4-8): static hints — no adapter-
       * conditional show/hide mechanism exists here (only the enabled state
       * of the reference-video/control-LoRA fields tracks the selection), so
       * these stay always-visible notes next to `icLoraNote` above rather
       * than adding a new UI mechanism. */
      controlAdapterAspectHint:
        "The reference video is simply resized to the output resolution, so a mismatched aspect ratio will distort it (most noticeable with Depth control).",
      controlAdapterDepthHint:
        "Depth control: the official recommendation is Conditioning attention strength = 0.6. Keep Control LoRA strength at 1.0 — lowering it can make the reference bleed through (these are two different sliders).",
      controlAdapterDeblurHint:
        'Deblur: write the prompt in two parts, e.g. "Reference shows <scene>, heavily out of focus with soft defocused blur and no fine detail. Edited shows the same scene in sharp focus with crisp detail and clean edges. DEBLUR <scene>. Subject identity, framing, and background geometry are identical to the reference; only focus and sharpness differ between reference and edited." It removes defocus blur (out-of-focus shots), not motion blur. The reference video is used for conditioning without downscaling.',
      /** IC-LoRA/A2V card redesign: alt text for the attached reference
       * video's placeholder thumbnail. */
      videoPlaceholderAlt: "Reference video",
      chooseButton: "Choose reference video…",
      changeButton: "Change reference video…",
      uploadingButton: "Uploading…",
      clearButton: "Clear",
      /** W6: the ❌ button next to 🔁 — fully disables IC-LoRA in one click
       * (clears the reference video AND the control LoRA AND both opt-in
       * strengths), so no orphan strength/selection survives a bare 🔁 clear.
       * 🔁 only clears the reference video; this clears the whole IC-LoRA setup. */
      removeIcLoraButton: "Remove IC-LoRA (clear reference & control LoRA)",
      none: "No reference video selected.",
      lorasRequiredWarning: "Choose CONTROL LORA.",
      conditioningAttentionStrengthLabel: "Conditioning attention strength",
      referenceVideoStrengthLabel: "Reference video strength",
      controlLoraLabel: "Control LoRA",
      /** IC-LoRA UI redesign (第5波): first `<option>` of the selection-
       * preserving dropdown — replaces the old one-shot `controlLoraPlaceholder`
       * (a `value=""` placeholder the `<select>` snapped back to after every
       * pick, which is exactly what made the selection look like it hadn't
       * "stuck"). */
      controlLoraNoneOption: "None",
      /** IC-LoRA UI redesign (第5波): the panel's weight slider, shown once a
       * control LoRA is selected. */
      controlLoraStrengthLabel: "Control LoRA strength",
      referenceVideoRequiredWarning: "This control LoRA requires a reference video. Please choose one above.",
      /** IC-LoRA UI redesign (第5波): `AppShell`'s auto-migration toast — a
       * single hand-typed control-LoRA tag moved into the panel above. */
      controlLoraMigratedToast: (name: string): string =>
        `Moved the <lora:${name}:...> tag to the Control LoRA panel above.`,
      /** Same migration, but more than one control-LoRA tag was found in the
       * prompt at once — only the LAST one is kept (mirrors correcting a
       * choice by retyping it); the rest are discarded along with it. */
      controlLoraMigratedMultiple: (name: string): string =>
        `Found multiple control LoRA tags — kept ${name} in the panel above and removed the rest.`,
      /** A2V+IC-LoRA combined-mode note (kept as this key by
       * A2V_ICLORA_COMBO_WORKORDER §2-3 rather than deleted): shown in BOTH
       * cards when a reference video and an audio file are attached together —
       * they now combine instead of excluding each other. */
      blockedByAudioNote:
        "Both a reference video and an audio file are attached. The a2v generation will be guided by the IC-LoRA reference video.",
      /** A2V+IC-LoRA combined-mode soft warning (non-blocking): the generated
       * duration outruns the reference video, so the tail generates without
       * IC-LoRA guidance. Seconds arrive pre-formatted (one decimal). */
      icLoraSpillWarning: (genSec: string, refSec: string): string =>
        `The generated duration (${genSec}s) is longer than the reference video (${refSec}s), so the latter part of the video will be generated without IC-LoRA control.`,
    },
    /** A2V (audio-to-video), moved here from Chain — group 3 item 11. Attach an
     * audio file to drive a single distilled clip's generation; width/height
     * and keyframe images still apply. Mutually exclusive with `referenceVideo`. */
    sourceAudio: {
      heading: "Audio to video (A2V)",
      note: "Attach an audio file to generate a video timed to it. Uses a single distilled clip; width/height and keyframe images still apply.",
      /** IC-LoRA/A2V card redesign: alt text for the attached audio file's
       * ♫ placeholder thumbnail. */
      audioPlaceholderAlt: "Audio file",
      chooseButton: "Choose audio file…",
      uploadingButton: "Uploading…",
      changeButton: "Change audio file…",
      clearButton: "Remove audio",
      none: "No audio file attached.",
      /** 台帳§1-16 (長尺A2V) rewrite: Create's A2V still uses exactly one clip,
       * but that is no longer the whole story now that Chained accepts one track
       * across up to 24 clips — so this line points at the other screen instead
       * of restating a limit the user cannot do anything about. */
      singleClipNote: "Long audio can use Chained's long a2v.",
      strengthLabel: "Strength",
      strengthHint:
        "The default is 0.5. 1.0 fixes the audio exactly as-is. Lowering it reduces fidelity to the audio and lets the model interpret it. 0.0 is the same as not using the audio. Below 1.0, the output audio is also regenerated by the model.",
      framesAdjustedToast: (frames: number, durationSec: number): string =>
        `Adjusted Duration to ${frames} frames to match the ${durationSec.toFixed(2)}s audio file.`,
      tooShortWarning: (requiredSeconds: number): string =>
        `The audio file is too short for the current duration. At least ${requiredSeconds.toFixed(2)}s of audio is required.`,
      /** A2V+IC-LoRA combined-mode note (same copy as
       * `referenceVideo.blockedByAudioNote`; kept as this key by
       * A2V_ICLORA_COMBO_WORKORDER §2-3 rather than deleted). */
      exclusiveWithReferenceNote:
        "Both a reference video and an audio file are attached. The a2v generation will be guided by the IC-LoRA reference video.",
    },
    /** §1-107: MiniMax H3's Reference accordion
     * (`modes/single/ReferenceAccordion.tsx`). `onBadge` is identical in both
     * languages (like `nag.onBadge`). */
    reference: {
      heading: "Reference",
      onBadge: "【🔴ON】",
      enableLabel: "Enable",
      rowTitle: { picture: "Pictures", video: "Videos", audio: "Audios" },
      pictureAlt: "Reference picture",
      videoAlt: "Reference video",
      audioAlt: "Reference audio",
      uploading: "Uploading…",
      emptySlot: "—",
      clearButton: "Clear this card",
      chooseButton: "Choose file…",
      changeButton: "Change file…",
      tagButton: "Add this tag to the prompt",
      audioToVideoLabel: "Audio to video",
      truncatedWarning: (usedSeconds: number): string =>
        `Only the first ${usedSeconds.toFixed(1)}s will be referenced.`,
      tooShortWarning: (minSeconds: number): string =>
        `Shorter than ${minSeconds}s (${minSeconds}s or longer is recommended).`,
      durationUnknownWarning: "The length could not be measured.",
      trimFailedWarning: "The range could not be cut out. The whole video is attached.",
      /** §1-107: non-blocking notices under Generate, one paragraph each
       * (`referenceRules.ts`'s `referenceNotices` decides which show). */
      notices: {
        fl2vaLoaded:
          "An FL2VA model is loaded. The references will be ignored. Load a Ref2VA model or a Hybrid model.",
        ref2vaLoaded:
          "A Ref2VA model is loaded. When no references are used, an FL2VA model or a Hybrid model is more accurate.",
        noReferences: "There are no reference files.",
      },
    },
    /** W7: imperative one-line reasons the Generate button is disabled, shown
     * directly below it (`GenerateReasonsNote`). Each corresponds to a
     * `validityReasons` code from `useGenerationForm` (or a Create-screen-level
     * code composed in `SingleScreen`). `overflowKeyframes` reuses
     * `keyframes.outOfRangeGenerateHint` (not duplicated here); `referenceNotReady`
     * shares `attachReferenceVideo` with `controlNeedsReference` (they can both
     * hold at once, and the note de-dups identical lines). */
    generateReasons: {
      promptEmpty: "Fill the main prompt.",
      dimensionsOffGrid: "Set the width and height to valid values.",
      numFramesOffGrid: "Set the frame count to a valid value.",
      audioTooShort: "Use a longer audio clip, or lower the frame count.",
      referenceNeedsLoras: "Choose CONTROL LORA.",
      attachReferenceVideo: "Attach a reference video.",
      cropInvalid: "The crop size is larger than the generation size, or it is blank.",
      keyframeUploading: "Wait for the keyframe upload to finish.",
      audioUploading: "Wait for the audio upload to finish.",
      referenceUploading: "Wait for the reference video upload to finish.",
      /** §1-107: a Reference card that will be sent is still uploading. */
      referenceCardUploading: "Wait for the reference file upload to finish.",
      /** §1-117: "Audio to video" is checked (Enable on) but its card holds no
       * ready audio (empty or failed; an upload in flight is
       * `referenceCardUploading`). */
      referenceA2vAudioMissing: "Add the audio to use for Audio to video.",
      /** NAG (2026-07-28): shown when "non-CFG Negative" is enabled but the
       * shared negative-prompt text is empty/whitespace-only — mirrors the
       * backend's own 422 for the same combination. */
      nagNegativeEmpty: "Fill the negative prompt, or turn off \"non-CFG Negative\".",
      /** §1-6 拡張 (2026-08-01): the reference video's ribbon range was requested
       * but not applied — the stored upload is the whole file, so generating
       * would condition on the wrong footage. Same remedy as Chain's
       * `chain.generateReasons.sourceTrimFailed`. */
      referenceTrimFailed:
        "The reference video's range could not be cut out. The plugin may be out of date — update it, or pick the file again to run with the whole video.",
    },
    generateButton: "Generate",
    generatingButton: "Generating…",
    /** U-R1: Generate button label while the server is occupied — another job
     * is running, or a model is being loaded (`JobsContext.serverBusy`). The
     * button is disabled, not queued (reservation removed 2026-07-17). */
    busyButton: "Busy…",
  },
  /** §3-54 物体追尾 (2026-09-11): the Toolbox tab — a disabled mock until this
   * day, promoted to a real mode exactly the way Edit was on 2026-08-09 — and
   * the object-tracking section that is its first occupant.
   *
   * The tab's own LABEL is not here: it is `modes.toolbox`, alongside the other
   * four main-tab labels (and, like them, identical in en/ja). What this
   * namespace holds is the panel's own copy. */
  toolbox: {
    tracking: {
      heading: "Object tracking",
      /** Where to start: right-click a partial filter already placed on the
       * timeline, or press this panel's own button (the second entrance, added
       * 2026-09-16 — both go down the same road). Fitting the box still happens
       * in AviUtl2's preview, not here (§1 / §11 of the design doc); the
       * parenthetical gives the menu path for placing one (owner wording,
       * 2026-09-13). */
      intro:
        'Right-click a partial filter placed on the timeline and choose "🎯 Partial filter → 🎯 Object tracking". You can also start from "🎯 Start tracking" on the Toolbox tab. (To place one: right-click the timeline → Add media object → Screen effects → Partial filter.)',
      model: {
        label: "Model",
        uetrack: "UETrack",
        other: "Other",
      },
      searchFactor: {
        label: "Search area",
        hint: "Wider keeps up better with fast movement, but takes more time to process.",
      },
      lostThreshold: {
        label: "Lost threshold",
        hint: 'When what is drawn inside the filter’s box changes too much from how it looked when tracking started, it is treated as "lost". This is that threshold.',
      },
      lostBehavior: {
        label: "When lost",
        hold: "Stay at the last position",
        continueOn: "Keep following anyway",
      },
      smoothing: {
        label: "Smoothness",
        hint: "0 uses the tracker's boxes as they come. Higher values pull each box toward the previous frame's.",
      },
      followSize: {
        label: "Follow the box size too",
      },
      keyframeStride: {
        label: "Keyframe interval",
        hint: "The first and last are always written whatever this says.",
      },
      progressHeading: "Progress",
      /** Shown before anything has been tracked in this session. */
      progressIdle: "Nothing is being tracked.",
      /** "123 / 240 frames". */
      progressFrames: (index: number, total: number): string => `${index} / ${total} frames`,
      /** "18.4 fps", computed by the panel from the progress events' arrival
       * times — the plugin does not send a rate. */
      progressFps: (fps: number): string => `${fps.toFixed(1)} fps`,
      /** Stand-in until a second progress event gives something to measure. */
      progressFpsUnknown: "—",
      /** §3-54 (2026-09-16): the Toolbox tab's own entrance to a run. The
       * SECOND door to the one road — the right-click is the first — so the
       * wording says "start", not "track": the box is still fitted in
       * AviUtl2's preview, and this button only stands in for the right
       * click. */
      start: "🎯 Start tracking",
      /** Nothing is selected. Deliberately does NOT distinguish "you have no
       * partial filter at all" from "you have one but did not select it":
       * the SDK offers no way to enumerate the objects on the timeline, so
       * the sentence covers both and the parenthetical gives the menu path
       * for placing one (owner wording, 2026-09-16). */
      startNoSelection:
        "Select a partial filter. (If you do not have one yet: right-click → Add media object → Screen effects → Partial filter.)",
      /** Something is selected, but it is not a single partial filter — a
       * video, a text object, two objects at once, or a kind this app cannot
       * name. One sentence for all of them (owner wording, 2026-09-16): what
       * the user has to DO is the same in every case. */
      startWrongKind:
        "An object of the wrong kind is selected. Select a partial filter. (If you do not have one yet: right-click → Add media object → Screen effects → Partial filter.)",
      stop: "🚫 Stop",
      lostHeading: "Lost ranges",
      lostNone: "No lost frames.",
      /** One row per span, in AviUtl2 frame numbers (native adds the object's
       * head frame; the panel shows the value verbatim). */
      lostRange: (start: number, end: number): string => `${start}–${end}`,
      resultDone: (frames: number, keyframes: number, seconds: number): string =>
        `Tracked ${frames} frames and wrote ${keyframes} keyframes in ${seconds.toFixed(1)}s.`,
      /** A stopped run still writes back what it tracked, so it reports the
       * same three numbers — the wording only says where it ended. */
      resultCancelled: (frames: number, keyframes: number, seconds: number): string =>
        `Stopped. ${frames} frames were tracked and ${keyframes} keyframes were written in ${seconds.toFixed(1)}s.`,
      /** Shown above the sentence below for every code EXCEPT `TRACK_BUSY`
       * (2026-09-11 owner gate): a run that is merely refused because another
       * one is going has not failed, and heading it "Tracking failed" beside a
       * progress readout that is still moving reads as a contradiction. */
      errorHeading: "Tracking failed",
      /** Error code -> sentence. Shown INSIDE this section rather than in the
       * shared note area: the note area is the right-click flow's channel, and
       * a failure that happens minutes into a run belongs next to the run.
       *
       * A code with no row here is shown verbatim — the backend's own codes can
       * reach this method too, and a bare code the user can search for beats a
       * wrong guess at what it meant. */
      errors: {
        TRACK_BUSY: "Another tracking run is already going. Wait for it to finish, or stop it first.",
        TRACK_SEED_INVALID: "The selected object is not a usable partial filter, so its box could not be read.",
        TRACK_WRITEBACK_FAILED: "Tracking finished, but the keyframes could not be written to the object.",
        TRACK_FAILED: "Tracking stopped partway.",
        TRACK_UNAVAILABLE: "Object tracking is not usable on this server (not installed, or its worker failed to start). Run install-UETrack.bat in the backend folder and restart the server.",
        TRACK_SESSION_NOT_FOUND: "The tracking session was not found.",
        TRACK_FRAME_INVALID: "A frame sent to the server had an invalid format.",
        BAD_REQUEST: "The tracking settings were rejected.",
        NO_EDIT_HANDLE: "No AviUtl2 project is open.",
        BACKEND_UNREACHABLE: "The server could not be reached.",
      },
      unavailableHeading: "Object tracking is not available",
      /** `/status.tracking.reason === "not installed"`. */
      unavailableNotInstalled: "Run install-UETrack.bat in the backend folder, then restart the server.",
      /** `/status.tracking.reason === "worker failed"`. */
      unavailableWorkerFailed: "The tracking worker could not start. Check logs/utils_worker_<date-time>.log, named for when the server was started.",
    },
    /** §3-164 (2026-09-24): the Toolbox tab's sub-tabs. */
    subTabs: {
      ariaLabel: "Toolbox tools",
      tracking: "Tracking",
      mp4info: "mp4 info",
      prompts: "Prompts",
    },
    prompts: {
      heading: "Dynamic prompts",
      toggleAriaLabel: "Dynamic prompts",
      off: "Off",
      on: "On",
      linkSeedLabel: "Link to generation seed",
      linkSeedHint:
        "When on, the same generation seed reproduces the same prompt expansion. When off, each run expands independently even with a fixed seed.",
      writeTemplateLabel: "Also record the original prompt in metadata",
      writeTemplateHint:
        "Records the pre-expansion template alongside the expanded prompt in metadata.json and mp4 metadata.",
      guideHeading: "Wildcards & basic syntax",
      wildcardsNote:
        "Place .txt or .yaml files under the wildcards/ folder in the backend repository root (subfolders supported; saved edits apply immediately without reloading).",
      syntaxNote:
        "Syntax: {a|b|c} inline choice, {2::red|0.5::blue} weights, {2$$ and $$a|b|c} multi-pick, __name__ or __folder/name__ wildcards, # comments, \\{ \\} \\| \\\\ \\# \\_ escapes.",
      tokenCounterNote:
        "Note: the prompt token counter counts the pre-expansion text before wildcards and choices are resolved.",
    },
    /** §3-164 (2026-09-24): the "mp4 info" sub-tab — reads the generation
     * conditions a generated mp4 carries in its `comment` tag (the same JSON
     * as metadata.json) through `POST /utils/mp4-info`. */
    mp4info: {
      heading: "mp4 info",
      dropHint: "Drag and drop an mp4 here. Shows the generation conditions written into its metadata.",
      pickButton: "📂Choose a video…",
      fileLabel: "File",
      resultLabel: "Metadata (Generation conditions)",
      idle: "No file selected.",
      loading: "Reading…",
      notFound: "No generation conditions were found in this file.",
      /** The server's own message follows verbatim. */
      error: (message: string): string => `Could not read this file: ${message}`,
      /** `MEDIA_NOT_FOUND` (404): shown instead of the server's English message. */
      errorNotFound: "The file was not found on the server.",
      /** `MEDIA_UNREADABLE` (422). */
      errorUnreadable: "This video file could not be read.",
      loadInto: { single: "Load into Single", chained: "Load into Chained" },
      /** Why the load button is off. */
      loadProblem: {
        unreadable: "This record is not in a form that can be loaded.",
        edit: "The conditions of a video made on the Edit tab cannot be loaded.",
        checking: "Checking the base model.",
        baseModelNotRecorded: "This video does not record its base model, so it cannot be loaded.",
        differentBaseModel: (name: string): string =>
          `This video was made with the base model ${name}. To load it, switch the base model in the header.`,
      },
    },
  },
  /** Shared note area (RIGHTCLICK_REDESIGN_SPEC.md §6): persistent, single-seat
   * right-click and job-card insert feedback shown above the operation panel:
   * the fallback-insert note, the mismatch guidance (I6) and the receipt notes
   * (I7), among others, live under this namespace. Layer/frame numbers in note copy
   * are always shown +1 (1-based) to match AviUtl2's UI (§6-3). */
  notes: {
    /** §5-4 fallback notice: the target slot was occupied, so the provisional
     * — or a newly inserted finished clip (🎞 / joined / W3) — was placed on the
     * frontmost layer instead. `layerNumber`
     * arrives already +1'd (1-based) by the caller. */
    insertedOnFrontmostLayer: (layerNumber: number): string =>
      `There was an object at the cursor, so it was inserted on the frontmost layer ${layerNumber}.`,
    /** I6 §4-3: the localized display name for an object kind, used inside the
     * mismatch template's 〔種別〕 / 〔required type〕 slots. */
    kindName: (kind: MaterialKind): string => {
      switch (kind) {
        case "video":
          return "video";
        case "image":
          return "image";
        case "audio":
          return "audio";
        case "text":
          return "text";
        // §3-54: not a 素材 kind at all — the AviUtl2 object 追尾 follows.
        case "partialFilter":
          return "partial filter";
      }
    },
    /** I6 §4-2: more than one object is selected (single-selection only in α). */
    multipleSelection: "Please select just one object.",
    /** I6 §4-3: the object's kind could not be determined (unsupported type). */
    unsupportedType: "This object type is not supported.",
    /** I6 §4-3 mismatch template. `selected`/`required` are already-localized
     * kind display names (via `kindName`). Verbatim per spec ("a audio"). */
    typeMismatch: (selected: string, required: string): string =>
      `The selected object is a ${selected}. This action requires a ${required}.`,
    /** §4-3 mismatch template for actions that accept SEVERAL kinds (素材（末尾）
     * 2026-08-15). `required` is the already-localized list of accepted kind
     * names, joined with " or " — "a video or image". Same sentence shape as
     * `typeMismatch` above so the two read alike. */
    typeMismatchAny: (selected: string, required: readonly string[]): string =>
      `The selected object is a ${selected}. This action requires a ${required.join(" or ")}.`,
    /** I6 §4-5: the #1/#2 source/reference video is shorter than the length
     * floor. `requiredSeconds` is the exact threshold; shown rounded up. */
    videoTooShort: (requiredSeconds: number): string =>
      `This video is too short. A video of about ${Math.ceil(requiredSeconds)} seconds or longer is required.`,
    /** W0 §4 範囲系: Retake regenerates the SELECTED frame range, so with no
     * range selected there is nothing to retake. */
    rangeNotSelected:
      "Please select the range you want to redo on the timeline first, then run this command again.",
    /** W0 §4 範囲系: the selected range is shorter than the shortest window the
     * retake can regenerate. Reserved by W0; W3 owns the fps-dependent
     * judgement that actually raises it. */
    rangeTooShort: (requiredFrames: number): string =>
      `The selected range is too short. Please select at least ${requiredFrames} frames.`,
    /** Alpha Gen 第 2 弾: the right-clicked video does not play its source 1:1
     * (`timeline/sourceTrim.ts`'s `oneToOneSkipReason`). */
    alphaGenNotOneToOne:
      "Only videos at 100% playback speed, with no midpoints and no looping, are supported.",
    /** I7 §5-6: a ⏳生成中 provisional already holds the single reservation seat,
     * so a new generation reservation is refused (busy-guard). */
    reservationBusy:
      "A new reservation cannot be made until the current generation finishes. Please try again after it completes.",
    /** §3-98 P5 / §3-102: the right-click command routes to a mode the LOADED
     * base model's engine cannot run (`shell/useBaseModels.ts`'s
     * `disabledModes`). Its tab is already greyed, so this note is what covers
     * the OTHER way into that mode — the timeline's context menu, which the
     * greying cannot reach.
     *
     * Worded as "this command", not "this tab": the user right-clicked an
     * object on the timeline and never saw a tab. Deliberately distinct from
     * `modes.unsupportedByBaseModel` (the tab tooltip) and from
     * `chained.unavailableOnBaseModel.*` (the material-panel lines) for the
     * same reason. */
    modeUnsupportedByBaseModel:
      "This command cannot be run on the selected base model. Switch the base model in the header and try again.",
    /** I8 §6: receipt note shown at the START of an auto-load — the
     * routed material's file name is now being loaded into the source slot. */
    loadedFromRightClick: (fileName: string): string => `Loaded from a right-click: ${fileName}`,
    /** After a recorded video's conditions are loaded: what is left to the user. */
    recipeLoaded: (rest: readonly string[]): string => ["Loaded the generation conditions.", ...rest].join(" "),
    recipeMaterials: ({ images, videos, audios }: { images: number; videos: number; audios: number }): string => {
      const counts = [
        ...(images > 0 ? [`images: ${images}`] : []),
        ...(videos > 0 ? [`videos: ${videos}`] : []),
        ...(audios > 0 ? [`audio: ${audios}`] : []),
      ];
      return `This video uses materials (${counts.join(", ")}). Attach them again.`;
    },
    recipeLorasMissing: (names: readonly string[]): string => `LoRAs you do not have: ${names.join(", ")}.`,
    recipeControlLorasLeftOut: (names: readonly string[]): string =>
      `Only one control LoRA fits; left out: ${names.join(", ")}.`,
    recipeSettingsUnavailable: (settings: readonly string[]): string =>
      `Settings this environment cannot use: ${settings.join(", ")}.`,
    /** I8 §6-2: the routed material's file couldn't be resolved or uploaded
     * (moved/deleted/unreadable). Shared by every material item (#1–#7). */
    sourceFileMissing: "The source file was not found. It may have been moved or deleted.",
    /** I9 §3-6 #10: 📷 imageFromCurrentFrame captured the current timeline
     * frame into a keyframe (the visible change is subtle, so a receipt note
     * confirms it). */
    capturedFrameToKeyframe: "Captured the current frame into a keyframe.",
    /** I9 §3-6 #10: the `timeline.captureFrame` round trip failed (or KEYFRAMES
     * was already full), so no frame could be captured. */
    captureFrameFailed: "Could not capture the current frame.",
    /** §3-4 #7/#18 (§1-113, 2026-10-31): shown while the selected audio OR video
     * object's own ribbon range is being rendered to a wav in SOLO mode (only
     * the object's layer audible; `timeline/extractObjectAudio.ts`). Worded
     * neutrally because both object kinds reach it. */
    extractingObjectAudio: "Extracting the selected object's sound… (its ribbon range only)",
    /** §3-4 #7/#18 receipt: the solo-extracted wav is now in the audio slot (the
     * temp wav's own name is opaque, hence not `loadedFromRightClick`). */
    loadedObjectAudio: "Loaded the object's sound.",
    /** §3-4 #7/#18 failure — the range was silent (EXTRACT_FAILED, "…silent
     * range"): a muted/disabled layer, or a video object whose sound is off or
     * split to another layer, usually explains it. */
    audioExtractSilent:
      "The selected range has no audible sound, so nothing could be extracted. Check for muted or disabled layers.",
    /** §3-4 #7/#18 failure — extraction ran too long (EXTRACT_FAILED, per-frame
     * "audio render failed…", whose dominant cause is the worker's render
     * timeout). */
    audioExtractTimeout: "Audio extraction took too long and was aborted.",
    /** §3-4 #7/#18 failure — any other EXTRACT_FAILED (setup failure, wav write
     * failure, or an unclassifiable message). */
    audioExtractFailed: "Audio extraction failed.",
    /** I11 §3-4 #8: the right-clicked text object's body is empty, so nothing is
     * appended to the prompt (and no provisional is reserved). */
    promptTextEmpty: "The text is empty.",
    /** I11 §3-4 #8 receipt: the text was appended to the shared prompt. `head`
     * is the first ≤20 chars of the appended body; `truncated` adds the ellipsis
     * only when the body ran past 20 chars (§3-4 #8 追記細目). */
    appendedToPrompt: (head: string, truncated: boolean): string =>
      `Appended to the prompt: ${head}${truncated ? "…" : ""}`,
    /** I11 §3-4 #5: the keyframe panel is full (item cap reached or no free grid
     * slot), so the right-clicked image could not be appended. Mirrors the "Add
     * keyframe" button's disabled condition (atCapacity || noRoom). */
    keyframeLimitReached: "The keyframe limit has been reached.",
    /** MiniMax H3 Reference: a right-clicked file found no free card in its
     * Reference row (Create's, or one Chained clip's), so it was not accepted
     * (the `keyframeLimitReached` twin). `kindLabel` is the row's title. */
    referenceSlotsFull: (kindLabel: string): string =>
      `The Reference ${kindLabel} cards are full. Clear a card with 🔁 and try again.`,
    /** I11 §3-4 #5 receipt: the right-clicked image was appended to a keyframe.
     * `fileName` names the loaded file (the visible new card is the primary
     * feedback; this reinforces it). */
    appendedImageToKeyframe: (fileName: string): string =>
      `Appended the image to a keyframe: ${fileName}`,
    /** A right-click reached one Chained clip. `detail` is the file name, or the
     * head of the text; `grownTo` is the clip count when clips had to be added for
     * it. The numbers are 1-based. */
    addedToClip: (
      what: "image" | "reference" | "text",
      clipNumber: number,
      detail: string,
      grownTo: number | null,
    ): string => {
      const done = {
        image: `added the image to Clip ${clipNumber}`,
        reference: `added to Clip ${clipNumber}'s references`,
        text: `appended to Clip ${clipNumber}'s unique prompt`,
      }[what];
      const sentence = grownTo === null ? done : `extended to ${grownTo} clips and ${done}`;
      return `${sentence.charAt(0).toUpperCase()}${sentence.slice(1)}: ${detail}`;
    },
    /** §3-54 物体追尾: the 追尾 right-click arrived on a server that cannot run
     * tracking (`/status.tracking.available !== true`). Refused in the §4 guard
     * shape — guidance only, no tab switch — because opening a panel whose
     * every control is greyed would answer nothing this note does not. */
    trackingUnavailable:
      "Object tracking is not available on this server. Run install-UETrack.bat in the backend folder, restart the server, and try again.",
    /** §3-54 物体追尾 (owner gate 2026-09-11): the 追尾 right-click arrived while
     * a run is still going. Refused HERE, in the shell, rather than by letting
     * native answer `TRACK_BUSY` — the second right-click used to remount the
     * Toolbox screen, which threw away the running run's subscription and its
     * promise, so the live progress froze and the fresh panel reported the
     * refusal as a failure. The run itself was never affected; only the panel
     * watching it was. Native's `TRACK_BUSY` stays as the safety net. */
    trackingBusy: "Object tracking is already running. Stop it with 🚫 Stop, then try again.",
  },
  /** I12 §5-5 (revised I13, owner decision 2026-07-19): the 4-stage provisional
   * placeholder labels burned onto the timeline text object. Stages 1/2 are built
   * natively (`BuildProvisionalTextAlias` = prefix + display-head + "…"); the WebUI
   * supplies stage 1's fixed prefix/body (the reservation insert), stage 2's
   * "Generating: " prefix (`bindToJob`, no longer relying on native's default),
   * and the stage 3/4 TERMINAL text (overwritten whole on settle via
   * `timeline.updateProvisionalText`).
   *
   * These strings are DELIBERATELY emoji-free, plain ASCII English — and are the
   * SAME in `en` and `ja` (see `ja.provisional`). The AviUtl2 default font has no
   * emoji glyphs, so ⏳✅❌ rendered as tofu on the real timeline; the burned text
   * must therefore be font/locale-independent regardless of the UI language. The
   * PANEL note copy (`notes.*`) stays per-language — only what lands on the
   * timeline object is pinned to this English. */
  provisional: {
    /** Stage 1 prefix (段階1), passed as `insertProvisional.textPrefix`. Native
     * renders prefix + display-head + "…", where ONLY the display-head (the body
     * below) is truncated to 16 codepoints — the prefix is verbatim. The phrase
     * is split "AI video will be " (prefix, trailing space) + "placed here" (body,
     * 11 codepoints ≤ 16 so it is never clipped), giving the burned text
     * "AI video will be placed here…". Keep the body ≤16 codepoints if you reword
     * it, or move more of the phrase into the prefix. */
    reservedPrefix: "AI video will be ",
    /** Stage 1 body (段階1) — the tail of the stage-1 phrase; see `reservedPrefix`.
     * Must stay ≤16 codepoints so native's display-head truncation never clips it. */
    reservedBody: "placed here",
    /** Stage 2 prefix (段階2), passed as `updateProvisionalReservation.textPrefix`
     * by `bindToJob`. Burned text reads "Generating: 〔prompt head〕…". */
    generatingPrefix: "Generating: ",
    /** Stage 4 (段階4): the finished result is ready to insert by hand. Kept short
     * (owner decision): the 🎞-insert explanation was over-verbose. */
    done: "Done",
    /** Stage 3 (段階3): failure, with a human-readable `reason`. */
    failed: (reason: string): string => `Failed: ${reason}`,
    /** Stage 3 fallback reason when the job carries no error message. */
    failedGeneric: "unknown error",
    /** Stage 3 reason for a cancelled job — reads "Failed: canceled". */
    cancelled: "canceled",
  },
  /** 台帳§3-71/§3-72 (2026-09-02): copy for the right-click PREFILL itself —
   * messages about how a seeded value was adjusted on the way into the form,
   * as opposed to `settings`' copy about which policy decides the seed. */
  prefill: {
    /** Shown once, as a warning toast, when a right-click prefill had to round
     * a non-integer frame rate (an NTSC project's 29.97, or a 23.976 material)
     * to the whole frame rate the generation actually runs at. `from` arrives
     * pre-formatted by `jobs/fpsConvert.ts`'s `formatFps` (29.97 -> "29.97",
     * 23.976 -> "23.98"); `to` is the integer now in the field.
     *
     * Only the PREFILL route says anything — typing a rate by hand rounds
     * silently, because the field visibly shows the rounded value the same
     * instant (owner ruling 2026-09-02 ②). */
    fpsSnappedToast: (from: string, to: number): string =>
      `Frame rate ${from} was rounded to ${to} fps. Generation only runs at whole frame rates.`,
  },
  /** I8 §3-4 (※): confirmation dialogs. `chainDiscard` guards a Chained
   * remount that would throw away in-progress chain editing (only shown when
   * the Chained form is actually dirty). */
  dialogs: {
    chainDiscard: {
      title: "Discard Chained edits?",
      body: "Discard the current edits on the Chained screen and load this?",
      confirmButton: "OK",
      cancelButton: "Cancel",
    },
    /** Before a recorded video's conditions replace the current input. */
    recipeOverwrite: {
      title: "Overwrite the current input?",
      body: "This discards the current input and materials, and loads this video's generation conditions.",
      confirmButton: "OK",
      cancelButton: "Cancel",
    },
    /** `intro`, one `change` line per setting, then `outro`. */
    recipeSettings: {
      title: "Change Settings?",
      intro: "This video was made with settings that differ from the current ones.",
      change: (label: string, from: string, to: string): string => `${label}: ${from} → ${to}`,
      outro: "“No” still loads everything except Settings.",
      confirmButton: "Yes",
      cancelButton: "No",
    },
  },
  /** Copy shared across more than one mode/component, plus accessibility-only
   * text (aria-label/title) that never appeared in `strings.ts` before M7b
   * (task brief: "aria-labelやtitle属性も" must be covered). */
  common: {
    loadingPreview: "Loading preview…",
    dismissNotification: "Dismiss notification",
    modeAriaLabel: "Mode",
    loraTagsAriaLabel: "LoRA tags",
    decreaseStrength: (name: string): string => `Decrease ${name} strength`,
    increaseStrength: (name: string): string => `Increase ${name} strength`,
    removeLora: (name: string): string => `Remove ${name}`,
    /** Style LoRA audio strength control (2026-08-02): the chip's mute
     * toggle button, shown while the LoRA is currently audible (undefined or
     * >0 `audio_strength`) — clicking it mutes (sets audio strength to 0). */
    muteLoraAudio: (name: string): string => `Mute ${name} audio`,
    /** The same toggle button's label while the LoRA is currently muted
     * (`audio_strength === 0`) — clicking it removes the audio strength, so
     * the audio follows the video strength again. */
    unmuteLoraAudio: (name: string): string => `Unmute ${name} audio`,
  },
  /** Contract v7: drag-and-drop file acceptance (`shell/useFileDrop.ts`),
   * shared by Create's reference-video/source-audio cards and Chain's
   * source inputs — each card is its own whole-card drop target now
   * (the old `DropZone` wrapper was retired in the IC-LoRA/A2V redesign).
   * `unsupportedVideo`/`unsupportedAudio`/
   * `unsupportedSource` each enumerate the extensions THAT slot accepts, so
   * they stay separate copy rather than one generic message. */
  dnd: {
    unsupportedVideo: "Unsupported file type. Choose a video (.mp4, .mov, .webm, .mkv).",
    unsupportedAudio:
      "Unsupported file type. Choose an audio file (.wav, .mp3, .m4a, .aac, .flac, .ogg) or a video file (.mp4, .mov, .webm, .mkv); only its sound is used.",
    unsupportedSource:
      "Unsupported file type. Choose an image (.png, .jpg, .jpeg, .webp) or a video (.mp4, .mov, .webm, .mkv).",
    /** Keyframe timeline rework (2026-07-18): image-only drop target's
     * unsupported-file message (each keyframe pin accepts a single image). */
    unsupportedImage: "Unsupported file type. Please drop an image file (.png, .jpg, .jpeg, .webp).",
    resolveFailed: "Could not resolve the dropped file. Please use the button above instead.",
  },
  /** 裁定 113: Spark-H3's two notes under the Generate button (Single, Chained,
   * Edit's Retake / Inpainting / Outpainting) — informational only, Generate
   * stays enabled. Their rules are `shell/accelerationSettings.ts`'s
   * `sparkH3StepsTooFew` / `sparkH3VideoTooShort`. */
  sparkH3Notes: {
    stepsTooFew: 'Too few steps for Spark-H3 to take effect. Lower "Full-attention steps" in Settings.',
    videoTooShort: "Spark-H3 has no effect on short videos.",
  },
  /** M7b: connection settings panel (gear icon in the header). Bridge
   * contract v4's `settings.get`/`settings.set` (see `bridge/types.ts`). */
  settings: {
    title: "Settings",
    /** Accessible name for the header "×" dismiss button — distinct from
     * `close` (the footer button's own visible text) so the two buttons
     * don't share one accessible name (task brief: covers aria-labels too). */
    closeDialogAriaLabel: "Close settings",
    languageLabel: "Language",
    /** N8: theme toggle (dark/light), next to the language toggle. Persisted
     * client-side only (`shell/ThemeContext.tsx`'s `localStorage`), no
     * native/settings.json involvement. */
    themeLabel: "Theme",
    themeDark: "Dark",
    themeLight: "Light",
    /** W1/X6/§3-13: how a right-click prefill decides the generation size
     * (width/height) and, independently, the fps (`shell/PrefillPolicyContext.tsx`).
     * Persisted client-side only (`localStorage`), like the theme toggle above.
     * Affects only the right-click prefill's initial values — ordinary panel
     * edits, presets and "Get size from AviUtl2" are unchanged. X6: a shared
     * heading sits above both axes. §3-13: all three choices are live on BOTH
     * axes — the fps axis's "materials" reads the material's own framerate and
     * falls back to the project's fps when it can't be read. §3-71/§3-72
     * (2026-09-02): every fps stage this prefill can land on — material,
     * project, and the generation defaults fallback — is rounded to a whole
     * number by `modes/single/paramUtils.ts`'s `snapFrameRate` (the one source
     * of truth), not just the material tier. */
    rightClickMenuHeading: "Right-click menu:",
    prefillSizePolicyLabel: "Match Gen video size to the...",
    prefillFpsPolicyLabel: "Match Gen video FPS to the...",
    prefillPolicyPanel: "panel",
    prefillPolicyProject: "project",
    prefillPolicyMaterial: "materials",
    /** 台帳 §1-114: tooltip on both axes' "panel" button (it replaced "Dev"). */
    prefillPolicyPanelTooltip: "Keep the values currently set in the panel",
    /** Acceleration (2026-07-31, backend §43; see
     * `shell/accelerationSettings.ts`). The attention buttons' own
     * labels are NOT here: "sdpa"/"sage attention" are fixed technical names,
     * left untranslated on both this UI and the backend's Gradio one. */
    accelerationHeading: "Acceleration:",
    /** Acceleration (2026-08-04, backend §51, ledger §1-11): the fused GGUF
     * dequantization Triton kernel. Replaced the old `accelFusedGguf*` mock
     * keys ("Fused GGUF dequant + GEMM"), which were removed with the mock. */
    accelFusedGgufKernelLabel: "Fused GGUF Dequantization Kernel",
    accelFusedGgufKernelOn: "On",
    accelFusedGgufKernelOff: "Off",
    /** Shown under the row while it is on. Like `accelPrefetchNote` this is
     * reassurance, not a warning: the output is bit-identical either way. */
    accelFusedGgufKernelNote:
      "The output is identical to having it off — only how the model's compressed weights are unpacked changes, so the same seed reproduces the same frames exactly. It shortens each generation by roughly 20 seconds. If it cannot run on this machine, the previous method is used automatically and generation is unaffected.",
    accelAttentionLabel: "Attention",
    accelVaeLabel: "VAE (video decode)",
    accelVaeDefault: "Default",
    /** Technical name of the pruned VAE decoder — kept identical in both
     * dictionaries on purpose. The spelling settled on "PrunaVAED" on
     * 2026-08-05 (backend §52); the API VALUE stays `"prune_vaed"`, which is
     * an external contract and must not follow the display name. */
    accelVaePruneVaed: "PrunaVAED",
    /** Shown under the row while PrunaVAED is selected. UNLIKE the
     * prefetch/keep-resident/fused-kernel notes this IS a warning, in the same
     * spirit as `accelSageNote`: a different decoder is a different picture. */
    accelVaeNote:
      "A pruned decoder speeds up video reconstruction. Output quality may be slightly reduced. If the pruned decoder is missing on the server, the usual one is used automatically and generation is unaffected.",
    /** Tooltip on the sage button while `GET /status` explicitly reports
     * SageAttention as unusable (never shown while availability is unknown). */
    accelSageUnavailableTooltip: "SageAttention is not usable on the server, so it cannot be selected.",
    /** 裁定 113: the "Off / Spark-H3" row under the Attention row (MiniMax H3
     * only). The buttons' own labels are technical names, not translated
     * (`SettingsPanel.tsx`'s `SPARK_H3_OPTIONS`); this is the row's accessible
     * name. */
    accelSparkH3Label: "Spark-H3",
    /** Tooltip on the Spark-H3 button while `GET /status` explicitly reports it
     * as unusable (never shown while availability is unknown). */
    accelSparkH3UnavailableTooltip: "Spark-H3 is not available in this environment.",
    /** The two sliders shown while Spark-H3 is selected. */
    accelSparkH3TopkLabel: "Full-attention ratio",
    /** Tooltip on the ratio slider's two markers (10% and 20%). */
    accelSparkH3TopkMarkerTitle: "Recommended range (10–20%)",
    accelSparkH3FullStepsLabel: "Full-attention steps",
    accelSparkH3FullStepsNote: "For \"Full-attention steps\", about 20% of the total steps is a good guide (1 for 4 denoising steps, 2 for 8, 4 for 20).",
    /** Shown under the attention row while sage is selected. Both halves
     * matter: identical seeds no longer reproduce identical output down to
     * the last detail, and the payoff is roughly 1.2-1.6x. */
    accelSageNote:
      "With sage attention, fine details of the output change even with the same seed (the numeric precision differs). Speed is about 1.2-1.6x.",
    /** Acceleration (2026-08-01, backend §44): block-swap prefetch. */
    accelPrefetchLabel: "Block-swap prefetch",
    accelPrefetchOn: "On",
    accelPrefetchOff: "Off",
    /** Tooltip on the On button while `GET /status` explicitly reports
     * block-swap prefetch as unavailable (never shown while unknown). */
    accelPrefetchUnavailableTooltip: "The server is not running with block swap, so this has no effect.",
    /** Shown under the row while prefetch is on. Unlike `accelSageNote`, this
     * is reassurance, not a warning: the output is bit-identical either way. */
    accelPrefetchNote:
      "The output is identical to having it off — only the transfer method changes, so the same seed reproduces the same frames exactly. Roughly 10-13% faster.",
    /** Acceleration (2026-08-02, backend §48): keep the model skeleton
     * resident between jobs. */
    accelKeepResidentLabel: "Keep the model skeleton resident (cache between jobs)",
    accelKeepResidentOn: "On",
    accelKeepResidentOff: "Off",
    /** §1-10 (2026-08-03): tooltip on BOTH buttons while block-swap prefetch
     * is off or unavailable — keep-resident only pays off alongside it, so the
     * row is greyed out and shows Off until prefetch comes back. */
    accelKeepResidentPrefetchOffTooltip: "Available only while block-swap prefetch is enabled.",
    /** Shown under the row while keep-resident is on. Like
     * `accelPrefetchNote` this is not an output warning — the RAM cost is
     * what the reader needs at that moment, so it sits in the very first
     * sentence next to the recommendation. Wording set by the owner on
     * 2026-08-06 after the real-device gate: the measured "70s -> 10s" pair
     * and the bit-identical aside were dropped as noise for the reader. */
    accelKeepResidentNote:
      "64GB or more of memory recommended: LTX 2.3 keeps about 20GB of main memory resident, LTX 2.5 about 8GB (2.5 only keeps the part that reads the prompt). MiniMax H3 keeps its DiT and VAE. Keeps the model's CPU-side skeleton between jobs, greatly shortening the preprocessing of the second and later generations. The output does not change.",
    /** Acceleration (2026-09-03, 台帳 §3-114): keep LTX 2.5's embeddings
     * processor resident between jobs. The row is HIDDEN on the engines without
     * it (LTX 2.3 and MiniMax H3, which refuse the field), so the label names the engine
     * it belongs to — a reader who sees the row is on 2.5, and a reader who has
     * heard of it and cannot find it learns why from the label alone. */
    accelKeepResidentEmbeddingsLabel: "Keep embeddings processor resident (LTX 2.5)",
    accelKeepResidentEmbeddingsOn: "On",
    accelKeepResidentEmbeddingsOff: "Off",
    /** Shown under the row while it is on, same role as
     * `accelKeepResidentNote`: the memory cost is what the reader needs at that
     * moment, and it is not an output warning. */
    accelKeepResidentEmbeddingsNote:
      "For LTX 2.5 only. Keeps the part that arranges the prompt's reading between jobs, shortening the preprocessing of the second and later generations. It holds about 5GB of main memory, on top of the model skeleton above. The output does not change. Off by default.",
    /** Acceleration (2026-10-18, 台帳 §1-101): VRAM 16GB mode — MiniMax H3
     * only. The row is HIDDEN on the engines that publish `vram16_mode` in
     * `unsupported_features` (LTX 2.3 / 2.5). The name is the owner's (ruling
     * 44) and stays the same in both languages. */
    accelVram16Label: "VRAM 16GB mode",
    accelVram16On: "On",
    accelVram16Off: "Off",
    /** Shown under the row while it is on (the default), like the fused-kernel
     * note: reassurance, not a warning — precision does not change. */
    accelVram16Note:
      "For MiniMax H3 only. Splits the denoising computation so the job fits in 16GB of VRAM. Precision does not change.",
    /** Acceleration: the "Fast VAE" dropdown — MiniMax H3 only, pi-H3 (ruling
     * 107) and Sol-H3-VAE in one list. HIDDEN on the engines that publish
     * `pi_h3` / `sol_vae` in `unsupported_features` (LTX 2.3 / 2.5). Its name
     * and the six option labels are the owner's and stay the same in both
     * languages. */
    accelFastVaeLabel: "Fast VAE",
    accelFastVaeOff: "Off",
    accelFastVaePiH3FourSteps: "pi-H3(v1) 4s",
    accelFastVaePiH3TwoSteps: "pi-H3(v1) 2s",
    accelFastVaePiH3V15FourSteps: "pi-H3(v1.5) 4s",
    accelFastVaePiH3V15TwoSteps: "pi-H3(v1.5) 2s",
    accelFastVaeSol: "Sol",
    /** The one line under the dropdown while any pi-H3 option is greyed out.
     * The owner's wording. */
    accelFastVaePiH3NotInstalledNote: "Greyed-out versions are not installed. Add them with install-MiniMaxH3-pi-H3.bat.",
    /** The plain note under the dropdown, per choice (none for Off). The
     * owner's wording. */
    accelFastVaePiH3FourStepsNote: "pi-H3 v1.0 4steps model.",
    accelFastVaePiH3TwoStepsNote: "pi-H3 v1.0 2steps model.",
    accelFastVaePiH3V15FourStepsNote: "pi-H3 v1.5 4steps model.",
    accelFastVaePiH3V15TwoStepsNote: "pi-H3 v1.5 2steps model.",
    accelFastVaeSolNote:
      "A lightweight decoder (Sol-H3-VAE) speeds up generation. Output quality may be slightly reduced. When Sol cannot be used (e.g. the video is too long), the standard VAE is used instead.",
    /** Ends the note paragraph in red bold while a pi-H3 choice is selected
     * (the owner's wording, ruling 107 ①). A note only — nothing stops the job. */
    accelPiH3Note: "pi-H3 is not recommended when using Turbo LoRA or Turbo models.",
    /** Sits between the choice's note and {@link accelPiH3Note}, in the plain
     * type (the owner's wording). The English text carries its own leading and
     * trailing space to separate the three sentences; the Japanese is written
     * without any. */
    accelPiH3NoteDetail: " Generation is faster, but video quality is reduced. ",
    /** Acceleration (台帳 §1-297): "Keep reference latents resident" — MiniMax
     * H3 only. The row is HIDDEN on the engines that publish
     * `keep_reference_latents` in `unsupported_features` (LTX 2.3 / 2.5), so the
     * label names the engine it belongs to, like the embeddings-processor row. */
    accelKeepReferenceLatentsLabel: "Keep reference latents resident (MiniMax H3)",
    accelKeepReferenceLatentsOn: "On",
    accelKeepReferenceLatentsOff: "Off",
    /** Shown under the row while it is on: the main-memory cost is what the
     * reader needs at that moment; not an output warning. */
    accelKeepReferenceLatentsNote:
      "64GB or more of main memory recommended. Keeps the encoded reference pictures, videos and audio in main memory, so the next generation with the same references and the following clips of a Chained job skip their encoding. The output does not change.",
    /** Acceleration (台帳 §1-298 / §1-299): "Text encoder conditioning cache" —
     * MiniMax H3, LTX 2.3 and LTX 2.5 all take it, so the label names no engine.
     * Still hidden where an older server publishes `keep_text_conditioning` in
     * `unsupported_features`. */
    accelKeepTextConditioningLabel: "Text encoder conditioning cache",
    accelKeepTextConditioningOn: "On",
    accelKeepTextConditioningOff: "Off",
    /** Shown under the row while it is on: what the row does and its main-memory cost. */
    accelKeepTextConditioningNote:
      "Caches the conditioning the text encoder outputs and reuses it to speed up generation. 64GB or more of memory recommended (because the cache is kept in main memory. LTX: about 13 MB per entry; MiniMax H3: under 1 MB per entry for a prompt alone, several hundred MB with many references; held per clip in Chained)",
    /** Acceleration (台帳 §1-303): "Text encoder combined read" — MiniMax H3
     * only. The row is HIDDEN on the engines that publish `te_combined_read` in
     * `unsupported_features` (LTX 2.3 / 2.5). */
    accelTeCombinedReadLabel: "Text encoder combined read",
    accelTeCombinedReadOn: "On",
    accelTeCombinedReadOff: "Off",
    /** Shown under the row while it is on, as the first of FOUR lines in ONE
     * paragraph: this note, {@link accelTeCombinedReadNegative},
     * {@link accelTeCombinedReadLongVideo} (red bold) followed by
     * {@link accelTeCombinedReadLongVideoDetail} (plain), and
     * {@link accelTeCombinedReadExperimental}. */
    accelTeCombinedReadNote: "For a Chained job, the text encoder processes all clips together in one pass.",
    /** Second line: the negative-prompt case, which applies to Single too. */
    accelTeCombinedReadNegative:
      "* In Single too, when there is a negative prompt, the text encoder's usual two passes are combined into one.",
    /** First half of the third line, rendered as a red bold warning
     * (`field-hint-error`, like the pi-H3 note). */
    accelTeCombinedReadLongVideo: "* With a long reference video, generation may become slower.",
    /** Second half of the third line, in plain type right after
     * {@link accelTeCombinedReadLongVideo}. The English text carries its own
     * leading space to separate it from the warning; the Japanese is written
     * without any. */
    accelTeCombinedReadLongVideoDetail: " (On an RTX 4070 Ti SUPER: reference videos of 8 seconds or longer)",
    /** Fourth line. */
    accelTeCombinedReadExperimental: "* Experimental: verified only on an RTX 4070 Ti SUPER.",
    /** §3-164 (2026-09-24): the Output group, right after Acceleration. */
    outputHeading: "Metadata output:",
    embedMp4MetadataLabel: "Write generation conditions into the generated mp4 as metadata",
    embedMp4MetadataOn: "On",
    embedMp4MetadataOff: "Off",
    /** §3-166 (2026-09-24): the base-model dropdown above the Models section,
     * the same control as the header's. */
    baseModelHeading: "Base model",
    backendUrlLabel: "Backend URL",
    backendUrlPlaceholder: "http://127.0.0.1:18620",
    loadingCurrent: "Loading current settings…",
    loadError: "Could not load the current backend URL.",
    save: "Save",
    saving: "Saving…",
    invalidUrl: "Invalid backend URL. Use a URL such as http://127.0.0.1:18620.",
    close: "Close",
    /** N11/N10: config-derived sections at the bottom of the panel, both
     * fed by a single `useConfig()` call (`GET /config`,
     * Docs/API_REFERENCE.md §3.2). */
    configLoading: "Loading configuration…",
    /** The comfort-limit guide (§3-163; one column per base model × weight
     * class since §1-31). The weight-class names read "4-bit / 8-bit / Q6_K"
     * here and "4bit / 8bit / Q6_K" in Japanese (owner decision). "all on" on
     * a header is a declaration: it names the condition the served row
     * carries, so a manifest change to that condition must change the header
     * too. The SHAPE of the table (which rows, which columns) is
     * `shell/comfortDisplayTable.ts` — these are only its labels. */
    comfortSectionTitle: "Comfort-limit guide",
    comfortHint:
      "A rough guide to the frame counts that avoid the slowdown caused by VRAM overflow (see COMFORT_LIMIT_TABLE.md for details).",
    comfortResolutionHeader: "Resolution",
    comfortColumnLtxDefault: "2.3 4-bit default",
    comfortColumnLtx4bit: "2.3 4-bit all on",
    comfortColumnLtx8bit: "2.3 8-bit",
    comfortColumnLtxQ6k: "2.3 Q6_K all on",
    comfortColumnLtx25_4bit: "2.5 4-bit",
    comfortColumnLtx25_8bit: "2.5 8-bit",
    comfortColumnLtx25Q6k: "2.5 Q6_K",
    /** The empty cell. A dedicated key rather than a literal in the panel:
     * the em dash is copy, and a font that renders it badly is a translation
     * problem, not a code change. */
    comfortDash: "—",
    rawConfigSectionTitle: "Raw /config",
    rawConfigFallbackNote: "Showing the built-in fallback configuration — the server could not be reached.",
    /** N13: API-key status badge — shows whether the server has one
     * configured, never the key itself. */
    apiKeySectionTitle: "API key",
    apiKeyHint: "Whether the server has an API key configured. The key itself is never shown here.",
    apiKeySet: "Configured",
    apiKeyUnset: "Not configured",
    apiKeyUnknown: "Unknown",
    /** N4: "danger zone" section — an explicit pipeline unload and a bulk
     * purge of every finished (completed/failed/cancelled) job. Both actions
     * require a second, explicit confirmation click (see
     * `DangerZonePanel.tsx`) — there is no undo for either. */
    dangerZoneSectionTitle: "Danger zone",
    dangerZoneHint: "These actions are immediate and cannot be undone.",
    unloadButton: "Unload pipeline",
    unloadConfirm: "This frees the loaded engine's VRAM. Unload now?",
    unloadConfirmButton: "Unload now",
    dangerCancelButton: "Cancel",
    unloadDone: "Pipeline unloaded.",
    unloadBusy: "Cannot unload while a generation job is running.",
    unloadLoading: "The server is still loading a model. Wait for it to finish, then try again.",
    unloadError: "Failed to unload the pipeline.",
    purgeButton: "Purge finished jobs",
    purgeConfirm: "This permanently deletes every finished job (completed, failed, or cancelled). Purge now?",
    purgeConfirmButton: "Purge now",
    purgeDone: (count: number): string => `Deleted ${count} finished job${count === 1 ? "" : "s"}.`,
    purgeNone: "No finished jobs to delete.",
    /** Some (or all) of the terminal jobs found by the sweep failed to
     * delete — distinct from `purgeNone` (there was nothing to purge at
     * all). */
    purgePartial: (deleted: number, attempted: number): string =>
      `Deleted ${deleted} of ${attempted} finished job(s); the rest could not be removed.`,
    purgeError: "Failed to fetch the job list.",
  },
  /** Model management (S1): the Settings panel's "Models" section —
   * per-category (transformer/text_encoder/video_vae/audio) selection +
   * `POST /pipeline/load` (Docs/API_REFERENCE.md §3.3/§3.5). Independent of
   * the connection-settings save flow above (mirrors `gradio_ui/ui.py`'s
   * "Independent section" ruling for the same feature). */
  models: {
    sectionTitle: "Models",
    hint: "Selections apply when you press Load. \"default\" is the stock configuration.",
    /** Owner ruling 2026-08-20 on the wording: "checkpoint" rather than the
     * internal component name "transformer", because that is what the model
     * sites (CivitAI et al.) call the file the user downloads; and no engine
     * name on the text encoder, so a base model that ships something other
     * than Gemma needs no string change here. */
    categories: {
      transformer: "Video model (checkpoint)",
      text_encoder: "Text encoder",
      video_vae: "Video VAE",
      audio: "Audio model (audio VAE + vocoder)",
    },
    refreshButton: "Refresh model list",
    loadButton: "Load selected models",
    loadingNotice: "Loading models… switching rebuilds the engine and can take several minutes.",
    fetchError: "Failed to fetch the model list.",
    loadSuccess: (summary: string): string => `Models loaded: ${summary}`,
    loadFailed: (detail: string): string => `Model load failed: ${detail}`,
    missingSuffix: "file missing",
    jobBusy: "Cannot switch models while a generation job is running.",
    errorHints: {
      MODEL_NOT_FOUND: "Unknown model name. Refresh the model list and choose again.",
      MODEL_FILE_MISSING: "The model file is missing on disk. Re-download it or choose another model.",
      MODEL_INCOMPATIBLE: "The selected file is not valid for this category. Choose another model.",
      PIPELINE_LOAD_FAILED: "Failed to load the model pipeline. Check the server's VRAM and logs, then retry.",
    },
  },
  /** §1-80 Repeat count: the Single / Chained Generate bar's "run the same
   * conditions N times in a row" field and its Stop button. `countLabel` is
   * deliberately identical in en and ja (owner decision). */
  repeatRun: {
    countLabel: "Repeat count",
    stopButton: (left: number): string => `Stop (${left} left)`,
    settingsChangedToast: "Generation settings changed. They will apply from the next run.",
  },
};

/** Structural shape both dictionaries must satisfy — every leaf in `ja` must
 * exist at the exact same path as in `en` (checked by `npm run typecheck`).
 * Deliberately *not* `typeof en` from an `as const` object: without a const
 * assertion, plain string properties widen to `string` (not their English
 * literal value), so `ja`'s translations aren't forced to reuse `en`'s text. */
export type Strings = typeof en;

export const ja: Strings = {
  toolVersion: {
    ariaLabel: "ベースモデル",
    unknown: "ベースモデル",
    optionNotInstalled: (displayName: string): string => `${displayName}（未導入）`,
    optionPartial: (displayName: string): string => `${displayName}（一部未導入）`,
    switched: (displayName: string): string => `${displayName}へ切り替えました。`,
    notInstalled: (displayName: string, installer: string): string =>
      `${displayName}はまだ導入されていません。バックエンドのフォルダにある${installer}をダブルクリックして重みファイルを取得したあと、AviUtl2を起動し直してから選び直してください。`,
    switchFailedBusy: "生成中はベースモデルを切り替えられません。",
    switchFailedLoading: "モデルの読み込み中です。完了してから切り替えてください。",
    switchFailedRejected: (reason: string): string => `ベースモデルを切り替えられませんでした: ${reason}`,
    switchFailed: (message: string): string => `ベースモデルを切り替えられませんでした: ${message}`,
  },
  connection: {
    checking: "接続中…",
    connected: (pluginVersion: string): string => `接続済み (${pluginVersion})`,
    disconnected: "ネイティブブリッジに接続できません",
  },
  editInfo: {
    button: "編集情報を取得",
    buttonBusy: "取得中…",
    heading: "編集情報",
    empty: "まだ編集情報を取得していません。",
    fields: {
      width: "幅",
      height: "高さ",
      rate: "フレームレート",
      scale: "スケール",
      sampleRate: "サンプルレート",
      frame: "フレーム",
    },
  },
  error: {
    heading: "エラー",
  },
  serverStatus: {
    checking: "接続中…",
    bridgeUnavailable: "ネイティブブリッジに接続できません",
    offline: "サーバー未起動",
    online: "サーバー稼働中",
    busy: "生成中",
    loadingModels: "モデル読み込み中…",
    error: "状態取得エラー",
    retry: "再試行",
  },
  modes: {
    toolbox: "Toolbox",
    single: "Single",
    chained: "Chained",
    edit: "Edit",
    inventory: "Inventory",
    unsupportedByBaseModel: "選択中のベースモデルでは使えません。このタブを使うには、上のベースモデルを切り替えてください。",
  },
  edit: {
    subTabsAriaLabel: "編集ツールの切り替え",
    subTabs: {
      retake: "Retake",
      outpainting: "Outpainting",
      inpainting: "Inpainting",
      alphaGen: "Alpha Gen",
    },
    unavailableOnBaseModel: {
      retake:
        "Retake（撮り直し）は、選択中のベースモデルでは使えません。使うには、上のベースモデルを切り替えてください。",
      outpainting:
        "Outpainting（画角拡張）は、選択中のベースモデルでは使えません。使うには、上のベースモデルを切り替えてください。",
      inpainting:
        "Inpainting（マスクによる部分再生成）は、選択中のベースモデルでは使えません。使うには、上のベースモデルを切り替えてください。",
      alphaGen: "Alpha Gen（背景透過）は、LTX 2.5専用の機能です。",
    },
    retake: {
      heading: "Retake（リテイク：撮り直し）",
      summary: (minFrames: number): string =>
        `動画の選択された区間を再生成する機能です。選択されていない部分はそのまま残ります。（最小${minFrames}f。短すぎると元動画からほとんど変化しません）`,
      rangeBand: {
        label: "撮り直す区間",
        startHandle: "撮り直しの開始位置",
        endHandle: "撮り直しの終了位置",
        startValueText: (frame: number, seconds: string): string => `開始 ${frame}フレーム（${seconds}秒）`,
        endValueText: (frame: number, seconds: string): string => `終了 ${frame}フレーム（${seconds}秒）`,
        placementReadout: (startFrame: number, endFrame: number, gridStep: number, gridOffset: number): string =>
          `タイムラインの ${startFrame}〜${endFrame} フレーム目を撮り直します。（※フレーム数は「${gridStep}の倍数+${gridOffset}」です）`,
        readout: (frames: number, seconds: string): string => `（窓 ${frames}フレーム・${seconds}秒）`,
        maxNote: (maxFrames: number): string =>
          `撮り直せる長さは最大 ${maxFrames} フレームです。これより長くは伸ばせません。`,
        glueNote:
          "区間の両端にある縞模様は、前後の映像となめらかにつなぐための「のりしろ」です。ここには元の映像がそのまま残り、撮り直されるのはその内側だけです。のりしろだけを動かすことはできません。",
      },
      idle: "タイムライン上で動画を右クリックし、撮り直したい範囲を選んでから「選択範囲を撮り直す」を選んでください。",
      awaitingSource:
        "素材を外しました。タイムライン上で動画を右クリックし、撮り直したい範囲を選んでから「選択範囲を撮り直す」を選んでください。下の設定はこのまま残ります（幅と高さは新しい素材に合わせ直されます）。",
      clearButton: "撮り直しを取りやめて設定を戻す",
      resetSourceButton: "別の場所を撮り直す（この設定のまま）",
      sourceHeading: "素材",
      sourceThumbAlt: "動画を設定済み",
      uploading: "素材を読み込んでいます…",
      sourceReadout: (
        fileName: string,
        seconds: string,
        frames: number,
        fps: number,
        width: number,
        height: number,
      ): string => {
        const size = width > 0 && height > 0 ? `／${width}×${height}` : "";
        return `${fileName} ${seconds}秒 ${frames}フレーム（${fps}fps換算）${size}`;
      },
      sourceFixedNote: "素材は右クリックした動画で固定されています。ここでは差し替えられません。",
      loadFailed: "素材を読み込めませんでした。いったんこのタブを離れて、右クリックからやり直してください。",
      trimFailed:
        "この動画はタイムライン上で一部だけを使っていますが、その部分を切り出せませんでした。このまま進むと違う場所を撮り直してしまうため、続行できません。",
      audioHeading: "撮り直す対象",
      audioBoth: "映像と音声",
      audioVideoOnly: "映像のみ（音声は元のまま）",
      audioStrengthLabel: "音声の Strength",
      audioStrengthHint: "0 で音声を作り直し、1 で元の音声のままにします。",
      glueHint: (headFrames: number, tailFrames: number): string =>
        `のりしろは前 ${headFrames} フレーム・後ろ ${tailFrames} フレームです。`,
      noticesHeading: "生成する前に",
      noticeDifferent:
        "撮り直した区間は別のテイクになります。同じ指示文でも、元の映像と1コマ単位で同じにはなりません。",
      noticeGlueQuality:
        "のりしろの部分は元の映像を保ちますが、一度だけ再エンコードされるため、画質はごく僅かに変化します。",
      noticeSilentAudio:
        "この区間に音が入っていない素材で「映像と音声」を選ぶと、無音だった部分に音が付きます。無音のままにしたいときは「映像のみ」を選んでください。",
      noticeSilentAudioStrength: "Strength を 0 にすると、無音だった区間に音が付くことがあります。",
      noAudioWarning: "この動画には音声トラックがありません。「撮り直す対象」を「映像と音声」にしてください。",
      noAudioStrengthWarning: "この動画には音声トラックがありません。「音声の Strength」を 0 にしてください。",
      staleWarning:
        "このパネルを開いてから、タイムラインの選択が変わりました。撮り直されるのは、ここに表示されている範囲です。",
      generateButton: "選択範囲を撮り直す",
      generatingButton: "送信中…",
      generateReasons: {
        sourceMissing: "素材がまだ読み込まれていません。",
        sourceUploading: "素材の読み込みが終わるのを待っています。",
        sourceUploadFailed: "素材を読み込めませんでした。",
        sourceTrimFailed: "タイムラインで使っている部分を切り出せませんでした。",
        rangeUnusable:
          "選んだ範囲からは撮り直す区間を作れません。動画が実際に再生されている部分の中で範囲を選び直してください。",
        outOfMaterial: "素材が、撮り直せる最短の区間よりも短いです。",
      },
    },
    outpainting: {
      heading: "Outpainting",
      sourceHeading: "素材",
      sourceHint: "動画ファイルをドラッグ＆ドロップしてください。",
      sourceThumbAlt: "動画を設定済み",
      chooseButton: "元になる動画を選ぶ",
      changeButton: "元になる動画を選び直す",
      uploadingButton: "アップロード中…",
      clearButton: "元になる動画を外す",
      none: "元になる動画がまだ設定されていません。",
      sourceReadout: (width: number, height: number, seconds: string): string =>
        `${width}×${height}ピクセル／${seconds}秒`,
      padsHeading: "描き足す量",
      padLeft: "左",
      padRight: "右",
      padTop: "上",
      padBottom: "下",
      gridNote: (multiple: number): string => `縦横は${multiple}ピクセルの倍数でなければならない。`,
      centeringLabel: "センタリング",
      blurLabel: "マスクブラー",
      blurZero: "0px（膨張なし）",
      blendNote: (px: number): string =>
        `拡張の境界から内側約${px}pxは、元動画と拡張部分が馴染むようにマスクブラーがかかる（※拡張部分にマスクの緑色が残る場合は、マスクブラーを強めること）`,
      blurWarning: "この値では元動画のほぼ全体が混ぜ合わせの対象になります。",
      featherNote: (px: number): string =>
        `元動画の縁から内側約${px}pxは、元動画の縁と生成した絵が馴染むようにマスクブラーで混ぜ合わせる（元動画をそのまま残したいときは 0 にする）`,
      audioStrengthLabel: "音声の Strength",
      audioStrengthHint: "0 で音声を作り直し、1 で元の音声のままにします。",
      noAudioStrengthWarning: "この動画には音声トラックがありません。「音声の Strength」を 0 にしてください。",
      canvasReadout: (width: number, height: number): string => `${width} × ${height} pxサイズに拡張して生成`,
      numFramesLabel: "フレーム数",
      previewAlt: (
        canvasWidth: number,
        canvasHeight: number,
        sourceWidth: number,
        sourceHeight: number,
      ): string =>
        `プレビュー：${canvasWidth}×${canvasHeight}ピクセルに広げたキャンバスの中に、元の${sourceWidth}×${sourceHeight}ピクセルの動画が置かれています。`,
      previewLegendSource: "青い四角：元動画のサイズ",
      previewLegendCanvas: "青線：拡大後の動画サイズ",
      previewLegendBlend: (px: number): string => `破線：ピクセルが維持される範囲（境界から約${px}px内側）`,
      comfortWarning: (tokens: number): string =>
        `この大きさと長さでは、処理量がおよそ${tokens}単位になります。これは、このパソコンで映像用メモリー（VRAM）が足りなくなり始める目安を超えています。実行はできますが遅くなることがあります。描き足す量を減らすか、尺を短くしてください。`,
      spillWarning: "生成速度が2〜4倍遅くなる可能性があります。",
      generateButton: "生成",
      generatingButton: "生成中…",
      generateReasons: {
        sourceMissing: "広げたい動画を設定してください。",
        sourceUploading: "元になる動画のアップロード完了を待ってください。",
        sourceUploadFailed: "元になる動画をアップロードできませんでした。ファイルを選び直してください。",
        sourceTrimFailed:
          "元動画の範囲切り出しが適用されませんでした。プラグインが古い可能性があります。プラグインを更新するか、ファイルを選び直すと全体を使って実行できます。",
        mediaInfoUnknown:
          "元になる動画の大きさと長さを読み取れませんでした。ファイルを選び直すか、別の形式の動画を使ってください。",
        padsZero: "上下左右のどれかに、描き足す量を設定してください。",
        canvasWidthOffGrid: (multiple: number): string => `幅は${multiple}の倍数でなければなりません。`,
        canvasHeightOffGrid: (multiple: number): string => `高さは${multiple}の倍数でなければなりません。`,
        canvasWidthTooLarge: "幅の上限は4096ピクセルです。",
        canvasHeightTooLarge: "高さの上限は4096ピクセルです。",
        innerTooSmall: (minSide: number): string =>
          `元の動画は縦横とも${minSide}ピクセル以上が必要です。もっと大きい動画を使ってください。`,
        loraMissing: (loraName: string): string =>
          `制御用の追加学習データ「${loraName}」がサーバーに入っていません。導入したうえで、Inventory（在庫）の画面で一覧を読み込み直してください。`,
      },
    },
    inpainting: {
      heading: "Inpainting（マスクによる部分再生成）",
      summary:
        "部分フィルタの枠の内側だけを描き替えます。タイムラインで部分フィルタと対象の動画をそれぞれ右クリックして、この画面へ送ってください。（※部分フィルタの設置方法：タイムラインを右クリック→メディアオブジェクトを追加→画面効果→部分フィルタ）",
      idle: "タイムライン上で部分フィルタを右クリックして「🎯 部分フィルタ → 🖌 Inpainting のマスクに使う」を、動画を右クリックして「🎬 動画 → 🎬 Inpaintingする」を選んでください。順番はどちらからでも構いません。",
      clearButton: "Inpaintingを取りやめて設定を戻す",

      partialFilterHeading: "マスクに使う部分フィルタ",
      partialFilterNone: "マスクに使う部分フィルタを、タイムラインの右クリックメニューから入力してください。",
      partialFilterReadout: (layer: number, startFrame: number, endFrame: number, midpoints: number): string =>
        `レイヤー${layer}／${startFrame}〜${endFrame}フレーム目／中間点${midpoints}個`,

      targetHeading: "描き替える動画",
      targetNone: "対象の動画がまだ届いていません。タイムラインで動画を右クリックしてください。",
      targetThumbAlt: "動画を設定済み",
      uploading: "動画を読み込んでいます…",
      targetReadout: (width: number, height: number, seconds: string): string =>
        `${width}×${height} · ${seconds}秒`,
      loadFailed: "動画を読み込めませんでした。もう一度右クリックからやり直してください。",
      trimFailed:
        "この動画はタイムライン上で一部だけを使っていますが、その部分を切り出せませんでした。このまま進むと違う場所を描き替えてしまうため、続行できません。",

      framesLabel: "フレーム数",
      comfortWarning: (tokens: number): string =>
        `この大きさと長さでは、処理量がおよそ${tokens}単位になります。これは、このパソコンで映像用メモリー（VRAM）が足りなくなり始める目安を超えています。実行はできますが遅くなることがあります。フレーム数を減らすか、もっと小さい動画を使ってください。`,
      windowReadout: (startFrame: number, endFrame: number): string =>
        `タイムラインの ${startFrame}〜${endFrame} フレーム目を描き替えます。`,
      windowShifted: "部分フィルタが動画の終わりに近いため、窓を頭側へずらしました。",
      windowNotCoveredNote:
        "部分フィルタよりも短いフレーム数が指定されています。動画の末尾側はInpaintされません。",

      blend: {
        heading: "マスク周囲の「のりしろ」",
        stage1Label: "Stage-1",
        stage2Label: "Stage-2",
        note: (px: number): string => `※マスク周囲の約${px}pxが「のりしろ」になります。`,
        noteUnknown: "※マスクを周囲の動画と馴染ませる「のりしろ」の強度。のりしろの幅は、対象動画の長辺のピクセル数に基づいて算出される。",
      },
      h3BlendNote: (px: number): string => `※マスクの縁から外側へ約${px}pxを、元の動画となじませます。`,
      h3BlendNoteUnknown: "※マスクの縁を元の動画となじませる強さ。なじませる幅は、対象動画の長辺のピクセル数に基づいて算出される。",
      h3FixedFpsNote: (fps: number): string =>
        `選択中のベースモデルは${fps}fps固定で生成します（タイムラインにはプロジェクトのフレームレートに換算して配置します）。`,

      glueHeading: "時間軸の「のりしろ」の有無",
      glueYes: "あり",
      glueNo: "なし",
      glueFramesLabel: "のりしろのフレーム数",
      glueNote:
        "物体除去などの用途では「なし」、物体の色変えなどの用途では「あり」を推奨します。のりしろ「あり」の場合、Inpaintする区間よりも前の動画と自然に繋がります（その代わり、物体が消えづらくなります）",

      maskRendering: "マスクを描画しています…",
      maskRenderingProgress: (index: number, total: number): string =>
        `マスクを描画しています… ${index} / ${total} フレーム`,
      maskUploading: "マスクを送信しています…",

      seedGone: "部分フィルタが見つかりません。",
      maskBusy: "追尾かマスクの描画が実行中です。",
      maskFailed: "マスクを作れませんでした。もう一度お試しください。",
      noAudioStrengthWarning: "元動画に音声トラックがありません。音声の Strength を 0 にするか、音声つきの動画を使ってください。",

      noticesHeading: "生成する前に",
      promptNotes: {
        coverWholeSubject:
          "部分フィルタは被写体の全体（脚や足の先まで）を、影・反射・接地面も含めて広めに覆ってください。一部が枠の外に残ると、その文脈に引きずられて描き替わります。",
        writePositively:
          "消したいときは「空の芝生」のように、代わりに描くものを肯定形で書いてください（「人はいない」のような否定の指示は効きません）。",
        blurIgnored:
          "部分フィルタの「ぼかし」はマスクには効きません（境界のなじみはサーバー側が付けます）。",
      },
      busyRightClick: "マスクの描画か送信が進行中です。終わってからやり直してください。",

      generateButton: "Inpaintingを実行",
      generatingButton: "送信中…",

      generateReasons: {
        partialFilterMissing: "マスクに使う部分フィルタを右クリックしてください。",
        targetMissing: "Inpaintする動画をタイムラインの右クリックから入力してください。",
        sourceUploading: "動画の読み込みが終わるのを待っています。",
        sourceUploadFailed: "動画を読み込めませんでした。",
        sourceTrimFailed: "タイムラインで使っている部分を切り出せませんでした。",
        mediaInfoUnknown:
          "対象の動画の解像度を読み取れませんでした。右クリックからやり直すか、別の形式の動画を使ってください。",
        resolutionMismatch: (
          filterWidth: number,
          filterHeight: number,
          targetWidth: number,
          targetHeight: number,
        ): string =>
          `部分フィルタの解像度（＝プロジェクトの解像度）と対象動画の解像度を一致させてください。AviUtl2の「シーンの設定」でプロジェクトの解像度を動画に合わせてから、部分フィルタを右クリックし直してください。（※部分フィルタ＝${filterWidth}*${filterHeight}px、対象動画＝${targetWidth}*${targetHeight}pxで不一致）`,
        windowNotCovered: "この長さの窓は対象の動画に収まりません。フレーム数を減らしてください。",
        maskRendering: "マスクの描画が終わるのを待っています。",
      },
    },
    alphaGen: {
      heading: "Alpha Gen（透過用マットの作成）",
      summary: "動画から、背景を抜くための白黒のマット動画を作ります。白＝残す・黒＝透明。",
      sourceHeading: "入力動画",
      dropHint: "動画をここへドロップするか、タイムラインの動画を右クリックして送ってください。",
      sourceThumbAlt: "動画を設定済み",
      chooseButton: "元になる動画を選ぶ",
      changeButton: "元になる動画を選び直す",
      clearButton: "元になる動画を外す",
      fpsLabel: "元動画の fps",
      fpsUnknown: "不明",
      startFromPlayback: (seconds: string): string => `元動画の ${seconds} 秒（再生位置）から`,
      startFromHead: "動画の冒頭から",
      framesLabel: "フレーム数",
      framesRecommend: "推奨：121フレーム以下",
      secondsText: (seconds: string): string => `約 ${seconds} 秒`,
      lightModeShrinkWarning: "軽量モードでは、この条件は縮小して生成し、元の寸法へ戻します。",
      lightModeLabel: "軽量モード（速いが、輪郭の精度は落ちる）",
      lightModeSmallWarning: "軽量モードでは、小さな動画（1280*768未満）の背景除去の精度が悪化します。",
      oversizeNote: "1920*1088を超えるサイズでは、背景透過の精度が下がります",
      framesAdjusted: "フレーム数が自動調整されました",
      uploadFailed: "動画をアップロードできませんでした。",
      generateButton: "マットを作成",
      generatingButton: "送信中…",
      uploadingButton: "アップロード中…",
      reasons: {
        sourceMissing: "入力動画を選んでください。",
        sourceTooShort: "動画が短すぎます（9フレーム以上が必要です）。",
        uploading: "動画のアップロードが終わるのを待っています。",
      },
    },
    comingSoon: "この機能はまだ準備中です。ここは画面の枠だけを先に用意したもので、操作できる項目はまだありません。",
  },
  promptBar: {
    label: "プロンプト",
    placeholder: "生成したい映像を文章で説明してください…",
    dynamicBadge: "Dynamic",
  },
  nag: {
    heading: "ネガティブプロンプト",
    onBadge: "【🔴ON】",
    textLabel: "ネガティブプロンプト",
    enableLabel: "non-CFG Negative",
    methodNag: "NAG",
    methodVsf: "VSF",
    methodVsfHint: "実用域はscale 1.5〜5。0にしても無効にはなりません（無効化はチェックを外してください）。",
    methodNagUnavailableHint: "このベースモデルでは NAG 方式は使えません（VSF 方式だけ使えます）。",
    scaleLabel: "NAG scale",
    vsfScaleLabel: "VSF scale",
    advancedHeading: "詳細設定",
    tauLabel: "NAG tau（正規化しきい値）",
    alphaLabel: "NAG alpha（混合率）",
    resetTooltip: "スライダーを既定値に戻します。",
  },
  chained: {
    heading: "Chained",
    modeBadge: {
      v2v: "V2V継続（続きを生成）",
      scratch: "ゼロから連結",
    },
    configFallbackWarning:
      "サーバーからプリセット・上限値を取得できませんでした — 内蔵の既定値を使用しています。実際のサーバーと値が異なる場合があります。",
    unavailableOnBaseModel: {
      sourceVideo:
        "冒頭動画は、選択中のベースモデルでは使えません。連結生成そのものは使えます。動画を読み込むには、上のベースモデルを切り替えてください。",
      sourceAudio:
        "音声から生成（A2V）は、選択中のベースモデルでは使えません。連結生成そのものは使えます。音声を読み込むには、上のベースモデルを切り替えてください。",
      endSource:
        "素材（末尾）は、選択中のベースモデルでは使えません。連結生成そのものは使えます。末尾の素材を読み込むには、上のベースモデルを切り替えてください。",
      referenceVideo:
        "参照動画（制御系IC-LoRA）は、選択中のベースモデルでは使えません。連結生成そのものは使えます。IC-LoRA の参照動画を読み込むには、上のベースモデルを切り替えてください。",
      startImage:
        "キーフレーム制御は、選択中のベースモデルでは使えません。連結生成そのものは使えます。画像を使うには、上のベースモデルを切り替えてください。",
    },
    presets: {
      label: "プリセット",
      placeholder: "プリセットを選択…",
    },
    latentAnchor: {
      heading: "Latent anchor",
      headingHint: "連結クリップ数が増えると、色調が濃くなる場合があります。それを補正します。",
      enableLabel: "Latent anchor を使う",
      unavailable: {
        piH3: "pi-H3 がオンのときは使えません。",
        singleClip: "クリップが 1 つのときは使えません。",
      },
      strengthLabel: "補正の強さ",
      strengthHint: "クリップ1の色調にどれだけ近づけるかを指定します。強度が上がると細部がボヤける場合があります。",
      rampLabel: "なじませ区間",
      // 「22フレーム」 has no space: the owner's wording, kept as written.
      rampHint: (frames: number): string =>
        `補正の強さが最大になるまでの区間を指定します。クリップの繋ぎ目での色調の急変を防ぎ、自然になじませます。（冒頭と末尾の${frames}フレームは指定できません）`,
      windowLabel: "色調の基準区間",
      windowHint: "クリップ1のうち、色調補正の基準にする区間を指定します。",
      windowStartLabel: "色調の基準区間の開始",
      windowEndLabel: "色調の基準区間の終点",
      frameValueText: (frame: number): string => `フレーム ${frame}`,
      windowRangeText: (start: number, end: number): string => `${start}〜${end}`,
      capHeading: "補正の上限",
      capContrastLabel: "濃さ",
      capContrastHint: "コントラスト・彩度の補正の効きすぎを防ぎます。",
      capColorLabel: "色味",
      capColorHint: "明るさ・色合いの補正の効きすぎを防ぎます。",
    },
    clipsHeading: "クリップ",
    referencesToggleLabel: "References",
    addClipButton: "クリップを追加",
    removeClipButton: "クリップを削除",
    clipLabel: (index: number): string => `クリップ ${index + 1}`,
    clipKeyframes: {
      toggleLabel: "キーフレーム制御",
      carriedOverHint: (frames: number): string =>
        `先頭の ${frames} フレームは前のクリップから引き継ぐため、画像を置けません。`,
      blockedBySourceVideo: "冒頭動画があるため、クリップ 1 には画像を置けません。",
    },
    clipPromptLabel: "個別プロンプト",
    clipPromptPlaceholder: "このクリップに個別のプロンプトを追加する。",
    clipNumFramesLabel: "尺",
    audioDriftNote: "音声がわずかにズレる可能性があります。",
    clipAudioWindow: {
      label: (startSec: string, endSec: string): string => `🎵 担当時間帯 ${startSec}〜${endSec}秒`,
      tooltip: "このクリップが担当する音声の区間です。隣のクリップと少し重なります（継ぎ目のクロスフェード）。",
    },
    clipReferenceA2vWindow: {
      label: (startSec: string, endSec: string): string => `🎵 担当区間 ${startSec}〜${endSec}秒`,
      tooltip: (overlapFrames: number): string => `隣のクリップと ${overlapFrames} フレーム重なります。`,
    },
    clipReferenceFollow: {
      label: "後続クリップにも同じ参照素材を使う",
      a2vBlocked: "Audio to video が on のクリップがあります。",
      followedNote: (index: number): string => `クリップ ${index + 1} の参照素材が使われます。`,
    },
    minClipsError: (min: number): string => `最低 ${min} 本のクリップが必要です（元動画が未指定のため）。`,
    maxClipsReached: (max: number): string => `クリップは最大 ${max} 本までです。`,
    totalFramesLabel: (total: number, max: number): string => `合計入力: ${total} / ${max} フレーム`,
    totalFramesExceeded: (max: number): string => `全クリップの合計フレーム数は ${max} を超えられません。`,
    outputFramesLabel: (frames: number, seconds: number): string =>
      `予想出力: ≈${seconds.toFixed(1)}秒（${frames} フレーム）`,
    outputFramesWithTailLabel: (frames: number, seconds: number, tailFrames: number, tailSeconds: number): string =>
      `予想出力: ≈${seconds.toFixed(1)}秒（${frames} フレーム）・うち末尾${tailSeconds.toFixed(1)}秒（${tailFrames} フレーム）は素材`,
    overlapHeading: "つなぎ目のブレンド",
    overlapFramesLabel: "ブレンド幅",
    overlapStrengthLabel: "ブレンド強度",
    clipOverlapLabel: "クリップ間の重なり（フレーム数）",
    framesReadout: (frames: number, seconds: number): string => `${frames}f(≒${seconds.toFixed(2)}s)`,
    chunkedUpsampleLabel: "チャンク化アップサンプル",
    chunkedUpsampleHint:
      "長尺でもGPUメモリを節約するチャンク方式でアップサンプルする。通常はオンのまま推奨。",
    stage2Window: {
      label: "Stage-2（アップスケール工程）のクリップ長",
      optionTemplate: "{frames}f（{engine} {width}×{height}）",
      hint:
        "クリップ長が長いほど継ぎ目が減りますが、1回あたりの負荷が増えます。ラベルの目安解像度を超えるとVRAM溢れで遅くなることがあります。\n\n【解説】LTX 2.3の動画生成は、Stage-1（低解像度で仮動画を生成） → Stage-2（仮動画をアップスケール） → VAEデコードという工程を経ます。連結クリップ生成では、Stage-1ではユーザー指定のクリップ長を繋げて、長い仮動画を生成します。この仮動画は長すぎるため、Stage-2で丸ごとアップスケールできません。そこで、動画冒頭から一定の長さで区切ってアップスケールを行い、後から再連結します。この再連結時の長さを指定するためのドロップダウンリストです。（実時間ではなく、潜在表現でのフレーム数を指定します）",
      overBudgetWarning: "VRAM溢れにより生成が遅くなる可能性があります。",
    },
    sourceInput: {
      heading: "冒頭動画",
      note: "入力された動画の続きを生成します。",
      chooseButton: "動画を選択…",
      changeButton: "変更…",
      uploadingButton: "アップロード中…",
      clearButton: "クリア",
      none: "素材が選択されていません。",
      videoPlaceholderAlt: "元動画",
      sourceReadout: (fileName: string, width: number, height: number): string =>
        width > 0 && height > 0 ? `${fileName}／${width}×${height}` : fileName,
    },
    sourceVideo: {
      contextFramesLabel: "引き継ぎフレーム数",
      contextFramesHint: (frames: number): string => `元動画から ${frames} フレームを引き継ぎます。`,
      contextFramesError: "引き継ぎフレーム数は、先頭クリップの尺より少なくしてください。",
    },
    endSource: {
      heading: "素材（末尾）",
      note: "入力された素材（動画 or 画像）で終わる動画を生成します。",
      chooseButton: "画像または動画を選択…",
      changeButton: "変更…",
      uploadingButton: "アップロード中…",
      clearButton: "素材（末尾）を外す",
      none: "素材（末尾）は未添付です。",
      videoPlaceholderAlt: "素材（末尾）の動画",
      contextFramesHint: (frames: number): string =>
        `生成される動画の末尾 ${frames} フレームが、素材の冒頭で固定されます（動画の長さは変わりません）。`,
      stillImageNote: "末尾8フレームは静止画になります。",
      tooShortNote: "素材（末尾）は9フレーム以上必要です。",
      qualityWarning: (maxFrames: number): string =>
        `クリップが ${maxFrames} フレームを超えると、生成される動画の品質が下がります。`,
      multiClipQualityWarning: "素材（末尾）つきで複数クリップを連結すると、生成結果の品質が低下します。",
      reverseOverlapHint: "複数クリップの素材（末尾）に合わせて、つなぎ目のブレンド幅を1に設定しました。手動で変更できます。",
      lengthUnknownNote: "素材（末尾）の長さを取得できませんでした。添付し直すか、別のファイルを使ってください。",
      audioModeNote: "素材に音声があれば、その音声も末尾に取り込まれます（音声の無い素材・静止画では、音声は独立して生成されます）。",
      strengthLabel: "素材の固定強度",
      strengthHint:
        "1.00で素材のとおりに終わります。下げると素材へのなじみ方がゆるくなります（最終フレームは素材のまま・音声は強度によらず常に素材のままです）。",
      conflictsWithAudio: "素材（末尾）とa2vは併用できません。",
      conflictsWithReference: "素材（末尾）とIC-LoRAは併用できません。",
    },
    sourceAudio: {
      heading: "音声から動画（A2V）",
      note: "音声を1本添付すると、各クリップに担当区間が自動で割り当てられます。V2V（動画の続きの生成）とは併用できません。",
      audioPlaceholderAlt: "音声ファイル",
      chooseButton: "音声ファイルを選ぶ…",
      changeButton: "音声ファイルを変更…",
      uploadingButton: "アップロード中…",
      clearButton: "音声を外す",
      none: "音声ファイルは未添付です。",
      adjustButton: "↔️再生時間の自動調整",
      addedClipFramesLabel: "追加クリップの長さ",
      tooLongError: (maxSeconds: number): string =>
        `音声が長すぎます。Chainedで扱える上限は約${maxSeconds}秒（24クリップ×481フレーム）です。短い音声を使ってください。`,
      conflictsWithSourceVideo: "v2vとa2vは併用できません",
      probeFailed: "音声の長さを取得できませんでした。自動調整は使えません（長さはサーバー側で検査されます）。",
      atMaxClipsNote: (unusedSeconds: string): string =>
        `動画の尺が足りないため、音声の末尾 約${unusedSeconds}秒は使われません。追加クリップの長さを上げるか、音声を短くしてください。`,
      surplusNote: (unusedSeconds: string): string =>
        `動画の尺が足りないため、音声の末尾 約${unusedSeconds}秒は使われません。`,
      fitToast: {
        adjusted: (durationSec: number): string =>
          `音声の長さ（${durationSec.toFixed(2)}秒）に合わせてクリップ構成を調整しました。`,
        alreadyFits: "クリップ構成はすでに音声の長さに合っています。",
        cannotFit:
          "調整できませんでした。音声に対してクリップ構成が長すぎるか、追加クリップの長さが大きすぎます。クリップを減らすか、追加クリップの長さを下げてください。",
        noFlexibleClips:
          "調整できませんでした。すべてのクリップが手動編集済みのため、変更できるカードがありません。クリップを追加してください。",
      },
      h3: {
        distributeButton: "各クリップに割り当て",
        probeFailed:
          "音声の長さを取得できませんでした。割り当てはクリップの長さを変えずに音声だけを入れます（長さはサーバー側で検査されます）。",
        unusedTailNote: (unusedSeconds: string): string =>
          `動画の尺が足りないため、音声の末尾 約${unusedSeconds}秒は使われません。`,
        longTooShortWarning: "音声が短すぎます。『各クリップに割り当て』を押してください。",
        toast: {
          distributed: (durationSec: number): string => `音声（${durationSec.toFixed(2)}秒）を各クリップに割り当てました。`,
          distributedUnknownLength:
            "音声を各クリップに割り当てました（長さが分からないため、クリップの長さは変えていません）。",
          tooShortForChain:
            "音声が短すぎて Chained では使えません（2 クリップ以上が必要です）。短い音声は Single の A2V で生成してください。",
          noFreeSlot: (clipNumbers: readonly number[]): string =>
            `クリップ ${clipNumbers.join("・")} には空きの音声カードが無いため、音声を入れられませんでした。${clipNumbers.length === 1 ? "このクリップ" : "これらのクリップ"}の参照はそのまま送られます。`,
        },
      },
      confirm: {
        title: "クリップを変更しますか？",
        body: (shrunk: readonly { clip: number; from: number; to: number }[], removed: readonly number[]): string => {
          const shrunkText = shrunk.map((s) => `クリップ ${s.clip} を ${s.from} → ${s.to} フレーム`).join("に、");
          const removedText = removed.length > 0 ? `クリップ ${removed.join("・")} を削除します。` : "";
          if (shrunkText === "") return removedText;
          return removedText === "" ? `${shrunkText}に縮めます。` : `${shrunkText}に縮め、${removedText}`;
        },
        confirmLabel: "はい",
        cancelLabel: "いいえ",
      },
    },
    referenceVideo: {
      heading: "参照動画（IC-LoRA）",
      fpsNote:
        "fpsは、参照動画と生成動画で一致させることを推奨。参照動画は（秒数ではなく）フレーム単位で参照されるため。",
      videoPlaceholderAlt: "参照動画",
      chooseButton: "参照動画を選ぶ…",
      changeButton: "参照動画を変更…",
      uploadingButton: "アップロード中…",
      clearButton: "参照動画を外す",
      resolutionLabel: (width: number, height: number): string => `${width}×${height}`,
      controlLoraLabel: "制御LoRA",
      controlLoraNoneOption: "選択してください",
      controlLoraStrengthLabel: "制御LoRAの強さ",
      conditioningAttentionStrengthLabel: "制御強度（conditioning attention strength）",
      referenceVideoStrengthLabel: "参照強度（reference video strength）",
      conflictsWithSourceVideo: "v2v（動画延長）とIC-LoRAは併用できません。",
      probeFailed: "参照動画の解像度を取得できませんでした。",
      shortReferenceNote:
        "参照動画が生成の尺より短い場合、足りない分は参照なしで生成されます。",
      none: "参照動画は未添付です。",
      stage1OverBudgetWarning:
        "長すぎるクリップがあるため、VRAM溢れにより生成速度が低下するリスクがあります。各クリップのフレーム数を短くするか、動画の解像度を下げることを推奨します。",
    },
    generateReasons: {
      clipFramesOffGrid: "各クリップのフレーム数を有効な値にしてください。",
      uploadInFlight: "アップロード完了を待ってください。",
      clipTooShortForOverlap: (n: number): string =>
        `現在のつなぎ目ブレンド設定では、各クリップは${n}フレーム以上が必要です`,
      sourceVideoTooShortForContext:
        "元動画の使用範囲が、引き継ぎフレーム数に対して短すぎます。範囲を長くするか、引き継ぎフレーム数を下げてください。",
      sourceTrimFailed:
        "元動画の範囲切り出しが適用されませんでした。プラグインが古い可能性があります。プラグインを更新するか、ファイルを選び直すと全体を使って実行できます。",
      contextFramesTooLongForWindow: (maxFrames: number): string =>
        `現在のStage-2のクリップ長では、元動画から引き継げるのは最大${maxFrames}フレームです。引き継ぎフレーム数を下げるか、より長いクリップ長を選んでください。`,
      audioConflictsWithSourceVideo: "v2vとa2vは併用できません。元動画か音声のどちらかを外してください。",
      audioNotReady: "音声を添付し直してください（アップロードに失敗しました）。",
      audioTooShort: "音声が短すぎます。動画を短くするか、↔️再生時間の自動調整を押してください。",
      audioTooShortForChain: "短い音声はSingleで生成してください。Chainedには2クリップ以上が必要です。",
      audioTooLong: "音声が長すぎます。短い音声を使ってください。",
      chainLayoutInvalid:
        "このフレームレートではクリップ構成が音声タイムラインと整合しません。↔️再生時間の自動調整を押すか、クリップの長さを変えてください。",
      chainA2vReferencesOff: "音声ファイルが入力済みです。Reference をオンにしてください。",
      chainA2vNotDistributed:
        "音声がクリップに割り当てられていません。『各クリップに割り当て』を押すか、🔁 で音声を外してください。",
      chainA2vAudioTooShort: "音声が短すぎます。『各クリップに割り当て』を押してください。",
      clipA2vAudioTooShort: (clipNumbers: readonly number[]): string =>
        `クリップ ${clipNumbers.join("・")} の音声が短すぎます。音声を長くするかフレーム数を減らしてください。`,
      clipKeyframesInvalid: (clipNumbers: readonly number[]): string =>
        `クリップ ${clipNumbers.join("・")}: 範囲の外にあるか、同じ位置に重なっている画像があります。位置を動かすか、削除してください。`,
      clipA2vAudioMissing: (clipNumbers: readonly number[]): string =>
        `クリップ ${clipNumbers.join("・")}：Audio to video に使う音声を入力してください。`,
      referenceNotReady: "参照動画を添付し直してください（アップロードに失敗しました）。",
      referenceTrimFailed: "参照動画を添付し直してください（範囲の切り出しに失敗しました）。",
      referenceConflictsWithSourceVideo:
        "v2v（動画延長）とIC-LoRAは併用できません。どちらかを外してください。",
      referenceDimensionsOffGrid:
        "参照動画を使う場合、幅と高さはどちらも128の倍数にしてください。",
      depthChainUnsupported: "未実装のIC-LoRAアダプタが選択されています。",
      endSourceUploading: "素材（末尾）のアップロード完了を待ってください。",
      endSourceNotReady: "素材（末尾）を添付し直してください（アップロードに失敗しました）。",
      endSourceTrimFailed: "素材（末尾）を添付し直してください（範囲の切り出しに失敗しました）。",
      endSourceConflictsWithAudio: "素材（末尾）とa2vは併用できません。どちらかを外してください。",
      endSourceConflictsWithReference: "素材（末尾）とIC-LoRAは併用できません。どちらかを外してください。",
      endSourceTooShort: "素材（末尾）は9フレーム以上必要です。長い動画を使ってください。",
      endSourceLengthUnknown:
        "素材（末尾）の長さを取得できませんでした。添付し直すか、別のファイルを使ってください。",
      endSourceNeedsOverlap: "素材（末尾）はのりしろ1では使えません。ブレンド幅を2以上にしてください。",
      endSourceAudioOverlapBudget:
        "このクリップ構成では、素材（末尾）のつなぎ目に必要な音声のりしろが足りません。ブレンド幅を上げてください。",
      clipTooShortForFixedOverlap: (first: number, later: number): string =>
        `1本目は${first}フレーム以上、2本目以降は${later}フレーム以上にしてください。`,
      materialInClosedPanel:
        "このベースモデルでは使えない素材が残っています。外してください。",
    },
    generateButton: "生成",
    generatingButton: "生成中…",
    busyButton: "処理中…",
  },
  batch: {
    heading: "バッチA2V（一括生成）",
    notice:
      "選んだフォルダ内のすべての音声から、1ファイルにつき1本の動画をまとめて生成します。（出力フォルダは音声フォルダの隣に自動作成されます）",
    wavDir: {
      label: "音声フォルダ",
      button: "音声フォルダを選択…",
      none: "音声フォルダが選択されていません。（画像フォルダだけを選ぶと、画像1枚につき1本を作るi2vモードになります）",
    },
    imgDir: {
      label: "画像フォルダ（任意）",
      button: "画像フォルダを選択…",
      none: "画像フォルダが選択されていません — 行ごとの画像は音声フォルダを代わりに使用します。",
    },
    outDir: {
      label: "出力フォルダ",
      button: "出力フォルダを選択…",
      auto: (path: string): string => `自動: ${path}`,
      none: "出力フォルダは未設定です — まず音声フォルダか画像フォルダを選択してください。",
    },
    promptMode: {
      label: "追加プロンプトの扱い",
      add: "プロンプトに追加する",
      replace: "プロンプトを置き換える",
    },
    sharedKeyframes: {
      /** バッチA2VのShared仕様変更（2026-07-18）：画像列が「Shared」の行は、
       * Single画面のKEYFRAMES欄にある1枚目の画像を常に冒頭フレーム（frame 0）
       * として使うようになった。2枚目以降の画像は使われない。 */
      note: "画像列が「Shared」の行には、Single画面のKEYFRAMES欄にある1枚目の画像が冒頭フレーム（フレーム0）として使われます。2枚目以降の画像は使われません。",
      missingWarning:
        "画像列が「Shared」の行がありますが、Single画面のKEYFRAMES欄に画像がまだ設定されていません。Sharedを使うには、そちらに画像を1枚以上追加してください。",
    },
    scanButton: "フォルダをスキャン",
    scanningButton: "スキャン中…",
    scanError: (message: string): string => `スキャンに失敗しました: ${message}`,
    table: {
      queue: "#",
      wav: "音声ファイル",
      duration: "長さ",
      image: "画像",
      prompt: "追加プロンプト",
      stat: "状態",
      output: "出力",
      resetButton: "待機に戻す",
      empty: "行がまだありません — 音声フォルダか画像フォルダを選んでスキャンしてください。",
      i2vRowLabel: "i2vモード",
      promptInputLabel: "追加プロンプト",
      copyCommonPromptButton: "プロンプトを流し込む",
      imageSelectLabel: "行の画像",
    },
    stat: {
      waiting: "待機中",
      generating: "生成中",
      done: "完了",
      failed: "失敗",
      skip: "対象外",
    },
    summary: (done: number, total: number): string => `${done} / ${total} 件完了`,
    currentRow: (wav: string): string => `処理中: ${wav}`,
    startButton: "バッチを開始",
    runningButton: "実行中…",
    stoppingButton: "停止処理中…",
    stopButton: "停止",
    resolutionOffGrid: (multiple: number): string =>
      `幅と高さは${multiple}の倍数にしてください。開始する前に、上の「Single」フォームでサイズを修正してください。`,
    fpsMismatch: "FPSまたはDURATIONがスキャン時と異なります。フレーム数はバッチ開始時に現在の値で自動的に再計算されます。",
    icLoraActiveWarning: "「Single」フォームで参照動画（IC-LoRA）が有効なため、バッチはその128グリッドの解像度を使用します。",
    lockedByOther: BATCH_LOCKED_BY_OTHER_JA,
    jobActive: "サーバーが処理中です（ほかの生成が実行中か、モデルを読み込み中です）。同時に1つしか動かせないため、終わるまで待ってから開始してください。",
    promptEmptyRows: (queues: string): string =>
      `プロンプトが空のまま送信される行があります: ${queues}。上の「Single」フォームのプロンプトか、その行の追加プロンプト欄に入力してください。`,
    unavailableOnBaseModel: "このベースモデルではバッチパネルを使えません。使うには、上のベースモデルを切り替えてください。",
    skipReasons: {
      "wav-only-alpha": "wav形式でないか、長さを読み取れませんでした",
      "over-cap":
        "音声が現在のDURATION上限を超えています。DURATIONを上げる（またはFPSを下げる）→🔁で待機に戻す→開始、の順で再実行できます",
    },
  },
  batchI2vLong: {
    heading: "バッチi2v-long（プロトタイプ）",
    chainSummary: (clips: number, frames: number, seconds: number): string =>
      `クリップ${clips}本 ・ ${frames}フレーム ・ 画像1枚あたり約${Math.round(seconds)}秒`,
    imgDir: {
      label: "画像フォルダ",
      button: "画像フォルダを選択…",
      none: "画像フォルダが選択されていません。",
    },
    outDir: {
      label: "出力フォルダ",
      button: "出力フォルダを選択…",
      auto: (path: string): string => `自動: ${path}`,
      none: "出力フォルダは未設定です — まず画像フォルダを選択してください。",
    },
    promptMode: {
      label: "追加プロンプトの扱い",
      add: "プロンプトに追加する",
      replace: "プロンプトを置き換える",
    },
    scanButton: "フォルダをスキャン",
    scanningButton: "スキャン中…",
    scanError: (message: string): string => `スキャンに失敗しました: ${message}`,
    table: {
      queue: "#",
      image: "画像",
      prompt: "追加プロンプト",
      stat: "状態",
      output: "出力",
      resetButton: "待機に戻す",
      empty: "行がまだありません — 画像フォルダを選んでスキャンしてください。",
      promptInputLabel: "追加プロンプト",
      copyChainPromptButton: "プロンプトを流し込む",
    },
    stat: {
      waiting: "待機中",
      generating: "生成中",
      done: "完了",
      failed: "失敗",
    },
    summary: (done: number, total: number): string => `${done} / ${total} 件完了`,
    currentRow: (image: string): string => `処理中: ${image}`,
    startButton: "バッチを開始",
    runningButton: "実行中…",
    stoppingButton: "停止処理中…",
    stopButton: "停止",
    blockReasons: {
      imgDirMissing: "実行する画像フォルダを選択してください。",
      outDirMissing: "出力フォルダを選択してください。",
      noRows: "先に画像フォルダをスキャンしてください。",
      noRunnableRows: "すべての行が完了しています。もう一度実行するには、行の🔁を押してください。",
      sourceVideoAttached:
        "Chained画面に元動画が設定されています。解除してください — 各画像がそれぞれ連結の先頭になるため、元動画があるとすべての画像が無視されます。",
      sourceAudioAttached:
        "Chained画面に音声が設定されています。外してください — このバッチは画像だけから生成し、音声は送信しません。",
      referenceVideoAttached:
        "IC-LoRAの参照動画を外してください。このバッチは画像だけから生成します。",
      endSourceAttached:
        "素材（末尾）を外してください。このバッチは画像だけから生成し、末尾の素材は送信しません。",
      clipsTooFew: "元動画を使わない場合、Chainedには2クリップ以上が必要です。クリップを追加してください。",
      promptEmpty: "プロンプトを入力してください（メインプロンプトか、行ごとの追加プロンプト欄のどちらかで）。",
      unknownLoraTag: "プロンプトに存在しないLoRA名が含まれています。タグを修正するか削除してください。",
      jobActive: "サーバーが処理中です（他のジョブが実行中か、モデルを読み込み中です）。終わるまで待ってください。",
      lockedByOther: BATCH_LOCKED_BY_OTHER_JA,
    },
    promptRowIssues: {
      empty: (queues: string): string =>
        `プロンプトが空のまま送信される行があります: ${queues}。メインプロンプトか、その行の追加プロンプト欄に入力してください。`,
    },
    notes: {
      seedFixed: "シードが固定されているため、すべての画像が同じシードで生成されます。画像ごとに変えたい場合は、Chained画面のシードを-1にしてください。",
      clipImagesIgnored: "Chained画面のクリップに入れた画像は使われません。各行の画像が冒頭に入ります。",
      concurrency: "バッチは同時に1つしか実行できません。実行中はChained画面の生成ボタンも使えなくなります。",
    },
  },
  batchV2vRefLong: {
    heading: "バッチChained: MiniMax H3",
    videoDir: {
      label: "冒頭素材フォルダ",
      button: "冒頭素材フォルダを選択…",
      none: "冒頭素材のフォルダが指定されていません。",
    },
    joined: "Joined",
    refFolders: {
      heading: (filled: number): string => `参照素材フォルダ（${filled}）`,
      frameTitle: (clipNo: number): string => `クリップ ${clipNo}`,
      frameTotal: (filled: number, max: number): string => `（${filled}/${max}）`,
      pictureCount: (filled: number, max: number): string => `画像フォルダ（${filled}/${max}）`,
      videoCount: (filled: number, max: number): string => `動画フォルダ（${filled}/${max}）`,
      audioCount: (filled: number, max: number): string => `音声フォルダ（${filled}/${max}）`,
      fieldButton: "フォルダを選択…",
      addPicture: "画像フォルダを追加",
      addVideo: "動画フォルダを追加",
      addAudio: "音声フォルダを追加",
      addFrame: "クリップを追加",
      removeFrame: "このクリップの枠を消す",
      clearField: (name: string): string => `${name} のパスを消す`,
      removeField: (name: string): string => `${name} の欄を消す`,
      fillFollowing: "後続クリップにも同じ参照ファイルを入力",
      unusedFrames: (clipNo: number): string => `クリップ ${clipNo} 以降の枠は使われません（行数の決定には入ります）。`,
    },
    outDir: {
      label: "出力フォルダ",
      button: "出力フォルダを選択…",
      auto: (path: string): string => `自動: ${path}`,
      none: "出力フォルダは未設定です（※空欄のままスキャンすると、自動入力されます）",
    },
    scanButton: "フォルダをスキャン",
    scanningButton: (done: number, total: number): string => `スキャン中… ${done}/${total}`,
    scanError: (message: string): string => `スキャンに失敗しました: ${message}`,
    emptyField: (label: string): string => `${label}：対応する形式のファイルがありません。この欄は使われません。`,
    allFieldsEmpty: "どのフォルダにも対応する形式のファイルがありません。",
    table: {
      clipCount: (clips: number): string => `連結クリップ数：${clips}`,
      promptMode: {
        label: "メインプロンプトの扱い：",
        add: "プロンプトに追加する",
        replace: "プロンプトを置き換える",
      },
      queue: "#",
      baseFile: (label: string): string => `${label}のファイル名`,
      sourceLabel: "冒頭素材",
      clipFieldLabel: (clipNo: number, tag: string): string => `クリップ ${clipNo} ${tag}`,
      v2v: "*2V",
      v2vTitle: `🎬＝v2v、動画の続きを生成／${OPENING_IMAGE_ICON}＝i2v、画像から動画を生成`,
      mainPrompt: "メインプロンプトの編集",
      stat: "状態",
      output: "出力",
      mainPromptInputLabel: "メインプロンプトの編集",
      expandRow: "この行のクリップを表示",
      collapseRow: "この行のクリップを隠す",
      copyChainPromptButton: "プロンプトを流し込む",
      resetButton: "待機中に戻す",
      empty: "行がまだありません — フォルダを選んでスキャンしてください。",
    },
    summary: (done: number, total: number): string => `${done} / ${total} 件完了`,
    currentRow: (name: string): string => `処理中: ${name}`,
    clipCard: {
      title: (clipNo: number): string => `クリップ ${clipNo}`,
      promptMode: {
        label: "個別プロンプト：",
        add: "追加",
        replace: "置換",
      },
      promptInputLabel: "個別プロンプト",
      referenceButton: (filled: number, max: number): string => `Reference ${filled}/${max}`,
    },
    stat: {
      waiting: "待機中",
      generating: "生成中",
      done: "完了",
      failed: "失敗",
      skip: "Skip",
    },
    ignoredClips: (clipNos: readonly number[]): string =>
      `クリップ ${clipNos.join("、")} に使われない参照ファイルがあります。`,
    rowBlockReasons: {
      noSourceSingleClip: "2つ以上のクリップが必要です（v2vを除く）。",
      sourceTooShort: (frames: number): string => `冒頭動画が ${frames} フレームに足りません。`,
      clip0TooShort: (minFrames: number): string => `冒頭動画があるとき、クリップ 1 は ${minFrames} フレーム以上要ります。`,
      fileTooLarge: (name: string, limitMb: number): string => `${name} が上限の ${limitMb} MB を超えています。`,
      noMaterial: "この行には素材がありません（冒頭素材も参照も割り振られていません）。",
    },
    blockReasons: {
      notScanned: "先にフォルダをスキャンしてください。",
      scanStale: "スキャンの後でフォルダの指定が変わりました。もう一度スキャンしてください。",
      outDirMissing: "出力フォルダを指定してください。",
      noRunnableRows: "実行できる行がありません。🚫 の行は飛ばします。終わった行は 🔁 で待機中に戻せます。",
      fl2vaLoaded:
        "Ref2VA モデルまたは Hybrid モデルをロードしてください。現在ロードされているFL2VA モデルでは、Referenceは使えません。",
      sourceAudioAttached: "Chained画面に音声が設定されています。このバッチでは使わないので外してください。",
      promptEmpty: "プロンプトを入力してください（メインプロンプトか、行ごとのメインプロンプトの編集欄のどちらかで）。",
      unknownLoraTag: "プロンプトに存在しないLoRA名が含まれています。タグを修正するか削除してください。",
      jobActive: "サーバーが処理中です（他のジョブが実行中か、モデルを読み込み中です）。終わるまで待ってください。",
      lockedByOther: BATCH_LOCKED_BY_OTHER_JA,
    },
    promptRowIssues: {
      empty: (rowNos: readonly number[]): string =>
        `プロンプトが空のまま送信される行があります: ${rowNos.join("、")}。メインプロンプトか、その行のメインプロンプトの編集欄に入力してください。`,
    },
    joinFailed: (message: string): string => `Join に失敗しました: ${message}`,
    startButton: "バッチを開始",
    runningButton: "実行中…",
    stoppingButton: "停止処理中…",
    stopButton: "停止",
    notes: {
      seedFixed: "シードが固定されているため、すべての行が同じシードで生成されます。行ごとに変えたい場合は、Chained画面のシードを-1にしてください。",
      concurrency: "バッチは同時に1つしか実行できません。実行中はChained画面の生成ボタンも使えなくなります。",
    },
  },
  inventory: {
    heading: "LoRA",
    reload: "🔁リロード",
    reloading: "再読み込み中…",
    reloadToast: (total: number, styles: number, controls: number): string =>
      `LoRAを再読み込みしました: 合計 ${total} 件（画風 ${styles} 件、制御 ${controls} 件）。`,
    emptyLoras: (dir: string): string => `LoRAが見つかりません。${dir} にファイルを置いてから再読み込みしてください。`,
    unsupportedBadge: "非対応",
    loadError: "LoRA一覧を取得できませんでした。",
    loadingLoras: "LoRAを読み込み中…",
    addedToast: (name: string): string => `プロンプトに <lora:${name}:1.0> を追加しました。`,
    historyHeading: "履歴",
    historyNote: "ジョブ履歴はサーバー上のメモリに保持されており、再起動で消去されます。",
    historyEmpty: "完成したジョブはまだありません。",
    noPromptPlaceholder: "（プロンプトなし）",
  },
  jobs: {
    heading: "ジョブ",
    empty: "ジョブはまだありません — 生成されたクリップはここに表示されます。",
    status: {
      queued: "待機中",
      running: "生成中",
      completed: "完了",
      failed: "失敗",
      cancelled: "キャンセル済み",
    },
    preview: "プレビュー",
    closePreview: "プレビューを閉じる",
    seedRandom: "ランダム",
    insert: "挿入",
    downloading: "ダウンロード中…",
    inserting: "挿入中…",
    inserted: "挿入済み",
    cancel: "キャンセル",
    cancelling: "キャンセル中…",
    delete: "削除",
    deleting: "削除中…",
    toastCompleted: (jobId: string): string => `ジョブ ${jobId.slice(0, 8)} が完了しました。`,
    toastFailed: (jobId: string): string => `ジョブ ${jobId.slice(0, 8)} が失敗しました。`,
    toastCancelled: (jobId: string): string => `ジョブ ${jobId.slice(0, 8)} はキャンセルされました。`,
    clipBadge: (clip: number, count: number): string => `クリップ ${clip}/${count}`,
    join: "元動画とつなぐ",
    crossfadeLabel: "音声クロスフェード",
    crossfadeOption: (ms: number): string => `${ms} ミリ秒`,
    trimLengthLabel: "元動画の残し幅",
    trimLengthOption: (frames: string, sec: string): string => `${frames}フレーム（≒${sec}秒）`,
    joining: "結合中…",
    joinRetry: "結合をやり直す",
    unjoin: "元に戻す (Unjoin)",
    joinSourceFpsNote: (sourceFps: string, videoFps: string): string =>
      `元動画のfps（${sourceFps}）が生成動画（${videoFps}）と一致しなかったため、結合時に変換しました。`,
    joinNormalizedNote: "生成動画の形式に合わせて元動画を再変換しました。",
    joinProjectFpsAdvice: (projectFps: string, videoFps: string): string =>
      `プロジェクトと生成動画のfpsは揃えることを推奨します（project ${projectFps} / video ${videoFps}）。`,
    insertJoined: "結合済み動画を挿入",
    genericFailure: "生成に失敗しました。",
    alpha: {
      cut: "背景透過動画（ProRes 4444）を作る",
      bucket: "選んだ色で背景を塗りつぶした動画を作る（クロマキー用）",
      colorLabel: "色",
      download: "背景透過動画（MOV）をダウンロード",
      reset: "マットの表示に戻す",
      busy: "作成中…",
      downloadHint: "背景透過動画（MOV）は💾でダウンロードできます。",
      thresholdsChanged: "マスクの閾値設定が変更されました。",
      transparentThreshold: "透過の閾値",
      transparentThresholdTitle: "この値以下は完全に透明",
      opaqueThreshold: "不透過の閾値",
      opaqueThresholdTitle: "この値以上は完全に不透明",
    },
  },
  menuInsert: {
    notProvisional: "Nz-Videomniの予約オブジェクトを右クリックしてください。",
    jobNotFound: "この予約オブジェクトに対応するジョブが見つかりませんでした。",
    inserted: "生成結果を挿入しました。",
    insertFailed: "生成結果の挿入に失敗しました。",
    notReady: "このジョブはまだ生成中です。完了してからもう一度お試しください。",
    jobFailed: "このジョブは正常に完了していないため、挿入できる結果がありません。",
    noCompleted: "挿入できる完了済みの生成結果がまだありません。",
    insertedLatest: "最新の生成結果を挿入しました。",
    insertLatestFailed: "最新の生成結果の挿入に失敗しました。",
    noCursor: "挿入位置を特定できませんでした。",
  },
  single: {
    heading: "Single",
    configFallbackWarning:
      "サーバーからプリセット・上限値を取得できませんでした — 内蔵の既定値を使用しています。実際のサーバーと値が異なる場合があります。",
    loadingConfig: "設定を読み込み中…",
    loraUnsupportedNotice: "LoRAが非対応の形式です。効果がない可能性があります。",
    spillWarning: "これを超えると生成速度が2〜4倍遅くなります。",
    // 賢い快適上限マーカー（2026-08-18）: マーカー自体が賢い解像度別上限
    // （`useGenerationForm` の `isComfortMarkerSmart`）のときは上の
    // `spillWarning` の代わりにこちらを出す——「2〜4倍」はLTX 2.3の既定構成の
    // 実測であり、賢い線を引ける構成（LTX 2.5は加速設定によらず・LTX 2.3は4bit／Q6_Kなら加速全オン、8bitなら加速設定によらず
    // ——`shell/comfortTable.ts` の `resolveComfortRow` 参照）では成り立たないため。
    // キー名に `Smart` を付けたのは、別機能の既存キー2つと混同しないため:
    // `single.size.comfortMarkerTitle`（Chained画面の解像度スライダー用ガイドの
    // ツールチップ、全く別機能）と `edit.comfortWarning`（Outpaintingの別軸トークン
    // 予算の警告——`shell/outpaintBudget.ts` の `resolveOutpaintComfortBudget`
    // 参照）。
    comfortWarningSmart: "VRAM溢れにより生成が遅くなる可能性があります。",
    // 台帳 §1-119: マーカーが MiniMax H3 の行数の線（`useGenerationForm` の
    // `isComfortMarkerRowsLine`。選択は `GenerationForm`。Chained の各クリップは
    // `ClipCard`）のときは上の2つの代わりにこちらを出す——H3 の快適上限の境界は遅延ではなく生成の失敗
    // （VRAM 不足）であるため（バックエンドの `Docs/COMFORT_LIMIT_TABLE.md` §17・§18）。
    comfortWarningOutOfMemory: "VRAM不足で生成に失敗する可能性があります。",
    size: {
      label: "サイズ",
      width: "幅",
      height: "高さ",
      getFromAviUtl2: "AviUtl2からサイズを取得",
      gettingFromAviUtl2: "取得中…",
      comfortMarkerTitle: (px: number): string =>
        `Stage-2（アップスケール工程）の快適上限の目安：${px}px。16:9に近い形で釣り合う推奨点です。もう一方の値を下げれば、この線より上でも快適な範囲に収まることがあります。参照動画を使うときのStage-1側の負荷は含みません。`,
      limitMarkerTitle: (px: number): string =>
        `もう一方の現在値のままで、この項目が快適な範囲に収まる上限：${px}px。`,
    },
    crop: {
      label: "出力をクロップ",
      hint: "生成後の映像を指定サイズにクロップします（※32以上、生成サイズ以下）",
      width: "クロップ幅",
      height: "クロップ高さ",
    },
    duration: {
      label: "尺",
      fps: "フレームレート（fps）",
      fpsFixedTooltip: (fps: number): string => `選択中のベースモデルは常に${fps}fpsで生成します。`,
    },
    seed: {
      label: "シード",
      hint: "-1 = ランダム",
      randomTooltip: "シードをランダムにする（-1）",
      reuseTooltip: "直近のジョブのシードを再利用",
    },
    presets: {
      label: "プリセット",
      placeholder: "プリセットを選択…",
      orientation: {
        landscape: "横長",
        square: "正方形",
        portrait: "縦長",
      },
    },
    cfgScale: {
      label: "CFGスケール",
    },
    reservedNote: "選択中のベースモデルはCFGを使いません（将来の使用のために予約されています）",
    sampling: {
      steps: "ステップ数",
      shiftVideo: "Shift（映像）",
      shiftAudio: "Shift（音声）",
      fixedTooltip: "Settings の pi-H3 が有効のため固定",
    },
    unavailableOnBaseModel: {
      sourceAudio:
        "選択中のベースモデルでは、音声から動画を作る機能（A2V）は使えません。音声を付けるには、上のベースモデルを切り替えてください。",
    },
    keyframes: {
      label: "キーフレーム（I2V）",
      count: (count: number, max: number): string => `${count} / ${max}`,
      captureButton: "現在のフレームを取り込む",
      chooseFileButton: "画像ファイルを選択…",
      maxReached: (max: number): string => `キーフレームは最大 ${max} 枚までです。`,
      frameIdxLabel: "フレーム",
      strengthLabel: "強さ",
      removeButton: "削除",
      uploading: "アップロード中…",
      modeT2V: "T2V",
      modeI2V: (count: number): string => `I2V（キーフレーム${count}枚）`,
      modeA2V: "A2V",
      modeICLora: "IC-LoRA",
      timelineLabel: "キーフレームのタイムライン",
      pinAriaLabel: (index: number): string => `キーフレーム${index}`,
      pinValueText: (frame: number, seconds: string): string => `${frame}f / ${seconds}s`,
      intervalLabel: (frames: number, seconds: string): string => `${frames}f / ${seconds}s`,
      /** Keyframe card polish (2026-07-18): 位置0のキーフレームカードに出す
       * バッジ。LTX 2.3のエンジンは位置0だけ特別扱いで、位置0はlatent置換に
       * より開始フレームが完全固定（ピクセル一致）になる一方、位置1以降は
       * あくまで誘導（完全一致は保証されない）という挙動差がある。このバッジ
       * はその差をユーザーに伝えるためのもの。 */
      startFrameFixedBadge: "開始フレーム（固定）",
      addKeyframeButton: (count: number, max: number): string => `キーフレームを追加（ ${count} / ${max} ）`,
      addNoRoomHint: "最後のキーフレームより後ろに空きがありません。ピンを動かすか削除すると追加できます。",
      emptyCardHint:
        "画像が未設定です。ここに画像をドロップするか、右上のボタンで選んでください。未設定のまま生成すると、このキーフレームは送信されません。",
      willLandAt: (frame: number): string => `位置 ${frame} に配置されます`,
      outOfRangeGenerateHint: "現在の尺の範囲外にあるキーフレームがあります。位置を調整するか削除すると生成できます。",
      shrinkModal: {
        title: "尺を短くしますか？",
        body: (numFrames: number, count: number): string =>
          `尺を ${numFrames} フレームに縮めると、範囲外になるキーフレーム ${count} 枚が削除されます。`,
        prefillTitle: "フレーム数を自動調整しますか？",
        prefillBody: (numFrames: number, count: number): string =>
          `右クリックの自動設定で、フレーム数を ${numFrames} フレームに調整します。範囲外になるキーフレーム ${count} 枚が削除されます。`,
        applyButton: "適用",
        cancelButton: "キャンセル",
      },
    },
    referenceVideo: {
      heading: "参照動画（IC-LoRA）",
      icLoraNote: "IC-LoRAは /generate 専用です。参照動画を選択してください。",
      controlAdapterAspectHint:
        "参照動画は出力解像度へ単純にリサイズされるため、アスペクト比が異なると映像が歪みます（特にDepth controlで目立ちます）。",
      controlAdapterDepthHint:
        "Depth control（深度制御）: 公式推奨は制御強度（conditioning attention strength）=0.6です。制御LoRAの強さは1.0のままにしてください——下げると参照が滲み込みます（この2つは別のつまみです）。",
      controlAdapterDeblurHint:
        "Deblur（ぼけ除去）: プロンプトは2段構成で書きます。例（公式モデルカードより）: 「Reference shows <場面の説明>, heavily out of focus with soft defocused blur and no fine detail. Edited shows the same scene in sharp focus with crisp detail and clean edges. DEBLUR <場面の説明>. Subject identity, framing, and background geometry are identical to the reference; only focus and sharpness differ between reference and edited.」対象はデフォーカスぼけ（ピンぼけ）のみで、モーションブラーには効きません。参照動画は縮小せずに条件付けに使われます。",
      videoPlaceholderAlt: "参照動画",
      chooseButton: "参照動画を選択…",
      changeButton: "参照動画を変更…",
      uploadingButton: "アップロード中…",
      clearButton: "クリア",
      removeIcLoraButton: "IC-LoRAを解除（参照動画と制御LoRAをクリア）",
      none: "参照動画が選択されていません。",
      lorasRequiredWarning: "CONTROL LORAを選択してください",
      conditioningAttentionStrengthLabel: "制御強度（conditioning attention strength）",
      referenceVideoStrengthLabel: "参照強度（reference video strength）",
      controlLoraLabel: "制御LoRA",
      controlLoraNoneOption: "なし",
      controlLoraStrengthLabel: "制御LoRAの強さ",
      referenceVideoRequiredWarning: "この制御LoRAには参照動画が必要です。上で選択してください。",
      controlLoraMigratedToast: (name: string): string =>
        `<lora:${name}:...> タグを上の制御LoRAパネルへ移動しました。`,
      controlLoraMigratedMultiple: (name: string): string =>
        `複数の制御LoRAタグが見つかったため、${name} のみを上のパネルに残し、残りは削除しました。`,
      blockedByAudioNote: "参照動画と音声の両方が入力されています。IC-LoRAで制御されたa2vが生成されます。",
      icLoraSpillWarning: (genSec: string, refSec: string): string =>
        `生成する尺（${genSec}秒）が参照動画（${refSec}秒）よりも長いため、動画後半はIC-LoRA制御なしで生成されます。`,
    },
    sourceAudio: {
      heading: "音声から動画（A2V）",
      note: "音声ファイルを添付すると、その音声に合わせた動画を生成します。単一のdistilledクリップを使用し、幅・高さやキーフレーム画像は通常どおり適用されます。",
      audioPlaceholderAlt: "音声ファイル",
      chooseButton: "音声ファイルを選ぶ…",
      uploadingButton: "アップロード中…",
      changeButton: "音声ファイルを変更…",
      clearButton: "音声を外す",
      none: "音声ファイルは未添付です。",
      singleClipNote: "長い音声はChainedのlong a2vが使えます。",
      strengthLabel: "強さ",
      strengthHint:
        "既定は 0.5 です。1.0 で音声をそのまま正確に固定します。下げると音声への忠実性が下がり、モデルの解釈が入ります。0.0 は音声を使わないのと同じです。1.0 未満では出力の音声もモデルが作り直したものになります。",
      framesAdjustedToast: (frames: number, durationSec: number): string =>
        `音声の長さ（${durationSec.toFixed(2)}秒）に合わせて尺を${frames}フレームに調整しました。`,
      tooShortWarning: (requiredSeconds: number): string =>
        `音声ファイルが現在の尺に対して短すぎます。少なくとも${requiredSeconds.toFixed(2)}秒の音声が必要です。`,
      exclusiveWithReferenceNote: "参照動画と音声の両方が入力されています。IC-LoRAで制御されたa2vが生成されます。",
    },
    reference: {
      heading: "Reference",
      onBadge: "【🔴ON】",
      enableLabel: "Enable",
      rowTitle: { picture: "Pictures", video: "Videos", audio: "Audios" },
      pictureAlt: "参照画像",
      videoAlt: "参照動画",
      audioAlt: "参照音声",
      uploading: "アップロード中…",
      emptySlot: "—",
      clearButton: "このカードを空にする",
      chooseButton: "ファイルを選ぶ…",
      changeButton: "ファイルを変更…",
      tagButton: "このタグをプロンプトに追記",
      audioToVideoLabel: "Audio to video",
      truncatedWarning: (usedSeconds: number): string =>
        `冒頭${usedSeconds.toFixed(1)}秒だけ参照されます。`,
      tooShortWarning: (minSeconds: number): string =>
        `${minSeconds}秒未満です（推奨は${minSeconds}秒以上）。`,
      durationUnknownWarning: "長さを測れません。",
      trimFailedWarning: "指定範囲を切り出せませんでした。動画全体が入っています。",
      notices: {
        fl2vaLoaded:
          "FL2VA モデルがロードされています。参照資料は無視されます。Ref2VA モデルまたは Hybrid モデルをロードしてください。",
        ref2vaLoaded:
          "Ref2VA モデルがロードされています。参照資料を使わない場合、FL2VA モデルまたは Hybrid モデルのほうが高精度です。",
        noReferences: "参照ファイルがありません。",
      },
    },
    generateReasons: {
      promptEmpty: "メインプロンプトを入力してください。",
      dimensionsOffGrid: "幅と高さを有効な値にしてください。",
      numFramesOffGrid: "フレーム数を有効な値にしてください。",
      audioTooShort: "音声が短すぎます。音声を長くするかフレーム数を減らしてください。",
      referenceNeedsLoras: "制御LoRAを選んでください。",
      attachReferenceVideo: "参照動画を設定してください。",
      cropInvalid: "クロップサイズが生成サイズよりも大きいか、もしくは空欄です。",
      keyframeUploading: "キーフレームのアップロード完了を待ってください。",
      audioUploading: "音声のアップロード完了を待ってください。",
      referenceUploading: "参照動画のアップロード完了を待ってください。",
      referenceCardUploading: "参照ファイルのアップロード完了を待ってください。",
      referenceA2vAudioMissing: "Audio to video に使う音声を入力してください。",
      nagNegativeEmpty: "ネガティブプロンプトを入力するか、「non-CFG Negative」をオフにしてください。",
      referenceTrimFailed:
        "参照動画の範囲切り出しが適用されませんでした。プラグインが古い可能性があります。プラグインを更新するか、ファイルを選び直すと全体を使って実行できます。",
    },
    generateButton: "生成",
    generatingButton: "生成中…",
    busyButton: "処理中…",
  },
  toolbox: {
    tracking: {
      heading: "物体追尾",
      intro:
        "タイムラインに配置した部分フィルタを右クリックして、「🎯 部分フィルタ → 🎯 物体追尾」を選んでください。Toolboxタブの「🎯 追尾を開始」からも始められます。（※部分フィルタの配置方法：タイムラインを右クリック → メディアオブジェクトを追加 → 画面効果 → 部分フィルタ）",
      model: {
        label: "モデル",
        uetrack: "UETrack",
        other: "Other",
      },
      searchFactor: {
        label: "探索範囲の広さ",
        hint: "広いほど速い動きの追従性が上がるが、処理時間も増える。",
      },
      lostThreshold: {
        label: "見失いのしきい値",
        hint: "追跡中のフィルタ内に描かれたものが追跡開始時から変化しすぎると「見失い」として扱う。その閾値。",
      },
      lostBehavior: {
        label: "見失ったときの扱い",
        hold: "直前の位置で止める",
        continueOn: "そのまま追い続ける",
      },
      smoothing: {
        label: "動きの滑らかさ",
        hint: "0なら追跡AIが返した枠をそのまま使います。上げるほど、前のフレームの枠に引きずられて滑らかになります。",
      },
      followSize: {
        label: "枠の大きさも追従させる",
      },
      keyframeStride: {
        label: "中間点を打つ間隔",
        hint: "先頭と末尾は、この設定にかかわらず必ず打ちます。",
      },
      progressHeading: "進捗",
      progressIdle: "追尾は動いていません。",
      progressFrames: (index: number, total: number): string => `${index} / ${total} フレーム`,
      progressFps: (fps: number): string => `${fps.toFixed(1)} fps`,
      progressFpsUnknown: "—",
      start: "🎯 追尾を開始",
      startNoSelection:
        "部分フィルタを選択してください。（※部分フィルタがまだ無い場合：右クリック → メディアオブジェクトを追加 → 画面効果 → 部分フィルタ）",
      startWrongKind:
        "不適切な種類のオブジェクトが選択されています。部分フィルタを選択してください。（※部分フィルタがまだ無い場合：右クリック → メディアオブジェクトを追加 → 画面効果 → 部分フィルタ）",
      stop: "🚫停止",
      lostHeading: "見失い区間",
      lostNone: "見失いなし",
      lostRange: (start: number, end: number): string => `${start}–${end}`,
      resultDone: (frames: number, keyframes: number, seconds: number): string =>
        `${frames}フレームを追尾し、中間点を${keyframes}個打ちました（${seconds.toFixed(1)}秒）。`,
      resultCancelled: (frames: number, keyframes: number, seconds: number): string =>
        `停止しました。${frames}フレームまでを追尾し、中間点を${keyframes}個打ちました（${seconds.toFixed(1)}秒）。`,
      errorHeading: "追尾に失敗しました",
      errors: {
        TRACK_BUSY: "すでに別の追尾が動いています。終わるのを待つか、先に停止してください。",
        TRACK_SEED_INVALID: "選択されているオブジェクトが部分フィルタではないため、枠を読み取れませんでした。",
        TRACK_WRITEBACK_FAILED: "追尾は終わりましたが、中間点をオブジェクトに書き込めませんでした。",
        TRACK_FAILED: "追尾が途中で止まりました。",
        TRACK_UNAVAILABLE: "追尾の仕組みが使えない状態です（未導入か、ワーカーの起動失敗）。バックエンドのフォルダで install-UETrack.bat を実行し、サーバーを再起動してください。",
        TRACK_SESSION_NOT_FOUND: "追尾のセッションが見つかりません。",
        TRACK_FRAME_INVALID: "送信したフレームの形式が不正です。",
        BAD_REQUEST: "追尾の設定が受け付けられませんでした。",
        NO_EDIT_HANDLE: "AviUtl2のプロジェクトが開かれていません。",
        BACKEND_UNREACHABLE: "サーバーに接続できませんでした。",
      },
      unavailableHeading: "物体追尾を使えません",
      unavailableNotInstalled: "バックエンドのフォルダで install-UETrack.bat を実行し、サーバーを再起動してください。",
      unavailableWorkerFailed: "追尾のワーカーが起動できませんでした。logs/utils_worker_<日時>.log（日時はサーバーを起動した日時）を確認してください。",
    },
    subTabs: {
      ariaLabel: "Toolboxの道具",
      tracking: "Tracking",
      mp4info: "mp4 info",
      prompts: "Prompts",
    },
    prompts: {
      heading: "Dynamic prompts",
      toggleAriaLabel: "Dynamic prompts",
      off: "Off",
      on: "On",
      linkSeedLabel: "シード連動",
      linkSeedHint:
        "オンにすると同じシードで同じ展開結果を再現します。オフのときはシード固定でも生成ごとに別の展開になります。",
      writeTemplateLabel: "メタデータに元のプロンプトも記録",
      writeTemplateHint:
        "展開後のプロンプトとあわせて、展開前のテンプレートも metadata.json と mp4 メタデータに記録します。",
      guideHeading: "ワイルドカードと基本記法",
      wildcardsNote:
        "バックエンド直下の wildcards/ フォルダに .txt / .yaml ファイルを配置します（サブフォルダ対応・保存するだけでリロード不要で即反映されます）。",
      syntaxNote:
        "基本記法: {a|b|c} 選択、{2::red|0.5::blue} 重み、{2$$ and $$a|b|c} 複数選択、__name__ / __folder/name__ ワイルドカード、# コメント、\\{ \\} \\| \\\\ \\# \\_ エスケープ。",
      tokenCounterNote:
        "※プロンプト欄のトークン数は展開前の文字を基準にカウントされます（ワイルドカードや選択肢を展開した後のトークン数とは異なります）。",
    },
    mp4info: {
      heading: "mp4 info",
      dropHint: "mp4をここへドラッグ＆ドロップしてください。メタデータに書き込まれた生成条件を表示します。",
      pickButton: "📂動画を選択…",
      fileLabel: "ファイル",
      resultLabel: "メタデータ（生成条件）",
      idle: "ファイルが選ばれていません。",
      loading: "読み取り中…",
      notFound: "生成条件のメタデータが見つかりませんでした。",
      error: (message: string): string => `このファイルを読めませんでした: ${message}`,
      errorNotFound: "サーバー上にそのファイルが見つかりませんでした。",
      errorUnreadable: "この動画ファイルを読めませんでした。",
      loadInto: { single: "Single へ流し込む", chained: "Chained へ流し込む" },
      loadProblem: {
        unreadable: "この記録は流し込める形ではありません。",
        edit: "Edit タブで作った動画の条件は流し込めません。",
        checking: "ベースモデルを確認しています。",
        baseModelNotRecorded: "この動画にはベースモデルが記録されていないので、流し込めません。",
        differentBaseModel: (name: string): string =>
          `この動画のベースモデルは ${name} です。流し込むには、ヘッダーでベースモデルを切り替えてください。`,
      },
    },
  },
  notes: {
    insertedOnFrontmostLayer: (layerNumber: number): string =>
      `カーソル位置に既存オブジェクトがあったため、最前面のレイヤー${layerNumber}に挿入しました。`,
    kindName: (kind: MaterialKind): string => {
      switch (kind) {
        case "video":
          return "動画";
        case "image":
          return "画像";
        case "audio":
          return "音声";
        case "text":
          return "テキスト";
        case "partialFilter":
          return "部分フィルタ";
      }
    },
    multipleSelection: "対象のオブジェクトを1つだけ選んでください。",
    unsupportedType: "対応していない種類のオブジェクトです。",
    typeMismatch: (selected: string, required: string): string =>
      `選択されているのは${selected}です。この操作には${required}が必要です。`,
    typeMismatchAny: (selected: string, required: readonly string[]): string =>
      `選択されているのは${selected}です。この操作には${required.join("か")}が必要です。`,
    videoTooShort: (requiredSeconds: number): string =>
      `この動画は短すぎます。約${Math.ceil(requiredSeconds)}秒以上の動画が必要です。`,
    rangeNotSelected:
      "先にタイムライン上で撮り直したい範囲を選択してから、もう一度実行してください。",
    rangeTooShort: (requiredFrames: number): string =>
      `選択された範囲が短すぎます。${requiredFrames}フレーム以上を選択してください。`,
    alphaGenNotOneToOne: "再生速度100％・中間点なし・ループなしの動画のみに対応しています",
    reservationBusy:
      "前の生成が完了するまで、新しい生成予約はできません。完了後にもう一度お試しください。",
    modeUnsupportedByBaseModel:
      "この操作は選択中のベースモデルでは実行できません。上のベースモデルを切り替えてから、もう一度お試しください。",
    loadedFromRightClick: (fileName: string): string => `右クリックから読み込みました: ${fileName}`,
    recipeLoaded: (rest: readonly string[]): string => ["生成条件を読み込みました。", ...rest].join(""),
    recipeMaterials: ({ images, videos, audios }: { images: number; videos: number; audios: number }): string => {
      const counts = [
        ...(images > 0 ? [`画像 ${images}`] : []),
        ...(videos > 0 ? [`動画 ${videos}`] : []),
        ...(audios > 0 ? [`音声 ${audios}`] : []),
      ];
      return `この動画は素材を使っています（${counts.join("・")}）。入れ直してください。`;
    },
    recipeLorasMissing: (names: readonly string[]): string => `手元に無い LoRA があります（${names.join("、")}）。`,
    recipeControlLorasLeftOut: (names: readonly string[]): string =>
      `コントロール用 LoRA は 1 つだけ入れました（入れなかった LoRA: ${names.join("、")}）。`,
    recipeSettingsUnavailable: (settings: readonly string[]): string =>
      `この環境では使えない設定があります（${settings.join("、")}）。`,
    sourceFileMissing: "素材ファイルが見つかりません（移動または削除された可能性があります）。",
    capturedFrameToKeyframe: "現在フレームをキーフレームに取り込みました。",
    captureFrameFailed: "現在フレームの取り込みに失敗しました。",
    extractingObjectAudio: "選択したオブジェクトの音声を抽出しています…（リボンの範囲だけ）",
    loadedObjectAudio: "オブジェクトの音声を読み込みました。",
    audioExtractSilent:
      "選択範囲の音声が無音のため抽出できませんでした（ミュートやレイヤー無効化を確認してください）。",
    audioExtractTimeout: "音声の抽出に時間がかかりすぎたため中断しました。",
    audioExtractFailed: "音声の抽出に失敗しました。",
    promptTextEmpty: "テキストが空です。",
    appendedToPrompt: (head: string, truncated: boolean): string =>
      `プロンプトに追記しました: ${head}${truncated ? "…" : ""}`,
    keyframeLimitReached: "キーフレームの上限に達しました。",
    referenceSlotsFull: (kindLabel: string): string =>
      `Reference の ${kindLabel} のカードが満杯です。🔁 でカードを空けてから、もう一度お試しください。`,
    appendedImageToKeyframe: (fileName: string): string =>
      `画像をキーフレームに追記しました: ${fileName}`,
    addedToClip: (
      what: "image" | "reference" | "text",
      clipNumber: number,
      detail: string,
      grownTo: number | null,
    ): string => {
      const done = {
        image: "に画像を追加しました",
        reference: "の参照に追加しました",
        text: "の個別プロンプトに追記しました",
      }[what];
      return `${grownTo === null ? "" : `クリップを ${grownTo} 本に増やし、`}クリップ ${clipNumber} ${done}: ${detail}`;
    },
    trackingUnavailable:
      "このサーバーでは物体追尾を使えません。バックエンドのフォルダで install-UETrack.bat を実行し、サーバーを再起動してから、もう一度お試しください。",
    trackingBusy: "追尾が進行中です。🚫停止で止めてからやり直してください。",
  },
  /** タイムラインの仮オブジェクトに焼き込む文言は、UI言語設定に関わらず常に英語
   * （ASCII）で固定する（オーナー決定 2026-07-19）。AviUtl2の既定フォントには絵文字
   * グリフが無く ⏳✅❌ が豆腐になるため、フォント・環境に依存しないASCII英語へ統一
   * した。したがって ja でも en とまったく同じ英文を用いる（パネルのノート欄
   * `notes.*` は従来どおり日本語のまま）。個々のキーの意図は `en.provisional`
   * のコメントを参照。 */
  provisional: {
    reservedPrefix: "AI video will be ",
    reservedBody: "placed here",
    generatingPrefix: "Generating: ",
    done: "Done",
    failed: (reason: string): string => `Failed: ${reason}`,
    failedGeneric: "unknown error",
    cancelled: "canceled",
  },
  prefill: {
    fpsSnappedToast: (from: string, to: number): string =>
      `フレームレート ${from} を ${to} fps に丸めました。生成は整数のフレームレートでのみ動きます。`,
  },
  dialogs: {
    chainDiscard: {
      title: "Chainedの編集内容を破棄しますか？",
      body: "Chained画面の編集中の内容を破棄して読み込みますか？",
      confirmButton: "OK",
      cancelButton: "キャンセル",
    },
    recipeOverwrite: {
      title: "入力中の内容を上書きしますか？",
      body: "入力中の内容と素材を破棄して、この動画の生成条件を読み込みます。",
      confirmButton: "OK",
      cancelButton: "キャンセル",
    },
    recipeSettings: {
      title: "Settings を変更しますか？",
      intro: "この動画は、今と違う設定で作られています。",
      change: (label: string, from: string, to: string): string => `${label}: ${from} → ${to}`,
      outro: "「いいえ」でも、Settings 以外は流し込みます。",
      confirmButton: "はい",
      cancelButton: "いいえ",
    },
  },
  common: {
    loadingPreview: "プレビューを読み込み中…",
    dismissNotification: "通知を閉じる",
    modeAriaLabel: "モード",
    loraTagsAriaLabel: "LoRAタグ",
    decreaseStrength: (name: string): string => `${name} の強さを下げる`,
    increaseStrength: (name: string): string => `${name} の強さを上げる`,
    removeLora: (name: string): string => `${name} を削除`,
    muteLoraAudio: (name: string): string => `${name} の音声をミュート`,
    unmuteLoraAudio: (name: string): string => `${name} の音声のミュートを解除`,
  },
  dnd: {
    unsupportedVideo: "対応していないファイル形式です。動画（.mp4, .mov, .webm, .mkv）を選択してください。",
    unsupportedAudio:
      "対応していないファイル形式です。音声ファイル（.wav, .mp3, .m4a, .aac, .flac, .ogg）か動画ファイル（.mp4, .mov, .webm, .mkv。音声だけを使います）を選択してください。",
    unsupportedSource:
      "対応していないファイル形式です。画像（.png, .jpg, .jpeg, .webp）または動画（.mp4, .mov, .webm, .mkv）を選択してください。",
    unsupportedImage: "対応していないファイル形式です。画像ファイル（.png、.jpg、.jpeg、.webp）をドロップしてください。",
    resolveFailed: "ドロップされたファイルを解決できませんでした。上のボタンから選択し直してください。",
  },
  sparkH3Notes: {
    stepsTooFew: "Stepsが少ないため、Spark-H3が効きません。Settings画面で「フル演算するステップ数」を下げてください。",
    videoTooShort: "短い動画ではSpark-H3が効きません。",
  },
  settings: {
    title: "設定",
    closeDialogAriaLabel: "設定を閉じる",
    languageLabel: "言語",
    themeLabel: "テーマ",
    themeDark: "ダーク",
    themeLight: "ライト",
    rightClickMenuHeading: "右クリックからの動画生成時:",
    prefillSizePolicyLabel: "サイズはどれに合わせる？",
    prefillFpsPolicyLabel: "fpsはどれに合わせる？",
    prefillPolicyPanel: "操作パネル",
    prefillPolicyProject: "プロジェクト",
    prefillPolicyMaterial: "素材",
    prefillPolicyPanelTooltip: "操作パネルに今設定されている値を保つ",
    accelerationHeading: "生成の高速化:",
    accelFusedGgufKernelLabel: "GGUF脱量子化カーネルの1本化",
    accelFusedGgufKernelOn: "On",
    accelFusedGgufKernelOff: "Off",
    accelFusedGgufKernelNote:
      "圧縮されたモデルの重みを展開する処理をまとめて実行し、生成を高速化します。生成結果は変わりません（同じシードなら完全に同じ絵になります）。1回の生成あたり約20秒短縮します。この環境で動かせない場合は自動的に従来の方法に切り替わり、生成そのものには影響しません。",
    accelAttentionLabel: "Attention機構の実装",
    accelVaeLabel: "VAE（映像の復元処理）",
    accelVaeDefault: "標準",
    accelVaePruneVaed: "PrunaVAED",
    accelVaeNote:
      "枝刈りした復元処理で映像の書き出しを高速化します。出力品質がわずかに低下する可能性があります。サーバー側に枝刈り版が入っていない場合は自動的に通常の処理に切り替わり、生成そのものには影響しません。",
    accelSageUnavailableTooltip: "サーバーで SageAttention を使えないため選択できません",
    accelSparkH3Label: "Spark-H3",
    accelSparkH3UnavailableTooltip: "この環境では Spark-H3 を使えません。",
    accelSparkH3TopkLabel: "フルで演算する割合",
    accelSparkH3TopkMarkerTitle: "推奨の範囲（10〜20%）",
    accelSparkH3FullStepsLabel: "フル演算するステップ数",
    accelSparkH3FullStepsNote: "フル演算するステップ数は、総ステップ数の 2 割が目安です（デノイズ4 stepsなら 1、8 stepsなら 2、20 stepsなら 4）",
    accelSageNote: "sage attentionでは、同じシードでも生成結果の細部が変わります（数値精度が異なるため）。速度は約1.2〜1.6倍",
    accelPrefetchLabel: "Block swapの先読み",
    accelPrefetchOn: "On",
    accelPrefetchOff: "Off",
    accelPrefetchUnavailableTooltip: "サーバーがブロック入れ替えを使わない設定のため、効果がありません",
    accelPrefetchNote:
      "ブロック転送を計算と並行して先読みし、生成を高速化します。生成結果は変わりません（同じシードなら完全に同じ絵になります）。速度は約10〜13%短縮",
    accelKeepResidentLabel: "モデル骨格の常駐（ジョブ間キャッシュ）",
    accelKeepResidentOn: "On",
    accelKeepResidentOff: "Off",
    accelKeepResidentPrefetchOffTooltip: "先読みblock swapが有効なときだけ使えます",
    accelKeepResidentNote:
      "メモリ64GB以上を推奨（LTX 2.3では約20GB、LTX 2.5では約8GBをメインメモリに常駐で使用します。2.5で常駐するのは文章を読み取る部分だけです）。MiniMax H3ではDiTとVAEを保持します。モデルのCPU側骨格をジョブ間で保持し、2回目以降の生成の前処理を大幅に短縮します。生成結果は変わりません。",
    accelKeepResidentEmbeddingsLabel: "Embeddings processorの常駐（LTX 2.5）",
    accelKeepResidentEmbeddingsOn: "On",
    accelKeepResidentEmbeddingsOff: "Off",
    accelKeepResidentEmbeddingsNote:
      "LTX 2.5専用の項目です。文章の読み取り結果を整える部品をジョブ間で保持し、2回目以降の生成の前処理を短縮します。メインメモリを約5GB常駐で使用します（上のモデル骨格の常駐とは別枠で、両方onにすると合算されます）。生成結果は変わりません。既定はoffです。",
    accelVram16Label: "VRAM 16GB mode",
    accelVram16On: "On",
    accelVram16Off: "Off",
    accelVram16Note: "MiniMax H3 専用。ノイズ除去の計算を分割して VRAM 16GB に収めます。精度は変えません。",
    accelFastVaeLabel: "Fast VAE",
    accelFastVaeOff: "Off",
    accelFastVaePiH3FourSteps: "pi-H3(v1) 4s",
    accelFastVaePiH3TwoSteps: "pi-H3(v1) 2s",
    accelFastVaePiH3V15FourSteps: "pi-H3(v1.5) 4s",
    accelFastVaePiH3V15TwoSteps: "pi-H3(v1.5) 2s",
    accelFastVaeSol: "Sol",
    accelFastVaePiH3NotInstalledNote: "灰色の版は導入されていません。install-MiniMaxH3-pi-H3.bat で追加できます。",
    accelFastVaePiH3FourStepsNote: "pi-H3 v1.0 の 4 ステップ版で生成します。",
    accelFastVaePiH3TwoStepsNote: "pi-H3 v1.0 の 2 ステップ版で生成します。",
    accelFastVaePiH3V15FourStepsNote: "pi-H3 v1.5 の 4 ステップ版で生成します。",
    accelFastVaePiH3V15TwoStepsNote: "pi-H3 v1.5 の 2 ステップ版で生成します。",
    accelFastVaeSolNote:
      "軽量化した復元処理（Sol-H3-VAE）で生成を高速化します。出力品質がわずかに低下する可能性があります。Solを使えない場合（動画が長すぎる等）には、代わりに通常のVAEが使われます。",
    accelPiH3Note: "pi-H3はTurbo LoRAやTurboモデルとの併用は非推奨です。",
    accelPiH3NoteDetail: "生成が高速になる代わりに、動画の品質は劣化します。",
    accelKeepReferenceLatentsLabel: "参照素材の潜在の常駐（MiniMax H3）",
    accelKeepReferenceLatentsOn: "On",
    accelKeepReferenceLatentsOff: "Off",
    accelKeepReferenceLatentsNote:
      "メインメモリ64GB以上を推奨。参照画像・参照動画・参照音声を符号化した結果をメインメモリに保持し、同じ参照素材を使う次の生成と、Chainedの後続クリップで符号化を省きます。生成結果は変わりません。",
    accelKeepTextConditioningLabel: "テキストエンコーダーの条件付けのキャッシュ",
    accelKeepTextConditioningOn: "On",
    accelKeepTextConditioningOff: "Off",
    accelKeepTextConditioningNote:
      "テキストエンコーダーの出力する条件付けをキャッシュして使い回すことで、生成を高速化します。メモリ64GB以上推奨（※キャッシュをメインメモリに置くため。LTX は 1 件 約 13MB。MiniMax H3 はプロンプトだけなら 1 件 1MB 未満、参照素材が多いと 1 件で数百 MB。Chained ではクリップごとに持ちます）",
    accelTeCombinedReadLabel: "テキストエンコーダーのまとめ読み",
    accelTeCombinedReadOn: "On",
    accelTeCombinedReadOff: "Off",
    accelTeCombinedReadNote: "Chainedのテキストエンコーダーの処理を、全クリップまとめて1回で処理します。",
    accelTeCombinedReadNegative:
      "※Singleでもネガティブプロンプトがある場合、通常は2回あるテキストエンコーダーの処理を1回にまとめます。",
    accelTeCombinedReadLongVideo: "※長い参照動画がある場合、生成が遅くなる可能性があります。",
    accelTeCombinedReadLongVideoDetail: "（RTX 4070 ti SUPERの場合、8秒以上の参照動画）",
    accelTeCombinedReadExperimental: "※実験的機能：RTX 4070 ti SUPERでのみ実機検証しています。",
    outputHeading: "メタデータ出力:",
    embedMp4MetadataLabel: "生成したmp4に生成条件をメタデータとして書き込む",
    embedMp4MetadataOn: "On",
    embedMp4MetadataOff: "Off",
    baseModelHeading: "ベースモデル",
    backendUrlLabel: "接続先URL",
    backendUrlPlaceholder: "http://127.0.0.1:18620",
    loadingCurrent: "現在の設定を読み込み中…",
    loadError: "現在の接続先URLを取得できませんでした。",
    save: "保存",
    saving: "保存中…",
    invalidUrl: "接続先URLが無効です。http://127.0.0.1:18620 のような形式で入力してください。",
    close: "閉じる",
    configLoading: "設定を読み込み中…",
    comfortSectionTitle: "快適上限の目安",
    comfortHint:
      "VRAM溢れによる生成速度の低下が起こらないフレーム数の目安です（※詳細はCOMFORT_LIMIT_TABLE.md）",
    comfortResolutionHeader: "解像度",
    comfortColumnLtxDefault: "2.3 4bit 既定",
    comfortColumnLtx4bit: "2.3 4bit 全on",
    comfortColumnLtx8bit: "2.3 8bit",
    comfortColumnLtxQ6k: "2.3 Q6_K 全on",
    comfortColumnLtx25_4bit: "2.5 4bit",
    comfortColumnLtx25_8bit: "2.5 8bit",
    comfortColumnLtx25Q6k: "2.5 Q6_K",
    comfortDash: "—",
    rawConfigSectionTitle: "生の /config",
    rawConfigFallbackNote: "サーバーに接続できなかったため、内蔵のフォールバック設定を表示しています。",
    apiKeySectionTitle: "APIキー",
    apiKeyHint: "サーバーにAPIキーが設定されているかどうかを表示します。キーの値そのものはここには表示されません。",
    apiKeySet: "設定済み",
    apiKeyUnset: "未設定",
    apiKeyUnknown: "不明",
    dangerZoneSectionTitle: "危険な操作",
    dangerZoneHint: "これらの操作は即座に実行され、元に戻せません。",
    unloadButton: "パイプラインを解放",
    unloadConfirm: "読み込み済みのエンジンのVRAMを解放します。今すぐ解放しますか？",
    unloadConfirmButton: "今すぐ解放",
    dangerCancelButton: "取消",
    unloadDone: "パイプラインを解放しました。",
    unloadBusy: "生成ジョブの実行中はパイプラインを解放できません。",
    unloadLoading: "モデルの読み込み中はパイプラインを解放できません。完了してからもう一度お試しください。",
    unloadError: "パイプラインの解放に失敗しました。",
    purgeButton: "終了したジョブを一括削除",
    purgeConfirm: "終了したジョブ（完了・失敗・キャンセル済み）をすべて完全に削除します。今すぐ削除しますか？",
    purgeConfirmButton: "今すぐ削除",
    purgeDone: (count: number): string => `終了したジョブを${count}件削除しました。`,
    purgeNone: "削除対象の終了したジョブはありません。",
    purgePartial: (deleted: number, attempted: number): string =>
      `終了したジョブ${attempted}件中${deleted}件を削除しました（残りは削除できませんでした）。`,
    purgeError: "ジョブ一覧の取得に失敗しました。",
  },
  models: {
    sectionTitle: "モデル",
    hint: "選択は「読込」ボタンで反映されます。default は標準構成です。",
    categories: {
      transformer: "動画モデル (checkpoint)",
      text_encoder: "テキストエンコーダ",
      video_vae: "動画VAE",
      audio: "音声モデル (音声VAE+ボコーダ)",
    },
    refreshButton: "モデル一覧を更新",
    loadButton: "選択したモデルを読込",
    loadingNotice: "モデルを読込中… 切替はエンジンの再構築を伴うため数分かかることがあります。",
    fetchError: "モデル一覧の取得に失敗しました。",
    loadSuccess: (summary: string): string => `モデルを読み込みました: ${summary}`,
    loadFailed: (detail: string): string => `モデルの読込に失敗しました: ${detail}`,
    missingSuffix: "ファイルなし",
    jobBusy: "生成ジョブの実行中はモデルを切り替えられません。",
    errorHints: {
      MODEL_NOT_FOUND: "不明なモデル名です。モデル一覧を更新して選び直してください。",
      MODEL_FILE_MISSING: "モデルファイルがディスク上に見つかりません。再ダウンロードするか別のモデルを選んでください。",
      MODEL_INCOMPATIBLE: "選択したファイルはこの用途のモデルとして不正です。別のモデルを選んでください。",
      PIPELINE_LOAD_FAILED: "モデルパイプラインの読み込みに失敗しました。サーバのVRAM/ログを確認して再試行してください。",
    },
  },
  repeatRun: {
    countLabel: "Repeat count",
    stopButton: (left: number): string => `停止（残り ${left} 回）`,
    settingsChangedToast: "生成条件が変更されました。次の生成から反映されます。",
  },
};

export type Lang = "en" | "ja";

export const DICTIONARIES: Record<Lang, Strings> = { en, ja };

export const DEFAULT_LANG: Lang = "en";

/** `localStorage` key the active language is persisted under (task brief: "選択はlocalStorageに保存"). */
export const LANG_STORAGE_KEY = "nzvideomni.lang";
