# Nz-Videomni WebUI

React + TypeScript + Vite frontend for the Nz-Videomni AviUtl2 plugin. It's a
single-page app with five tabs (left to right: Toolbox, Single, Chained,
Edit, Inventory) — **Single** (T2V/I2V generation, including
IC-LoRA reference-video conditioning and an audio attach section for
single-shot audio-to-video, plus keyframes and style/control LoRA selection),
**Chained** (multi-clip chains with presets, shared prompt-level LoRAs — LoRA
`<lora:...>` tags cannot be specified in per-clip "Unique prompt" fields or the
negative prompt; tags there are not applied and are stripped via local-minimal
removal that preserves surrounding whitespace, blank lines, and indentation —
and optional chunked upsampling), **Edit** (video-editing tools, with its own sub-tab row —
**Retake** (regenerates a selected span of an existing video; shipped
2026-08-10, see `../../../Docs/PENDING_TASKS_CLOSED.md` §3-73), **Outpainting**
(shipped 2026-08-09, `../../../Docs/PENDING_TASKS_CLOSED.md` §3-70) and
**Inpainting** (repaints only the inside of a mask that AviUtl2 renders from a
timeline **partial filter**; runs on LTX 2.3, LTX 2.5 and MiniMax H3; shipped
2026-09-15, design canon `../../../Docs/INPAINTING_DESIGN.md`, completion
records `../../../Docs/PENDING_TASKS_CLOSED.md` §3-55-02 and, for LTX 2.5,
§3-150) and **Alpha Gen** (makes a black-and-white matte video from a video, at
the source's own fps; LTX 2.5 only, greyed on the other base models; design canon
`../../../Docs/ALPHAGEN_DESIGN.md` §9, completion record
`../../../Docs/PENDING_TASKS_CLOSED.md` §3-227; a completed Alpha Gen job's
card then offers ✂ (the source made transparent with the matte — a ProRes 4444
MOV, previewed over a checkerboard), 🪣 (the background filled with one of eight
colors, for chroma keying), 💾 (download the MOV), 🔁 (back to the matte) and a
two-thumb threshold slider, and its 🎞 places whatever the card shows — at the
right-clicked source object's start frame on a new layer when that is known,
see `../../../Docs/ALPHAGEN_DESIGN.md` §10 and `../Docs/DEVLOG.md` §134, completion
record `../../../Docs/PENDING_TASKS_CLOSED.md` §3-231)), and **Inventory**
(job history, downloads, and
a LoRA browser — model management lives in the settings panel's `ModelsPanel`,
not here) — plus three batch panels (all stateless and folder-scan-driven, with
no CSV manifest: the batch panel on the Single screen makes one video per
audio file, or one video per image when only an image folder is given, the
batch i2v-long panel on the Chained screen (not on MiniMax H3) makes one long
clip chain per image, and the Batch Chained: MiniMax H3 panel on the Chained
screen (MiniMax H3 only; formerly batch v2v-ref-long) makes one clip chain per
row of a start source — an opening video or an opening image — and per-clip
reference files) and a job ledger (a table of all jobs shown
next to the Generate button; there
is no separate job lane or reservation queue — the backend runs one job at a
time, so the Generate button just disables itself while one is running; with
Repeat count > 1 it instead shows an enabled "Stop (N left)" until the last
run, and each repeat is submitted only after the previous job completes — still
no queue). The
fifth, leftmost tab is the live **Toolbox** tab with its own sub-tab row — **Tracking**
(object tracking: it makes a timeline partial filter's box follow a moving
subject — see `../../../Docs/OBJECT_TRACKING_DESIGN.md`), **mp4 info** (drop
or pick a video and it shows the generation conditions the backend embedded in
the mp4's `comment` tag, read through `POST /utils/mp4-info` — see
`../Docs/API_REFERENCE.md` §3.23) and **Prompts** (Dynamic Prompts controls:
Off/On toggle, "Link to generation seed", and "Also record the original prompt
in metadata", persisted in `localStorage`; shows a blue bold `Dynamic` badge on
the shared prompt bar while enabled). It
runs inside AviUtl2's WebView2 control and
talks to the AviUtl2 host and the Nz-Videomni backend entirely through the
native JSON-RPC bridge described below (no direct network calls from the page).

It runs both:

- **In the browser** (`npm run dev` / `npm run build` + any static server) —
  talks to an in-process **mock bridge**, no native host required.
- **Inside AviUtl2's WebView2 control** — talks to the real native plugin
  through `window.chrome.webview`.

Which one is used is decided automatically at startup (see
[Bridge architecture](#bridge-architecture) below).

Current generation defaults are 1280×768, 345 frames (lowered from 361 on
2026-10-06, see `Docs/DEVLOG.md` §129), `crop_output`
1280×720 (matches the backend's `standard_720p` preset). The generation
size cap is 4096; resolutions above 1440p are not covered by the
spill-free-frames OOM warning (see `Docs/DEVLOG.md` §24.8/§22.3).

## Requirements

- Node.js v22.14.0+ and npm (matches the version used for this project).

## Getting started

All commands run from this `webui/` directory.

```bash
npm install       # first time only
npm run dev       # start the Vite dev server (mock bridge, browser only)
npm run build     # type-check (tsc -b) + production build -> dist/
npm run preview   # serve the dist/ build locally, for a quick sanity check
npm test          # run the vitest suite once (CI mode)
npm run test:watch  # run vitest in watch mode
npm run typecheck # tsc -b --noEmit, no build output
npm run lint      # oxlint
```

`npm run build` type-checks with `tsc -b` before invoking `vite build`, so a
type error fails the build. `npm run dev` opens a normal browser-only preview
at `http://localhost:5173/` — the connection badge will show
"Native bridge not available" only if the mock bridge itself fails; by
default the mock always answers `ping` successfully after a short simulated
delay, so in `dev` you should see it flip to "Connected (0.0.0-mock)".

### Deployment target: WebView2 virtual host

`vite.config.ts` sets `base: './'` so every asset reference in the built
`index.html` is relative (`./assets/...`) rather than root-absolute
(`/assets/...`). This matters because the native host does not serve
`dist/` from an HTTP root — it maps the folder to a **virtual host name**
via WebView2's `SetVirtualHostNameToFolderMapping`
(`https://app.nzvideomni.local/` → `webui/dist/`) and navigates to
`https://app.nzvideomni.local/index.html`. Root-absolute asset paths would still
resolve correctly against that virtual host, but relative paths are used so
the exact same `dist/` output also works if it's ever opened directly from
disk or served from a sub-path.

`dist/` and `node_modules/` are git-ignored (`webui/.gitignore`, inherited
from the Vite scaffold) — they are build artifacts, not source.

## Project layout

```
webui/
  src/
    bridge/            # RPC contract + both bridge implementations (see below)
    api/               # Backend REST client built on top of the bridge
    assets/            # Static images
    i18n/
      strings.ts       # All UI copy, en/ja dictionaries (`ja` is typed as `typeof en`, so a
                        #   missing or extra key fails `npm run typecheck`)
      LanguageContext.tsx
    jobs/              # Job ledger: polling, JobsContext, JobLedger/JobCard, join, Alpha Gen exits, insert
    lora/              # LoRA tag parsing (local-minimal removal) & selection helpers
    modes/
      single/          # Single screen: T2V/I2V, keyframes, audio attach, LoRAs
      chained/          # Chained screen: multi-clip chains, presets, per-clip prompts/references
                        #   (LoRAs apply from the shared prompt only, not Unique prompt)
      batch/            # Batch panel (Single screen): folder scan, in-memory row list
                        #   (stateless), batch runner
      batch-i2v-long/   # Batch i2v-long panel (Chained screen, not on MiniMax H3): one long
                        #   clip chain per image
      batch-v2v-ref-long/
                        # Batch Chained: MiniMax H3 panel (Chained screen, MiniMax H3; the
                        #   folder keeps the former name): one chain per row of start source
                        #   (opening video or image) + per-clip reference folders
      edit/             # Edit screen: EditSubTabs + the Retake, Outpainting,
                        #   Inpainting and Alpha Gen panels
      inventory/        # Inventory screen: job history, LoRA browser
                        #   (model management lives in shell/ModelsPanel, not here)
      toolbox/          # Toolbox screen: ToolboxSubTabs + 3 sub-tabs: Tracking
                        #   (ObjectTrackingSection), mp4 info (Mp4InfoSection), and
                        #   Prompts (PromptsSection)
    shell/             # AppShell, mode tabs, prompt bar, settings, models panel,
                        #   BaseModelSelect (shared by the header and the settings panel),
                        #   OnOffToggle, dynamicPromptsSettings, useDynamicPromptsSettings
    styles/            # CSS shared across modes
    timeline/          # Right-click-from-timeline routing and prefill logic
    test/
      setupTests.ts    # vitest + @testing-library/jest-dom wiring
    App.tsx            # Root component, renders AppShell
    App.css / index.css
    App.test.tsx, App.*.test.tsx   # App-level tests (see Testing)
    main.tsx
  index.html
  vite.config.ts
```

## Bridge architecture

`src/bridge/types.ts` is **the single source of truth** for the RPC contract
between the WebUI and the native `.aux2` plugin. The current contract version
and its history are in
[`Docs/BRIDGE_CONTRACT.md`](../Docs/BRIDGE_CONTRACT.md), the authoritative,
implementation-cross-checked reference. If the contract changes, this file
changes first, and the native side is updated to match — everything else in
`src/bridge/` and in the UI is typed against it.

### Transport

- **WebUI → Native**: `window.chrome.webview.postMessage(request)` with a
  plain object — **not** `JSON.stringify`'d; WebView2 handles serialization.
  ```ts
  { id: number, method: string, params: object }
  ```
- **Native → WebUI**: delivered via
  `window.chrome.webview.addEventListener('message', e => ...)`. `e.data` is
  one of:
  ```ts
  // success
  { id: number, ok: true, result: object }
  // failure
  { id: number, ok: false, error: { code: string, message: string } }
  // native-initiated push (no id)
  { event: string, data: object }
  ```
  Events are actively used: for example, `timeline.menuInvoked` is pushed by
  the native side when a timeline right-click menu action is chosen, and
  `src/timeline/useMenuRouter.ts` subscribes to it to route into the
  appropriate mode with a prefill. See `Docs/BRIDGE_CONTRACT.md` §1.4 for the
  event mechanism and §3 for the list of every event the native side pushes.

### Methods

The full, versioned list of RPC methods, their params/results, error codes,
timeouts, and thread model lives in
[`Docs/BRIDGE_CONTRACT.md`](../Docs/BRIDGE_CONTRACT.md) — that document is
the source of truth and is kept in sync with `src/bridge/types.ts` and the
native implementation, so it isn't duplicated here. At a glance, methods
span plugin/edit-info queries (`ping`, `getEditInfo`), backend proxying
(`backend.*`), timeline interaction (`timeline.*` — inserting media,
capturing a frame, reading the selection, cutting out a range, extracting
audio, the provisional placeholder objects that stand in for a job while it
runs, object tracking, and rendering the Inpainting mask), native file/UI
pickers and drag-and-drop (`ui.*`), settings (`settings.get`/`set`), and the
filesystem bridge (`fs.*` — folder listing and media probing).

Extra fields on a result are ignored by the WebUI. The WebUI also raises two
purely local error codes that never come from native: `TIMEOUT` (no response
within 10s by default) and `DISPOSED` (bridge torn down with requests still
in flight). All other error codes are native-originated and are enumerated
in `Docs/BRIDGE_CONTRACT.md` §5.

### Files

- **`types.ts`** — contract types (`BridgeRequest`, `BridgeResponse`,
  `BridgeEvent`, the `Method -> params/result` type maps, `BridgeError`) and
  the `NativeBridge` interface every implementation exposes:
  `request<M>(method, params): Promise<Result<M>>` and
  `on(event, handler): () => void`.
- **`requestDispatcher.ts`** — transport-agnostic core: id assignment,
  pending-request bookkeeping, the 10s default timeout, response matching,
  and event fan-out. Both the real and any test transport drive it via
  `handleIncoming(rawMessage)`.
- **`webviewBridge.ts`** — production implementation; wires
  `RequestDispatcher` to the real `window.chrome.webview` message channel.
  Throws if that object isn't present.
- **`mockBridge.ts`** — dev implementation used whenever there's no
  `window.chrome.webview` (browser dev/build, unit tests). `ping` resolves
  after a configurable simulated delay (default 200ms);
  `getEditInfo` resolves with
  `{ width: 1920, height: 1080, rate: 30, scale: 1, sampleRate: 44100, frame: 120 }`.
  Options exist to simulate failures (`failPing`, `failEditInfo`) and to
  override the returned edit info, for exercising error UI during
  development.
- **`index.ts`** — picks `webviewBridge` when `window.chrome.webview` exists,
  otherwise `mockBridge`, and exports a ready-to-use singleton `bridge`. Also
  re-exports everything from `types.ts`.
- **`webview2-global.d.ts`** — ambient typing for `window.chrome.webview`.
  Not imported anywhere at runtime (it's a `.d.ts`, no JS output); TypeScript
  picks it up automatically because it's inside `src/`.

## Testing

`npm test` runs the full suite once (vitest, jsdom environment); `npm run
test:watch` runs it in watch mode. The tests talk only to the mock bridge, never
to a real backend, so both are safe while one is running. Tests live next to the
code they cover (`*.test.ts` / `*.test.tsx` throughout `src/`; the output of
`npm test` is the authority on how many there are) rather than in a separate
top-level directory. The default time limits are set once for the whole suite
(`testTimeout` in `vite.config.ts`, `asyncUtilTimeout` in
`src/test/setupTests.ts`); a limit written in a test itself takes precedence.

- `src/bridge/requestDispatcher.test.ts` — id-based response matching
  (including out-of-order responses), error propagation,
  late-response-after-timeout is ignored, event fan-out only reaches
  subscribers of the right event name, unsubscribe works, a per-call
  `timeoutMs` overrides the default, and the file/folder pickers never time out
  locally.
- `src/bridge/mockBridge.test.ts` — the mock's echoed job request has the same
  shape as the real server's, so the mock cannot hide a bug that only shows
  against the real one.
- `src/App.test.tsx`, `src/App.*.test.tsx` —
  app-level tests wired to the real mock bridge (a test that renders `<App />`
  gets it through `bridge/index.ts`'s automatic selection, since jsdom has no
  `window.chrome.webview`; the others pass their own to `<AppShell />`), covering
  a full generation on Single and on Chained, and right-click-menu routing and
  prefill end to end. Note that these files scope ambiguous queries with a
  *singular* `getByRole("tabpanel")` — the one visible mode screen — so Edit's
  and Toolbox's own sub-panels deliberately carry no `role="tabpanel"` (see
  `src/modes/edit/EditSubTabs.tsx` and `src/modes/toolbox/ToolboxSubTabs.tsx`).

Beyond that, each mode (`src/modes/*/`), the shell (`src/shell/`), and the
timeline right-click routing layer (`src/timeline/`) carry their own unit
tests for hooks and pure logic (form state, param derivation, batch
row-list scan/re-judge logic, menu routing, etc.) alongside the components
they back.

### When you add a test

- Guard what goes wrong **silently**: the request sent to the server, what is
  inserted into AviUtl2, a double submit, state that is not restored. If a
  breakage is obvious on screen, it needs no test.
- Check each behavior in **one layer only**: calculations and request building in
  the function's or hook's unit test, and one screen test to prove the wiring.
- Do not check wording or appearance (copy, class names, order).
- Leave no job running on the app-wide mock bridge (`bridge` in
  `src/bridge/index.ts`): it is shared by every test in the file, and a leftover
  job makes the next one see a busy server.
