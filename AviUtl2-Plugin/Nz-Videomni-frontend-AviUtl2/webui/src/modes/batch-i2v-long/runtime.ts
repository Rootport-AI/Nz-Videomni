/**
 * バッチi2v-longの状態の唯一の置き場所。パネルの入力（フォルダ・行・追加
 * プロンプトの扱いなど）・ランナー実体・購読機構をすべてモジュールレベルで持つ
 * シングルトン。
 *
 * こうする理由: Chain画面は右クリックのintentルーティングで`remountTokens`に
 * よる`key`リマウントが起きる（`shell/AppShell.tsx`）。フックの中に持たせると、
 * そのリマウントで入力が消え、走行中バッチは孤児化して、UIからは「実行して
 * いない」ように見えるのに共有ランロックだけが永久に握られたままになる。
 * モジュールレベルに置けば、リマウント後のセクションは購読し直すだけで、入力も
 * 走行中バッチも元どおりに見える。
 *
 * The single home of Batch i2v-long's state: the panel's inputs (folders, rows,
 * prompt mode, ...), the runner instance and the subscriber list all live at
 * module level, not inside a hook.
 *
 * Why: the Chain screen is `key`-remounted by the right-click intent routing
 * (`AppShell`'s `remountTokens`). Hook-owned state would lose the inputs on that
 * remount and orphan an in-flight batch — the UI would show "not running" while
 * the shared run lock stayed held forever. Module-level state means a remounted
 * section merely re-subscribes and is back where it was.
 *
 * Lock protocol (see `shell/runLock.ts`):
 * - {@link I2vLongRuntime.run} acquires BEFORE calling the runner (that is the
 *   only moment a token can be obtained), and releases IMMEDIATELY when the
 *   runner reports `started:false` (already running / nothing to run) — that
 *   case never reaches a `running` state, so no later transition would free it;
 * - a real run releases on its running -> idle transition, with the token it
 *   took, so it can never free a lock somebody else owns;
 * - `stop()` does NOT release: the current image keeps generating server-side
 *   until it finishes (`batchI2vLongRunner.stop()`'s doc comment), and the lock
 *   must stay held for exactly that long.
 */
import type { GenerateChainRequest } from "../../api/types";
import type { NativeBridge } from "../../bridge";
import {
  RUN_LOCK_OWNER_BATCH_I2V_LONG,
  acquireRunLock,
  getRunLockOwner,
  releaseRunLock,
} from "../../shell/runLock";
import type { RunLockToken } from "../../shell/runLock";
import { BatchI2vLongRunner } from "./batchI2vLongRunner";
import type { BatchI2vLongRunnerState, I2vLongRunnerSettings, I2vLongRunnerStartResult } from "./batchI2vLongRunner";
import type { PromptMode } from "./buildI2vLongPayload";
import type { I2vLongRow } from "./imageRows";

/** The panel's own values. The panel keeps no copy of them. */
export interface I2vLongInputs {
  imgDir: string | null;
  outDir: string | null;
  /** The scanned rows; a run writes its progress into the same list. */
  rows: I2vLongRow[];
  promptMode: PromptMode;
  /** Shared too, so a remount mid-scan cannot unlock the folder the scan is
   * reading. */
  isScanning: boolean;
  scanError: string | null;
}

/** Everything a (re)mounted section needs to render. Replaced wholesale on
 * every change so it can be a `useSyncExternalStore` snapshot (referentially
 * stable while nothing changes — never build it on the fly). */
export interface I2vLongRuntimeSnapshot extends I2vLongInputs {
  state: BatchI2vLongRunnerState;
  /** Outcome of the most recently ATTEMPTED run — notably the
   * `{started:false}` cases (nothing runnable, already running, lock held by
   * another batch), which produce no row updates at all and would otherwise be
   * invisible. `null` before the first attempt. */
  lastStartResult: I2vLongRunnerStartResult | null;
}

/** `run()`'s parameters. The bridge is passed per call (rather than baked into
 * the module) so tests can drive the singleton with their own mock bridge, and
 * so production keeps injecting the same default bridge every other hook uses. */
export interface RunI2vLongParams {
  bridge: NativeBridge;
  imgDir: string;
  outDir: string;
  /** A snapshot from `buildI2vLongTemplate` — held by value for the whole run
   * (`I2vLongRunnerStartParams.template`). */
  template: GenerateChainRequest;
  /** Frozen alongside `template` — today just the row-prompt add/replace mode
   * (`I2vLongRunnerStartParams.settings`). */
  settings: I2vLongRunnerSettings;
  rows: I2vLongRow[];
  /** Test-only pass-throughs to the runner. */
  pollIntervalMs?: number;
  jobBusyBackoffMs?: number;
}

export interface I2vLongRuntime {
  getSnapshot(): I2vLongRuntimeSnapshot;
  subscribe(listener: () => void): () => void;
  /** Writes the given inputs. Build new `rows` from `getSnapshot().rows`, not
   * from a render, so two edits in one tick both land. */
  setInputs(patch: Partial<I2vLongInputs>): void;
  /** Fire-and-forget: never throws, never awaited by the caller. Read
   * `getSnapshot()` for the outcome. */
  run(params: RunI2vLongParams): void;
  /** Graceful stop — no further rows are submitted; the image being generated
   * right now still finishes and is saved. */
  stop(): void;
}

const IDLE_SNAPSHOT: I2vLongRuntimeSnapshot = {
  state: "idle",
  imgDir: null,
  outDir: null,
  rows: [],
  promptMode: "add",
  isScanning: false,
  scanError: null,
  lastStartResult: null,
};

let snapshot: I2vLongRuntimeSnapshot = IDLE_SNAPSHOT;
let runner: BatchI2vLongRunner | null = null;
let lockToken: RunLockToken | null = null;
const listeners = new Set<() => void>();

function notify(): void {
  for (const listener of listeners) listener();
}

function setSnapshot(patch: Partial<I2vLongRuntimeSnapshot>): void {
  snapshot = { ...snapshot, ...patch };
  notify();
}

/** Releases the run lock if this runtime is the one holding it. Idempotent —
 * a second call after the token was already given back is a no-op (the token
 * is cleared first, and `releaseRunLock` rejects a stale token anyway). */
function releaseOwnLock(): void {
  const token = lockToken;
  lockToken = null;
  releaseRunLock(token);
}

const runtime: I2vLongRuntime = {
  getSnapshot() {
    return snapshot;
  },

  subscribe(listener) {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  },

  setInputs(patch) {
    setSnapshot(patch);
  },

  run(params) {
    // The lock has to be taken BEFORE `start()`, because `start()`'s promise
    // only resolves when the whole run is over — by then it is far too late to
    // decide whether we were allowed to begin.
    const token = acquireRunLock(RUN_LOCK_OWNER_BATCH_I2V_LONG);
    if (token === null) {
      setSnapshot({
        lastStartResult: { started: false, reason: `run lock held by ${getRunLockOwner() ?? "another run"}` },
      });
      return;
    }
    lockToken = token;

    // Holding the lock proves no run is in flight (a second `run()` during one
    // never gets here), so a fresh runner bound to the CURRENT bridge is always
    // safe — and keeps a stale bridge from a previous run out of this one.
    const instance = new BatchI2vLongRunner(params.bridge);
    runner = instance;

    // 開始時の入力(フォルダ・行)は`start()`の「前」に公開する。
    // `start()`は最初のawaitまで同期実行され、その中で1行目が既に
    // `Generating`へ遷移して`onRowsChanged`が飛ぶため、後から
    // `rows: params.rows`を書くとその更新を開始時の行で上書きしてしまう
    // （1行目だけWaitingのまま止まって見え、完了した瞬間にDoneへ飛ぶ）。
    //
    // Publish the run's inputs BEFORE `start()`: it executes synchronously up
    // to its first `await`, and row 1's `Waiting -> Generating` flush happens
    // inside that window. Writing `rows` afterwards would overwrite exactly
    // that update — the first row would appear stuck on `Waiting` until it
    // finished and then jump straight to `Done` (owner-reported, 2026-07-30).
    setSnapshot({ imgDir: params.imgDir, outDir: params.outDir, rows: params.rows });

    void instance
      .start({
        imgDir: params.imgDir,
        outDir: params.outDir,
        template: params.template,
        settings: params.settings,
        rows: params.rows,
        onRowsChanged: (rows) => setSnapshot({ rows }),
        ...(params.pollIntervalMs !== undefined ? { pollIntervalMs: params.pollIntervalMs } : {}),
        ...(params.jobBusyBackoffMs !== undefined ? { jobBusyBackoffMs: params.jobBusyBackoffMs } : {}),
      })
      .then((result) => {
        // Either the run finished (running -> idle) or it was rejected outright
        // (`started:false`, which never left `idle`). Both end with the lock
        // going back, and both are the same code path because `start()` only
        // resolves at one of those two points.
        releaseOwnLock();
        setSnapshot({ state: instance.state, lastStartResult: result });
      });

    // `BatchI2vLongRunner.start()` flips its internal state synchronously
    // before its first `await`, so reading it right back here makes `running`
    // visible on the same tick as the click. A rejected start is still `idle`
    // here — and its lock is released by the `.then` above, on the microtask
    // that immediately follows. Only `state` is written here: everything the
    // run was started WITH was already published above, and re-publishing it
    // now would clobber the row updates `start()` has already flushed.
    setSnapshot({ state: instance.state });
  },

  stop() {
    const instance = runner;
    if (!instance) return;
    instance.stop();
    // NOTE: the lock is deliberately NOT released here — the image currently
    // generating is still occupying the backend's single job slot.
    setSnapshot({ state: instance.state });
  },
};

/** The one and only runtime. Always returns the same object. */
export function getI2vLongRuntime(): I2vLongRuntime {
  return runtime;
}

/**
 * Test-only: forget the runner, the snapshot and any held lock token, so
 * module-level state cannot leak between tests. Does NOT stop an in-flight run
 * (nothing can, mid-image) — call it from `beforeEach`, where any previous
 * test's run has already been awaited. Subscribers are notified so a still-
 * mounted hook re-reads the cleared snapshot. The run lock itself is reset via
 * `shell/runLock.ts`'s own `__resetRunLockForTests`.
 */
export function __resetI2vLongRuntimeForTests(): void {
  releaseOwnLock();
  runner = null;
  snapshot = IDLE_SNAPSHOT;
  notify();
}
