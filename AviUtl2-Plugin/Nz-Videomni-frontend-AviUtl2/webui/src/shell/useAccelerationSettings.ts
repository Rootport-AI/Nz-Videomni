import { useCallback, useEffect, useMemo, useState } from "react";
import {
  SPARK_H3_FULL_STEPS_MAX,
  SPARK_H3_FULL_STEPS_MIN,
  SPARK_H3_TOPK_PERCENT_MAX,
  SPARK_H3_TOPK_PERCENT_MIN,
  effectiveAcceleration,
  fastVaeSettings,
  readStoredAcceleration,
  withServerDefaults,
  writeStoredAcceleration,
} from "./accelerationSettings";
import type { AccelerationSettings, AttentionBackend, FastVaeChoice, VaeMode } from "./accelerationSettings";

export interface UseAccelerationSettingsResult {
  /** The EFFECTIVE settings (§1-10, 2026-08-03): the stored choices with
   * `keepResident` folded down by `effectiveAcceleration` while block-swap
   * prefetch is off or unavailable. Every reader — the Settings panel's
   * rendering as much as Create/Chain/Batch's requests — sees the same object,
   * which is what keeps "what the toggle shows" and "what the request carries"
   * from drifting apart. The stored choice itself is untouched and comes back
   * as soon as prefetch does. */
  acceleration: AccelerationSettings;
  /** Write-through: the choice is mirrored to `localStorage` (via the
   * `useEffect` below, not synchronously). Unlike NAG's session-local
   * parameters, this one PERSISTS across reloads — it is a machine-level
   * capability choice ("this PC has SageAttention and I want to use it"), not
   * a per-generation creative parameter. */
  setAttentionBackend: (value: AttentionBackend) => void;
  /** Write-through to `localStorage`, same persistence rationale as
   * {@link setAttentionBackend} — block-swap prefetch is also a "this PC's
   * characteristics" choice rather than a per-generation one. */
  setBlockSwapPrefetch: (value: boolean) => void;
  /** Write-through to `localStorage`, same persistence rationale as
   * {@link setAttentionBackend} — keeping the model skeleton resident is a
   * "this PC has the RAM for it" choice, so it should survive a reload just
   * like the other two. */
  setKeepResident: (value: boolean) => void;
  /** Write-through to `localStorage`, same persistence rationale as
   * {@link setAttentionBackend} — whether the fused GGUF dequantization kernel
   * works on this machine (Triton availability) is a machine-level fact, so it
   * should survive a reload like the other three. */
  setFusedGgufDequantKernel: (value: boolean) => void;
  /** Write-through to `localStorage`, same persistence rationale as
   * {@link setAttentionBackend} — which decoder the user is willing to trade a
   * little quality to is a standing preference, not a per-generation one, so
   * it should survive a reload like the other four (backend §52,
   * 2026-08-05). */
  setVaeMode: (value: VaeMode) => void;
  /** Write-through to `localStorage`, same persistence rationale as
   * {@link setAttentionBackend} — whether this PC has the ~5GB of spare main
   * memory to hold LTX 2.5's embeddings processor is a machine-level fact, so
   * it should survive a reload like the other five (台帳 §3-114,
   * 2026-09-03). */
  setKeepResidentEmbeddings: (value: boolean) => void;
  /** Write-through to `localStorage`, same persistence rationale as
   * {@link setAttentionBackend} — whether this PC needs VRAM 16GB mode is a
   * machine-level fact (its VRAM), so it should survive a reload like the
   * other six (台帳 §1-101, 2026-10-18). */
  setVram16Mode: (value: boolean) => void;
  /** Write-through to `localStorage`, same persistence rationale as
   * {@link setVaeMode} — trading a little quality for speed is a standing
   * preference. The "Fast VAE" row's ONE setter (2026-11-24): it writes
   * `piH3` and `solVae` together (`fastVaeSettings` — `"sol"` is pi-H3 off +
   * Sol on, any other choice is that pi-H3 choice + Sol off), so the two can
   * never be on at once. */
  setFastVae: (value: FastVaeChoice) => void;
  /** Write-through to `localStorage`, same persistence rationale as
   * {@link setVram16Mode} — whether this PC has the main memory to spare is a
   * machine-level fact (台帳 §1-297). */
  setKeepReferenceLatents: (value: boolean) => void;
  /** Write-through to `localStorage`, same rationale as
   * {@link setKeepReferenceLatents} (台帳 §1-298). INDEPENDENT of it. */
  setKeepTextConditioning: (value: boolean) => void;
  /** Write-through to `localStorage`, same rationale as {@link setVaeMode}
   * (裁定 113): Spark-H3 on / off. The two slider values below are kept
   * while it is off. */
  setSparkH3: (value: boolean) => void;
  /** Write-through: Spark-H3's full-attention ratio in whole percent, rounded
   * and clamped into 1-50. */
  setSparkH3TopkPercent: (value: number) => void;
  /** Write-through: Spark-H3's full-attention steps, rounded and clamped into
   * 0-10. */
  setSparkH3FullSteps: (value: number) => void;
  /** Write-through to `localStorage`, same rationale as
   * {@link setKeepReferenceLatents} (台帳 §1-303). INDEPENDENT of it. */
  setTeCombinedRead: (value: boolean) => void;
  /** Write-through to `localStorage` (§3-164, 2026-09-24): the Settings
   * panel's Output row — whether finished mp4s carry their generation
   * conditions. A standing preference, persisted like the rows above. */
  setEmbedMp4Metadata: (value: boolean) => void;
  /** §3-135: forces the named fields back to their SERVER default and persists
   * that, exactly like the six setters above (the write-through effect below
   * does not care which setter moved the state). Not a user action — it is the
   * "cleanup" half of `shell/featureScope.ts`'s table, which `AppShell` runs
   * when the loaded base model HIDES the Settings row a persisted choice came
   * from; `AppShell` also runs it on a pi-H3 choice whose file is not
   * installed. Safe to call on every render: `withServerDefaults` returns the same
   * object when there is nothing to move, so `setState` bails out. */
  resetToServerDefaults: (fields: readonly (keyof AccelerationSettings)[]) => void;
}

/**
 * Acceleration settings, owned by `AppShell` and called exactly ONCE (D1) so
 * the Settings panel and every submission path read the identical
 * `AccelerationSettings` object — the same "AppShell useState + props, no
 * Context" arrangement `useNagSettings` documents, and for the same reason: a
 * per-screen copy would silently reset on every right-click remount's `key`
 * bump.
 *
 * One `useState<AccelerationSettings>` with a lazy initializer, plus
 * functional updates in every setter (so none ever captures a stale value).
 * All SIX fields — `attentionBackend` / `blockSwapPrefetch` / `keepResident` /
 * `fusedGgufDequantKernel` / `vaeMode` / `keepResidentEmbeddings` — restore
 * from `localStorage` via
 * {@link readStoredAcceleration}. `vaeMode` joined them on 2026-08-05 (backend
 * §52) when it stopped being a mock; before that it seeded at its default
 * every mount and had no setter, exactly the state `fusedGgufDequantKernel`
 * left on 2026-08-04. `keepResidentEmbeddings` joined on 2026-09-03 (台帳
 * §3-114) with its setter and its Settings row in the same change, so it never
 * spent a day in that state. `embedMp4Metadata` (§3-164, 2026-09-24) is the
 * Output row that shares this store; it too was persisted from its first day,
 * and so was `vram16Mode` (台帳 §1-101, 2026-10-18), `piH3` (ruling 107,
 * 2026-11-23), `solVae` (Sol-H3-VAE, 2026-11-24) and
 * `keepReferenceLatents` (台帳 §1-297) and `keepTextConditioning` (台帳 §1-298),
 * and the three Spark-H3 fields (裁定 113), and `teCombinedRead` (台帳 §1-303).
 *
 * The `localStorage` write itself lives in a `useEffect` keyed off the
 * persisted fields, NOT inside the setters' functional updaters — writing to
 * `localStorage` is a side effect, and running it inside a `setState`
 * updater function couples a render-phase-adjacent callback to an I/O call
 * that React may invoke more than once per commit (e.g. StrictMode's
 * double-invoke of updaters). Effects are the correct place for
 * synchronizing with a system outside React; this mirrors how
 * `PrefillPolicyContext.tsx` persists its own two axes.
 *
 * There is deliberately no capability hook alongside this one: whether the
 * server has SageAttention / block-swap prefetch installed already arrives on
 * the `GET /status` `AppShell` polls on a timer (`useServerStatus`), and
 * `sageAvailability` / `blockSwapPrefetchAvailability`
 * (`shell/accelerationSettings.ts`) read it out of that existing state.
 * `blockSwapPrefetchAvailable` is that same three-valued flag, handed in by
 * `AppShell` (which polls `/status`) so the effective-value fold below can
 * apply the capability half of §1-10's rule. It defaults to `null` = unknown,
 * which never disables anything — a caller that has no status at hand keeps
 * exactly the pre-§1-10 behaviour.
 */
export function useAccelerationSettings(
  blockSwapPrefetchAvailable: boolean | null = null,
): UseAccelerationSettingsResult {
  const [acceleration, setAcceleration] = useState<AccelerationSettings>(() => {
    const stored = readStoredAcceleration();
    return {
      attentionBackend: stored.attentionBackend,
      blockSwapPrefetch: stored.blockSwapPrefetch,
      keepResident: stored.keepResident,
      fusedGgufDequantKernel: stored.fusedGgufDequantKernel,
      vaeMode: stored.vaeMode,
      keepResidentEmbeddings: stored.keepResidentEmbeddings,
      vram16Mode: stored.vram16Mode,
      piH3: stored.piH3,
      solVae: stored.solVae,
      keepReferenceLatents: stored.keepReferenceLatents,
      keepTextConditioning: stored.keepTextConditioning,
      sparkH3: stored.sparkH3,
      sparkH3TopkPercent: stored.sparkH3TopkPercent,
      sparkH3FullSteps: stored.sparkH3FullSteps,
      teCombinedRead: stored.teCombinedRead,
      embedMp4Metadata: stored.embedMp4Metadata,
    };
  });

  // Write-through happens here, not in the setters below — see the doc
  // comment above. Re-runs whenever any persisted field changes; a
  // StrictMode double-invoke just writes the same value twice (harmless).
  useEffect(() => {
    writeStoredAcceleration({
      attentionBackend: acceleration.attentionBackend,
      blockSwapPrefetch: acceleration.blockSwapPrefetch,
      keepResident: acceleration.keepResident,
      fusedGgufDequantKernel: acceleration.fusedGgufDequantKernel,
      vaeMode: acceleration.vaeMode,
      keepResidentEmbeddings: acceleration.keepResidentEmbeddings,
      vram16Mode: acceleration.vram16Mode,
      piH3: acceleration.piH3,
      solVae: acceleration.solVae,
      keepReferenceLatents: acceleration.keepReferenceLatents,
      keepTextConditioning: acceleration.keepTextConditioning,
      sparkH3: acceleration.sparkH3,
      sparkH3TopkPercent: acceleration.sparkH3TopkPercent,
      sparkH3FullSteps: acceleration.sparkH3FullSteps,
      teCombinedRead: acceleration.teCombinedRead,
      embedMp4Metadata: acceleration.embedMp4Metadata,
    });
  }, [
    acceleration.attentionBackend,
    acceleration.blockSwapPrefetch,
    acceleration.keepResident,
    acceleration.fusedGgufDequantKernel,
    acceleration.vaeMode,
    acceleration.keepResidentEmbeddings,
    acceleration.vram16Mode,
    acceleration.piH3,
    acceleration.solVae,
    acceleration.keepReferenceLatents,
    acceleration.keepTextConditioning,
    acceleration.sparkH3,
    acceleration.sparkH3TopkPercent,
    acceleration.sparkH3FullSteps,
    acceleration.teCombinedRead,
    acceleration.embedMp4Metadata,
  ]);

  const setAttentionBackend = useCallback((value: AttentionBackend) => {
    setAcceleration((prev) => ({ ...prev, attentionBackend: value }));
  }, []);

  const setBlockSwapPrefetch = useCallback((value: boolean) => {
    setAcceleration((prev) => ({ ...prev, blockSwapPrefetch: value }));
  }, []);

  const setKeepResident = useCallback((value: boolean) => {
    setAcceleration((prev) => ({ ...prev, keepResident: value }));
  }, []);

  const setFusedGgufDequantKernel = useCallback((value: boolean) => {
    setAcceleration((prev) => ({ ...prev, fusedGgufDequantKernel: value }));
  }, []);

  const setVaeMode = useCallback((value: VaeMode) => {
    setAcceleration((prev) => ({ ...prev, vaeMode: value }));
  }, []);

  const setKeepResidentEmbeddings = useCallback((value: boolean) => {
    setAcceleration((prev) => ({ ...prev, keepResidentEmbeddings: value }));
  }, []);

  const setVram16Mode = useCallback((value: boolean) => {
    setAcceleration((prev) => ({ ...prev, vram16Mode: value }));
  }, []);

  const setFastVae = useCallback((value: FastVaeChoice) => {
    setAcceleration((prev) => ({ ...prev, ...fastVaeSettings(value) }));
  }, []);

  const setKeepReferenceLatents = useCallback((value: boolean) => {
    setAcceleration((prev) => ({ ...prev, keepReferenceLatents: value }));
  }, []);

  const setKeepTextConditioning = useCallback((value: boolean) => {
    setAcceleration((prev) => ({ ...prev, keepTextConditioning: value }));
  }, []);

  const setSparkH3 = useCallback((value: boolean) => {
    setAcceleration((prev) => ({ ...prev, sparkH3: value }));
  }, []);

  // The two sliders' values are stored as whole numbers inside their range, so
  // a hand-typed fraction or an out-of-range value never reaches the store
  // (`readStoredAcceleration` would read it back as the default).
  const setSparkH3TopkPercent = useCallback((value: number) => {
    const next = Math.min(SPARK_H3_TOPK_PERCENT_MAX, Math.max(SPARK_H3_TOPK_PERCENT_MIN, Math.round(value)));
    setAcceleration((prev) => ({ ...prev, sparkH3TopkPercent: next }));
  }, []);

  const setSparkH3FullSteps = useCallback((value: number) => {
    const next = Math.min(SPARK_H3_FULL_STEPS_MAX, Math.max(SPARK_H3_FULL_STEPS_MIN, Math.round(value)));
    setAcceleration((prev) => ({ ...prev, sparkH3FullSteps: next }));
  }, []);

  const setTeCombinedRead = useCallback((value: boolean) => {
    setAcceleration((prev) => ({ ...prev, teCombinedRead: value }));
  }, []);

  const setEmbedMp4Metadata = useCallback((value: boolean) => {
    setAcceleration((prev) => ({ ...prev, embedMp4Metadata: value }));
  }, []);

  // §3-135: the same functional-update shape as the six setters above, so it
  // rides the same `localStorage` write-through effect — the cleanup is a
  // persisted change like any other, not a per-render mask. `prev` is the STORED
  // object (not the effective one), which is the basis `withServerDefaults`
  // documents as the one that stays correct.
  const resetToServerDefaults = useCallback((fields: readonly (keyof AccelerationSettings)[]) => {
    setAcceleration((prev) => withServerDefaults(prev, fields));
  }, []);

  // §1-10: readers get the EFFECTIVE object, the state above stays the stored
  // one (so `localStorage` and the panel's own restore-on-return both keep
  // working). Memoized on the two inputs, and `effectiveAcceleration` returns
  // its argument unchanged in the common case, so the identity every consumer
  // depends on is as stable as the raw state was.
  const effective = useMemo(
    () => effectiveAcceleration(acceleration, blockSwapPrefetchAvailable),
    [acceleration, blockSwapPrefetchAvailable],
  );

  return {
    acceleration: effective,
    setAttentionBackend,
    setBlockSwapPrefetch,
    setKeepResident,
    setFusedGgufDequantKernel,
    setVaeMode,
    setKeepResidentEmbeddings,
    setVram16Mode,
    setFastVae,
    setKeepReferenceLatents,
    setKeepTextConditioning,
    setSparkH3,
    setSparkH3TopkPercent,
    setSparkH3FullSteps,
    setTeCombinedRead,
    setEmbedMp4Metadata,
    resetToServerDefaults,
  };
}
