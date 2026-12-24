/**
 * Compares the Settings a video was made with against the current ones: one
 * row per item that changes the picture. A new item is one more row here. Pure;
 * no React.
 */
import type { StatusResponse } from "../api/types";
import type { Strings } from "../i18n/strings";
import {
  ATTENTION_LABELS,
  effectiveAccelerationFields,
  fastVaeChoice,
  piH3ChoiceUnavailable,
  sageAvailability,
  SPARK_H3_FULL_STEPS_MAX,
  SPARK_H3_FULL_STEPS_MIN,
  SPARK_H3_TOPK_PERCENT_MAX,
  SPARK_H3_TOPK_PERCENT_MIN,
  sparkH3Availability,
} from "../shell/accelerationSettings";
import type { FastVaeChoice, VaeMode } from "../shell/accelerationSettings";
import type { SettingsRowsHidden } from "../shell/featureScope";
import type { UseAccelerationSettingsResult } from "../shell/useAccelerationSettings";
import { clamp } from "../modes/single/paramUtils";
import type { RecipeSettings } from "./recipe";

export interface RecipeSettingsContext {
  recorded: RecipeSettings;
  controls: UseAccelerationSettingsResult;
  /** The `/status` body; `null` = unknown, which makes nothing unavailable. */
  status: StatusResponse | null;
  hidden: SettingsRowsHidden;
  /** Turns Dynamic Prompts off; `null` when the loaded text needs no such change. */
  dynamicPromptsOff: (() => void) | null;
  strings: Strings["settings"];
}

export interface RecipeSettingsChange {
  label: string;
  from: string;
  to: string;
  apply: () => void;
}

export interface RecipeSettingsComparison {
  /** What differs and can be set here. */
  changes: RecipeSettingsChange[];
  /** What differs but cannot run in this environment. */
  unavailable: string[];
}

interface Row {
  label: string;
  /** The values as shown; `recorded` is `null` when the record does not say. */
  current: string;
  recorded: string | null;
  hidden?: boolean;
  unavailable?: boolean;
  apply: () => void;
}

const onOff = (on: boolean) => (on ? "On" : "Off");

export function compareRecipeSettings(context: RecipeSettingsContext): RecipeSettingsComparison {
  const { recorded, controls, status, hidden, dynamicPromptsOff, strings: t } = context;
  const { acceleration } = controls;
  const { attentionBackend, vaeMode, fastVae, sparkH3 } = recorded;
  const vaeLabels: Record<VaeMode, string> = { default: t.accelVaeDefault, prune_vaed: t.accelVaePruneVaed };
  const fastVaeLabels: Record<FastVaeChoice, string> = {
    off: t.accelFastVaeOff,
    sol: t.accelFastVaeSol,
    "4steps": t.accelFastVaePiH3FourSteps,
    "2steps": t.accelFastVaePiH3TwoSteps,
    v15_4steps: t.accelFastVaePiH3V15FourSteps,
    v15_2steps: t.accelFastVaePiH3V15TwoSteps,
  };
  const sageAvail = sageAvailability(status);
  const sparkUnavailable = sparkH3 && sparkH3Availability(status) === false;
  // The ratio and the step count mean something only for a video that used it.
  const sparkDetailsHidden = hidden.sparkH3 || !sparkH3 || sparkUnavailable;
  const topkPercent =
    recorded.sparkH3TopkPercent === null
      ? null
      : clamp(recorded.sparkH3TopkPercent, SPARK_H3_TOPK_PERCENT_MIN, SPARK_H3_TOPK_PERCENT_MAX);
  const fullSteps =
    recorded.sparkH3FullSteps === null
      ? null
      : clamp(Math.round(recorded.sparkH3FullSteps), SPARK_H3_FULL_STEPS_MIN, SPARK_H3_FULL_STEPS_MAX);

  const rows: Row[] = [
    {
      label: t.accelAttentionLabel,
      current: ATTENTION_LABELS[effectiveAccelerationFields(acceleration, sageAvail).attention_backend],
      recorded: attentionBackend && ATTENTION_LABELS[attentionBackend],
      unavailable: attentionBackend === "sage" && sageAvail === false,
      apply: () => attentionBackend && controls.setAttentionBackend(attentionBackend),
    },
    {
      label: t.accelVaeLabel,
      current: vaeLabels[acceleration.vaeMode],
      recorded: vaeMode && vaeLabels[vaeMode],
      hidden: hidden.vae,
      apply: () => vaeMode && controls.setVaeMode(vaeMode),
    },
    {
      label: t.accelFastVaeLabel,
      current: fastVaeLabels[fastVaeChoice(acceleration)],
      recorded: fastVae && fastVaeLabels[fastVae],
      hidden: hidden.fastVae,
      unavailable:
        fastVae !== null && fastVae !== "off" && fastVae !== "sol" && piH3ChoiceUnavailable(status, fastVae),
      apply: () => fastVae && controls.setFastVae(fastVae),
    },
    {
      label: t.accelSparkH3Label,
      current: onOff(acceleration.sparkH3),
      recorded: onOff(sparkH3),
      hidden: hidden.sparkH3,
      unavailable: sparkUnavailable,
      apply: () => controls.setSparkH3(sparkH3),
    },
    {
      label: t.accelSparkH3TopkLabel,
      current: `${acceleration.sparkH3TopkPercent}%`,
      recorded: topkPercent === null ? null : `${topkPercent}%`,
      hidden: sparkDetailsHidden,
      apply: () => topkPercent !== null && controls.setSparkH3TopkPercent(topkPercent),
    },
    {
      label: t.accelSparkH3FullStepsLabel,
      current: String(acceleration.sparkH3FullSteps),
      recorded: fullSteps === null ? null : String(fullSteps),
      hidden: sparkDetailsHidden,
      apply: () => fullSteps !== null && controls.setSparkH3FullSteps(fullSteps),
    },
    {
      // Not a recorded setting: the recorded text is already expanded, and one
      // that still reads as a template would be expanded again.
      label: "Dynamic Prompts",
      current: onOff(true),
      recorded: onOff(false),
      hidden: dynamicPromptsOff === null,
      apply: () => dynamicPromptsOff?.(),
    },
  ];

  const result: RecipeSettingsComparison = { changes: [], unavailable: [] };
  for (const { label, current, recorded: value, hidden: isHidden, unavailable, apply } of rows) {
    if (isHidden || value === null || value === current) continue;
    if (unavailable) result.unavailable.push(`${label}: ${value}`);
    else result.changes.push({ label, from: current, to: value, apply });
  }
  return result;
}
