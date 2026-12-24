import { useRef } from "react";
import type { StatusResponse } from "../api/types";
import type { Strings } from "../i18n/strings";
import type { ControlLoraSelection } from "../lora/controlLoras";
import { hasDynamicPromptSyntax } from "../lora/loraTags";
import type { LorasState } from "../modes/inventory/useLoras";
import { clamp } from "../modes/single/paramUtils";
import type { SettingsRowsHidden } from "../shell/featureScope";
import {
  DEFAULT_NEGATIVE_PROMPT,
  NAG_ALPHA_DEFAULT,
  NAG_ALPHA_MAX,
  NAG_ALPHA_MIN,
  NAG_SCALE_DEFAULT,
  NAG_SCALE_MAX,
  NAG_SCALE_MIN,
  NAG_TAU_DEFAULT,
  NAG_TAU_MAX,
  NAG_TAU_MIN,
  NEG_METHOD_DEFAULT,
  VSF_SCALE_DEFAULT,
  VSF_SCALE_MAX,
  VSF_SCALE_MIN,
} from "../shell/nagSettings";
import type { ShowNote } from "../shell/NoteArea";
import type { UseAccelerationSettingsResult } from "../shell/useAccelerationSettings";
import type { UseBaseModelsResult } from "../shell/useBaseModels";
import type { UseDynamicPromptsSettingsResult } from "../shell/useDynamicPromptsSettings";
import type { UseNagSettingsResult } from "../shell/useNagSettings";
import { getChainDirty, getSingleHasMaterial } from "../timeline/provisionalReservation";
import { placeRecipeLoras } from "./recipe";
import type { Recipe, RecipeLoad, RecipeNegative, RecipeParseResult } from "./recipe";
import { compareRecipeSettings } from "./recipeSettings";

/** The texts of one confirmation dialog (`strings.dialogs`). */
export interface ConfirmTexts {
  title: string;
  body: string;
  confirmButton: string;
  cancelButton: string;
}

/** What the mp4 info panel needs to offer the load. */
export interface RecipeLoader {
  /** Why this record cannot be loaded now, or `null` when it can. */
  problem: (result: RecipeParseResult) => string | null;
  load: (recipe: Recipe) => void;
}

export interface UseRecipeLoadDeps {
  strings: Strings;
  baseModels: Pick<UseBaseModelsResult, "options" | "current" | "active">;
  prompt: string;
  setPrompt: (value: string) => void;
  nagControls: UseNagSettingsResult;
  nagMethodUnavailable: boolean;
  accelerationControls: UseAccelerationSettingsResult;
  status: StatusResponse | null;
  settingsRowsHidden: SettingsRowsHidden;
  dynamicPromptsControls: UseDynamicPromptsSettingsResult;
  /** Create's control LoRA. */
  controlLora: ControlLoraSelection | null;
  controlLoraNames: ReadonlySet<string>;
  lorasState: LorasState;
  confirmDialog: (texts: ConfirmTexts) => Promise<boolean>;
  isConfirmOpen: () => boolean;
  /** Hands the values to their screen and shows it. */
  deliver: (load: RecipeLoad) => void;
  showNote: ShowNote;
}

function problemOf(result: RecipeParseResult, { strings, baseModels }: UseRecipeLoadDeps): string | null {
  const t = strings.toolbox.mp4info.loadProblem;
  if (!result.ok) return t[result.reason];
  const { options, current, active } = baseModels;
  if (active === "" || current !== active) return t.checking;
  const { baseModel } = result.recipe;
  if (baseModel === null) return t.baseModelNotRecorded;
  if (baseModel === active) return null;
  return t.differentBaseModel(options.find((option) => option.id === baseModel)?.displayName ?? baseModel);
}

/** True when the load would throw away something the user put in. */
function overwritesInput(recipe: Recipe, { prompt, nagControls, controlLora }: UseRecipeLoadDeps): boolean {
  const { enabled, text } = nagControls.nag;
  const losesNegative =
    recipe.negative !== null &&
    text.trim() !== "" &&
    text !== DEFAULT_NEGATIVE_PROMPT &&
    text !== recipe.negative.text;
  const screenHasContent =
    recipe.target === "chained" ? getChainDirty() : getSingleHasMaterial() || controlLora !== null;
  return prompt.trim() !== "" || enabled || losesNegative || screenHasContent;
}

function applyNegative(
  negative: RecipeNegative | null,
  { nagControls: controls, nagMethodUnavailable }: UseRecipeLoadDeps,
): void {
  controls.setEnabled(negative !== null);
  if (!negative) return;
  controls.setText(negative.text ?? DEFAULT_NEGATIVE_PROMPT);
  controls.setScale(clamp(negative.scale ?? NAG_SCALE_DEFAULT, NAG_SCALE_MIN, NAG_SCALE_MAX));
  controls.setTau(clamp(negative.tau ?? NAG_TAU_DEFAULT, NAG_TAU_MIN, NAG_TAU_MAX));
  controls.setAlpha(clamp(negative.alpha ?? NAG_ALPHA_DEFAULT, NAG_ALPHA_MIN, NAG_ALPHA_MAX));
  controls.setMethod(nagMethodUnavailable ? "vsf" : (negative.method ?? NEG_METHOD_DEFAULT));
  controls.setVsfScale(clamp(negative.vsfScale ?? VSF_SCALE_DEFAULT, VSF_SCALE_MIN, VSF_SCALE_MAX));
}

/**
 * Loads a recorded video's conditions into Single or Chained: the overwrite
 * confirm, the Settings question, then every value at once and one note about
 * what is left to the user. Called once, by `AppShell`, which owns the state.
 */
export function useRecipeLoad(deps: UseRecipeLoadDeps): RecipeLoader {
  // Read again after each answer: the app keeps running behind the dialogs.
  const latest = useRef(deps);
  latest.current = deps;

  const load = async (recipe: Recipe): Promise<void> => {
    const { strings, confirmDialog, showNote } = deps;
    const { recipeOverwrite, recipeSettings } = strings.dialogs;
    const blocked = (): boolean => {
      const problem = problemOf({ ok: true, recipe }, latest.current);
      if (problem !== null) showNote("warning", problem);
      return problem !== null;
    };

    if (overwritesInput(recipe, deps) && !(await confirmDialog(recipeOverwrite))) return;
    if (blocked()) return;

    const { accelerationControls, status, settingsRowsHidden, dynamicPromptsControls, controlLoraNames, lorasState } =
      latest.current;
    const placed = placeRecipeLoras(recipe, controlLoraNames);
    const texts = [placed.prompt, ...recipe.clips.map((clip) => clip.prompt), recipe.negative?.text ?? ""];
    const expandsAgain = dynamicPromptsControls.dynamicPrompts.enabled && texts.some(hasDynamicPromptSyntax);
    const { changes, unavailable } = compareRecipeSettings({
      recorded: recipe.settings,
      controls: accelerationControls,
      status,
      hidden: settingsRowsHidden,
      dynamicPromptsOff: expandsAgain ? () => dynamicPromptsControls.setEnabled(false) : null,
      strings: strings.settings,
    });
    let changeSettings = false;
    if (changes.length > 0) {
      const { intro, change, outro, ...buttons } = recipeSettings;
      const lines = changes.map(({ label, from, to }) => change(label, from, to));
      changeSettings = await confirmDialog({ ...buttons, body: [intro, ...lines, outro].join("\n") });
      // Another confirmation took this one's place: that is not a "no".
      if (latest.current.isConfirmOpen() || blocked()) return;
    }

    latest.current.setPrompt(placed.prompt);
    applyNegative(recipe.negative, latest.current);
    if (changeSettings) for (const { apply } of changes) apply();
    latest.current.deliver({ recipe, controlLora: placed.controlLora });

    const { images, videos, audios } = recipe.materials;
    const onHand = lorasState.status === "ready" ? new Set(lorasState.loras.map((lora) => lora.name)) : null;
    const missing = onHand ? recipe.loras.map((lora) => lora.name).filter((name) => !onHand.has(name)) : [];
    const t = strings.notes;
    showNote(
      "info",
      t.recipeLoaded([
        ...(images + videos + audios > 0 ? [t.recipeMaterials(recipe.materials)] : []),
        ...(missing.length > 0 ? [t.recipeLorasMissing(missing)] : []),
        ...(placed.leftOver.length > 0 ? [t.recipeControlLorasLeftOut(placed.leftOver)] : []),
        ...(unavailable.length > 0 ? [t.recipeSettingsUnavailable(unavailable)] : []),
      ]),
    );
  };

  return { problem: (result) => problemOf(result, deps), load: (recipe) => void load(recipe) };
}
