/**
 * The live-command channel from `AppShell.handleRoute` to the mounted Chained
 * screen: a right-clicked image (or the current frame) for one clip, added to
 * the chain being built WITHOUT remounting it. The Chained twin of
 * `createLiveCommands.ts`; the other Chained right-clicks still remount.
 *
 * Side-effect-free and React-free so it can be unit-tested in isolation.
 */

import type { TimelineSelection } from "./menuSelection";
import type { PlacementCursor, PlacementMaterial } from "./provisionalReservation";

export interface ChainClipImageCommand {
  /** The routed intent — `resolvePrefillSeed` picks the length rule by it. */
  intent: string;
  /** 0-based. A clip that does not exist yet is added by the screen. */
  clipIndex: number;
  /** `null` when native could not resolve the object's file. */
  filePath: string | null;
  fileName: string;
  selection: TimelineSelection;
  /** The AviUtl2 project's size, read only under the "project" size policy;
   * `null` = not read, or the read failed. */
  projectSize: { width: number; height: number } | null;
  /** Where the provisional object goes, when the screen places one. */
  seat: { placement: "A"; material: PlacementMaterial } | { placement: "C"; cursor: PlacementCursor };
}

type ChainCommandListener = (command: ChainClipImageCommand) => void;

const listeners = new Set<ChainCommandListener>();

/** Commands sent while nothing was subscribed (Chained has no body until
 * `/config` arrives), in order. All are kept: each adds an image of its own. */
let pendingCommands: ChainClipImageCommand[] = [];

/** Deliver a command to every current subscriber (synchronously), or keep it
 * for the next one when nothing is subscribed. */
export function dispatchChainCommand(command: ChainClipImageCommand): void {
  if (listeners.size === 0) {
    pendingCommands.push(command);
    return;
  }
  for (const listener of listeners) listener(command);
}

/** Subscribe; returns an unsubscribe function. The kept commands are handed
 * over synchronously, oldest first. */
export function subscribeChainCommands(listener: ChainCommandListener): () => void {
  listeners.add(listener);
  const kept = pendingCommands;
  pendingCommands = [];
  for (const command of kept) listener(command);
  return () => {
    listeners.delete(listener);
  };
}

/** Test-only: drop every subscriber and the kept commands. */
export function resetChainLiveCommands(): void {
  listeners.clear();
  pendingCommands = [];
}
