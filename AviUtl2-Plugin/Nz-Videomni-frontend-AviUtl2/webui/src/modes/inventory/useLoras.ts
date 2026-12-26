import { useCallback, useEffect, useRef, useState } from "react";
import { apiClient as defaultApiClient } from "../../api/client";
import type { ApiClient } from "../../api/client";
import type { LoraEntry } from "../../api/types";

export type LorasState =
  | { status: "loading" }
  | { status: "ready"; loras: LoraEntry[]; loraDir?: string }
  | { status: "error"; message: string };

export interface UseLorasDeps {
  apiClient?: ApiClient;
  /** 台帳 §1-104: the list follows the active base model on the server (H3
   * and LTX scan different directories), so the caller passes the active
   * base-model id here and every change refetches. The hook never reads the
   * value — it is only a trigger. The first key is `""` until `GET /models`
   * lands, so start-up fetches twice by design (`""` is not skipped: an older
   * server never sets an active base model). */
  refreshKey?: string | undefined;
}

/** The fetch of every mounted `useLoras`. `refresh` runs them all, so
 * Inventory's Reload reaches each screen's list, not only its own. */
const mountedLists = new Set<() => Promise<void>>();

async function refreshMountedLists(): Promise<void> {
  await Promise.all([...mountedLists].map((load) => load()));
}

/** Fetches `GET /loras` on mount (Docs/API_REFERENCE.md §3.6) for the
 * Library screen's Style/Control browser. Mirrors `useConfig`'s
 * loading/ready/error shape; unlike `useConfig` there's no built-in fallback
 * data (an empty LoRA list simply means "no LoRAs installed", which the
 * screen already renders as its own empty state) — a fetch failure instead
 * of a wrong empty list.
 *
 * `refresh` is exposed separately from the initial fetch so the "Reload"
 * button (`POST /loras/reload` -> `refresh()`) reuses the exact same
 * request path as the mount-time load. It refetches every mounted list, not
 * just this one.
 *
 * 台帳 §1-104: also refetches whenever `refreshKey` (the active base-model
 * id) changes, and keeps the response's `lora_dir` as `loraDir`. */
export function useLoras(deps: UseLorasDeps = {}): LorasState & { refresh: () => Promise<void> } {
  const client = deps.apiClient ?? defaultApiClient;
  const refreshKey = deps.refreshKey;
  const [state, setState] = useState<LorasState>({ status: "loading" });
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const load = useCallback(async () => {
    try {
      const { loras, lora_dir } = await client.getLoras();
      if (!mountedRef.current) return;
      setState(lora_dir !== undefined ? { status: "ready", loras, loraDir: lora_dir } : { status: "ready", loras });
    } catch (err) {
      if (!mountedRef.current) return;
      setState({ status: "error", message: err instanceof Error ? err.message : String(err) });
    }
  }, [client]);

  useEffect(() => {
    mountedLists.add(load);
    return () => {
      mountedLists.delete(load);
    };
  }, [load]);

  useEffect(() => {
    void load();
    // `refreshKey` is a trigger only (see `UseLorasDeps.refreshKey`).
  }, [load, refreshKey]);

  return { ...state, refresh: refreshMountedLists };
}
