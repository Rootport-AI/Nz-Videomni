import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  ACCELERATION_STORAGE_KEY,
  ATTENTION_BACKEND_DEFAULT,
  BLOCK_SWAP_PREFETCH_SERVER_DEFAULT,
  KEEP_RESIDENT_SERVER_DEFAULT,
  KEEP_RESIDENT_EMBEDDINGS_SERVER_DEFAULT,
  EMBED_MP4_METADATA_SERVER_DEFAULT,
  FUSED_GGUF_DEQUANT_KERNEL_SERVER_DEFAULT,
  VAE_MODE_DEFAULT,
  VRAM16_MODE_SERVER_DEFAULT,
  PI_H3_DEFAULT,
  SOL_VAE_SERVER_DEFAULT,
  KEEP_REFERENCE_LATENTS_SERVER_DEFAULT,
  KEEP_TEXT_CONDITIONING_SERVER_DEFAULT,
  TE_COMBINED_READ_SERVER_DEFAULT,
} from "./accelerationSettings";
import { useAccelerationSettings } from "./useAccelerationSettings";

describe("useAccelerationSettings", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  afterEach(() => {
    window.localStorage.clear();
  });

  it("seeds from the backend defaults when nothing is stored", () => {
    const { result } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration).toEqual({
      attentionBackend: ATTENTION_BACKEND_DEFAULT,
      blockSwapPrefetch: BLOCK_SWAP_PREFETCH_SERVER_DEFAULT,
      keepResident: KEEP_RESIDENT_SERVER_DEFAULT,
      fusedGgufDequantKernel: FUSED_GGUF_DEQUANT_KERNEL_SERVER_DEFAULT,
      vaeMode: VAE_MODE_DEFAULT,
      keepResidentEmbeddings: KEEP_RESIDENT_EMBEDDINGS_SERVER_DEFAULT,
      vram16Mode: VRAM16_MODE_SERVER_DEFAULT,
      piH3: PI_H3_DEFAULT,
      solVae: SOL_VAE_SERVER_DEFAULT,
      keepReferenceLatents: KEEP_REFERENCE_LATENTS_SERVER_DEFAULT,
      keepTextConditioning: KEEP_TEXT_CONDITIONING_SERVER_DEFAULT,
      sparkH3: false,
      sparkH3TopkPercent: 20,
      sparkH3FullSteps: 2,
      teCombinedRead: false,
      embedMp4Metadata: EMBED_MP4_METADATA_SERVER_DEFAULT,
    });
  });

  it("restores the persisted attention backend on mount (unlike NAG, this one survives a reload)", () => {
    // Old bare-string form (pre-2026-08-01) — still accepted.
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, "sage");
    const { result } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.attentionBackend).toBe("sage");
  });

  it("restores a persisted blockSwapPrefetch=true from the JSON form", () => {
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({ attentionBackend: "sdpa", blockSwapPrefetch: true }),
    );
    const { result } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.blockSwapPrefetch).toBe(true);
    expect(result.current.acceleration.attentionBackend).toBe("sdpa");
  });

  it("setAttentionBackend updates state and writes through to localStorage", async () => {
    const { result } = renderHook(() => useAccelerationSettings());

    act(() => result.current.setAttentionBackend("sage"));
    expect(result.current.acceleration.attentionBackend).toBe("sage");
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sage",
        blockSwapPrefetch: BLOCK_SWAP_PREFETCH_SERVER_DEFAULT,
        keepResident: KEEP_RESIDENT_SERVER_DEFAULT,
        fusedGgufDequantKernel: FUSED_GGUF_DEQUANT_KERNEL_SERVER_DEFAULT,
        vaeMode: VAE_MODE_DEFAULT,
        keepResidentEmbeddings: KEEP_RESIDENT_EMBEDDINGS_SERVER_DEFAULT,
        vram16Mode: VRAM16_MODE_SERVER_DEFAULT,
        piH3: PI_H3_DEFAULT,
        solVae: SOL_VAE_SERVER_DEFAULT,
        keepReferenceLatents: KEEP_REFERENCE_LATENTS_SERVER_DEFAULT,
        keepTextConditioning: KEEP_TEXT_CONDITIONING_SERVER_DEFAULT,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: EMBED_MP4_METADATA_SERVER_DEFAULT,
      });
    });

    act(() => result.current.setAttentionBackend("sdpa"));
    expect(result.current.acceleration.attentionBackend).toBe("sdpa");
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sdpa",
        blockSwapPrefetch: BLOCK_SWAP_PREFETCH_SERVER_DEFAULT,
        keepResident: KEEP_RESIDENT_SERVER_DEFAULT,
        fusedGgufDequantKernel: FUSED_GGUF_DEQUANT_KERNEL_SERVER_DEFAULT,
        vaeMode: VAE_MODE_DEFAULT,
        keepResidentEmbeddings: KEEP_RESIDENT_EMBEDDINGS_SERVER_DEFAULT,
        vram16Mode: VRAM16_MODE_SERVER_DEFAULT,
        piH3: PI_H3_DEFAULT,
        solVae: SOL_VAE_SERVER_DEFAULT,
        keepReferenceLatents: KEEP_REFERENCE_LATENTS_SERVER_DEFAULT,
        keepTextConditioning: KEEP_TEXT_CONDITIONING_SERVER_DEFAULT,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: EMBED_MP4_METADATA_SERVER_DEFAULT,
      });
    });
  });

  it("setBlockSwapPrefetch updates state, writes through, and does not disturb attentionBackend", async () => {
    const { result } = renderHook(() => useAccelerationSettings());

    act(() => result.current.setAttentionBackend("sage"));
    act(() => result.current.setBlockSwapPrefetch(true));

    expect(result.current.acceleration.blockSwapPrefetch).toBe(true);
    expect(result.current.acceleration.attentionBackend).toBe("sage");
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sage",
        blockSwapPrefetch: true,
        keepResident: KEEP_RESIDENT_SERVER_DEFAULT,
        fusedGgufDequantKernel: FUSED_GGUF_DEQUANT_KERNEL_SERVER_DEFAULT,
        vaeMode: VAE_MODE_DEFAULT,
        keepResidentEmbeddings: KEEP_RESIDENT_EMBEDDINGS_SERVER_DEFAULT,
        vram16Mode: VRAM16_MODE_SERVER_DEFAULT,
        piH3: PI_H3_DEFAULT,
        solVae: SOL_VAE_SERVER_DEFAULT,
        keepReferenceLatents: KEEP_REFERENCE_LATENTS_SERVER_DEFAULT,
        keepTextConditioning: KEEP_TEXT_CONDITIONING_SERVER_DEFAULT,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: EMBED_MP4_METADATA_SERVER_DEFAULT,
      });
    });

    act(() => result.current.setBlockSwapPrefetch(false));
    expect(result.current.acceleration.blockSwapPrefetch).toBe(false);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sage",
        blockSwapPrefetch: false,
        keepResident: KEEP_RESIDENT_SERVER_DEFAULT,
        fusedGgufDequantKernel: FUSED_GGUF_DEQUANT_KERNEL_SERVER_DEFAULT,
        vaeMode: VAE_MODE_DEFAULT,
        keepResidentEmbeddings: KEEP_RESIDENT_EMBEDDINGS_SERVER_DEFAULT,
        vram16Mode: VRAM16_MODE_SERVER_DEFAULT,
        piH3: PI_H3_DEFAULT,
        solVae: SOL_VAE_SERVER_DEFAULT,
        keepReferenceLatents: KEEP_REFERENCE_LATENTS_SERVER_DEFAULT,
        keepTextConditioning: KEEP_TEXT_CONDITIONING_SERVER_DEFAULT,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: EMBED_MP4_METADATA_SERVER_DEFAULT,
      });
    });
  });

  it("restores a persisted blockSwapPrefetch across remount", async () => {
    const { result, unmount } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setBlockSwapPrefetch(true));
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).blockSwapPrefetch).toBe(true);
    });
    unmount();

    const { result: result2 } = renderHook(() => useAccelerationSettings());
    expect(result2.current.acceleration.blockSwapPrefetch).toBe(true);
  });

  it("restores a persisted keepResident=true from the JSON form", () => {
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({ attentionBackend: "sdpa", blockSwapPrefetch: true, keepResident: true }),
    );
    const { result } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.keepResident).toBe(true);
    expect(result.current.acceleration.attentionBackend).toBe("sdpa");
  });

  it("setKeepResident updates state, writes through, and does not disturb the other two", async () => {
    const { result } = renderHook(() => useAccelerationSettings());

    act(() => result.current.setAttentionBackend("sage"));
    act(() => result.current.setKeepResident(true));

    expect(result.current.acceleration.keepResident).toBe(true);
    expect(result.current.acceleration.attentionBackend).toBe("sage");
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sage",
        blockSwapPrefetch: true,
        keepResident: true,
        fusedGgufDequantKernel: FUSED_GGUF_DEQUANT_KERNEL_SERVER_DEFAULT,
        vaeMode: VAE_MODE_DEFAULT,
        keepResidentEmbeddings: KEEP_RESIDENT_EMBEDDINGS_SERVER_DEFAULT,
        vram16Mode: VRAM16_MODE_SERVER_DEFAULT,
        piH3: PI_H3_DEFAULT,
        solVae: SOL_VAE_SERVER_DEFAULT,
        keepReferenceLatents: KEEP_REFERENCE_LATENTS_SERVER_DEFAULT,
        keepTextConditioning: KEEP_TEXT_CONDITIONING_SERVER_DEFAULT,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: EMBED_MP4_METADATA_SERVER_DEFAULT,
      });
    });

    act(() => result.current.setKeepResident(false));
    expect(result.current.acceleration.keepResident).toBe(false);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sage",
        blockSwapPrefetch: true,
        keepResident: false,
        fusedGgufDequantKernel: FUSED_GGUF_DEQUANT_KERNEL_SERVER_DEFAULT,
        vaeMode: VAE_MODE_DEFAULT,
        keepResidentEmbeddings: KEEP_RESIDENT_EMBEDDINGS_SERVER_DEFAULT,
        vram16Mode: VRAM16_MODE_SERVER_DEFAULT,
        piH3: PI_H3_DEFAULT,
        solVae: SOL_VAE_SERVER_DEFAULT,
        keepReferenceLatents: KEEP_REFERENCE_LATENTS_SERVER_DEFAULT,
        keepTextConditioning: KEEP_TEXT_CONDITIONING_SERVER_DEFAULT,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: EMBED_MP4_METADATA_SERVER_DEFAULT,
      });
    });
  });

  // §1-10 (2026-08-03): what the hook EXPOSES is the effective object, what it
  // STORES is the raw choice — the split that lets the panel grey the toggle
  // out without losing the setting.
  it("exposes keepResident folded to false while prefetch is off, but still persists the stored true", async () => {
    const { result } = renderHook(() => useAccelerationSettings());

    act(() => result.current.setKeepResident(true));
    act(() => result.current.setBlockSwapPrefetch(false));

    expect(result.current.acceleration.keepResident).toBe(false);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).keepResident).toBe(true);
    });

    // Prefetch back on: the stored choice becomes effective again by itself.
    act(() => result.current.setBlockSwapPrefetch(true));
    expect(result.current.acceleration.keepResident).toBe(true);
  });

  it("folds keepResident to false when /status reports prefetch unavailable, and back when it does not", () => {
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({ attentionBackend: "sdpa", blockSwapPrefetch: true, keepResident: true }),
    );
    const unavailable = renderHook(() => useAccelerationSettings(false));
    expect(unavailable.result.current.acceleration.keepResident).toBe(false);
    // Only keep-resident folds — the prefetch choice itself is untouched.
    expect(unavailable.result.current.acceleration.blockSwapPrefetch).toBe(true);

    // `null` is UNKNOWN, not unavailable (the default when no status is given).
    expect(renderHook(() => useAccelerationSettings(null)).result.current.acceleration.keepResident).toBe(true);
    expect(renderHook(() => useAccelerationSettings(true)).result.current.acceleration.keepResident).toBe(true);
  });

  it("restores a persisted keepResident across remount", async () => {
    const { result, unmount } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setKeepResident(true));
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).keepResident).toBe(true);
    });
    unmount();

    const { result: result2 } = renderHook(() => useAccelerationSettings());
    expect(result2.current.acceleration.keepResident).toBe(true);
  });

  it("leaves vaeMode at its default while nothing touches it", () => {
    const { result } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setAttentionBackend("sage"));
    act(() => result.current.setBlockSwapPrefetch(true));
    act(() => result.current.setKeepResident(true));
    act(() => result.current.setFusedGgufDequantKernel(true));
    expect(result.current.acceleration.vaeMode).toBe(VAE_MODE_DEFAULT);
  });

  // §1-11 (2026-08-04): the fourth persisted field. Unlike keep-resident it is
  // folded by nothing — what is stored is what every reader sees.
  it("restores a persisted fusedGgufDequantKernel=true from the JSON form", () => {
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({ attentionBackend: "sdpa", blockSwapPrefetch: true, fusedGgufDequantKernel: true }),
    );
    const { result } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.fusedGgufDequantKernel).toBe(true);
    expect(result.current.acceleration.attentionBackend).toBe("sdpa");
  });

  it("setFusedGgufDequantKernel updates state, writes through, and does not disturb the other three", async () => {
    const { result } = renderHook(() => useAccelerationSettings());

    act(() => result.current.setAttentionBackend("sage"));
    act(() => result.current.setKeepResident(true));
    act(() => result.current.setFusedGgufDequantKernel(true));

    expect(result.current.acceleration.fusedGgufDequantKernel).toBe(true);
    expect(result.current.acceleration.attentionBackend).toBe("sage");
    expect(result.current.acceleration.keepResident).toBe(true);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sage",
        blockSwapPrefetch: true,
        keepResident: true,
        fusedGgufDequantKernel: true,
        vaeMode: VAE_MODE_DEFAULT,
        keepResidentEmbeddings: KEEP_RESIDENT_EMBEDDINGS_SERVER_DEFAULT,
        vram16Mode: VRAM16_MODE_SERVER_DEFAULT,
        piH3: PI_H3_DEFAULT,
        solVae: SOL_VAE_SERVER_DEFAULT,
        keepReferenceLatents: KEEP_REFERENCE_LATENTS_SERVER_DEFAULT,
        keepTextConditioning: KEEP_TEXT_CONDITIONING_SERVER_DEFAULT,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: EMBED_MP4_METADATA_SERVER_DEFAULT,
      });
    });

    act(() => result.current.setFusedGgufDequantKernel(false));
    expect(result.current.acceleration.fusedGgufDequantKernel).toBe(false);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).fusedGgufDequantKernel).toBe(false);
    });
  });

  it("is NOT folded by prefetch being off — it is an independent toggle (unlike keep-resident)", () => {
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({
        attentionBackend: "sdpa",
        blockSwapPrefetch: false,
        keepResident: true,
        fusedGgufDequantKernel: true,
      }),
    );
    // Prefetch off locally AND reported unavailable by /status: keep-resident
    // folds to false, the fused kernel does not budge.
    const { result } = renderHook(() => useAccelerationSettings(false));
    expect(result.current.acceleration.keepResident).toBe(false);
    expect(result.current.acceleration.fusedGgufDequantKernel).toBe(true);
  });

  it("restores a persisted fusedGgufDequantKernel across remount", async () => {
    const { result, unmount } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setFusedGgufDequantKernel(true));
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).fusedGgufDequantKernel).toBe(true);
    });
    unmount();

    const { result: result2 } = renderHook(() => useAccelerationSettings());
    expect(result2.current.acceleration.fusedGgufDequantKernel).toBe(true);
  });

  // §52 (2026-08-05): the fifth persisted field — PrunaVAED. Like the fused
  // kernel and unlike keep-resident it is folded by nothing.
  it("restores a persisted vaeMode from the JSON form", () => {
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({ attentionBackend: "sdpa", blockSwapPrefetch: true, vaeMode: "prune_vaed" }),
    );
    const { result } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.vaeMode).toBe("prune_vaed");
    expect(result.current.acceleration.attentionBackend).toBe("sdpa");
  });

  it("setVaeMode updates state, writes through, and does not disturb the other five", async () => {
    const { result } = renderHook(() => useAccelerationSettings());

    act(() => result.current.setAttentionBackend("sage"));
    act(() => result.current.setKeepResident(true));
    act(() => result.current.setVaeMode("prune_vaed"));

    expect(result.current.acceleration.vaeMode).toBe("prune_vaed");
    expect(result.current.acceleration.attentionBackend).toBe("sage");
    expect(result.current.acceleration.keepResident).toBe(true);
    expect(result.current.acceleration.fusedGgufDequantKernel).toBe(FUSED_GGUF_DEQUANT_KERNEL_SERVER_DEFAULT);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sage",
        blockSwapPrefetch: true,
        keepResident: true,
        fusedGgufDequantKernel: FUSED_GGUF_DEQUANT_KERNEL_SERVER_DEFAULT,
        vaeMode: "prune_vaed",
        keepResidentEmbeddings: KEEP_RESIDENT_EMBEDDINGS_SERVER_DEFAULT,
        vram16Mode: VRAM16_MODE_SERVER_DEFAULT,
        piH3: PI_H3_DEFAULT,
        solVae: SOL_VAE_SERVER_DEFAULT,
        keepReferenceLatents: KEEP_REFERENCE_LATENTS_SERVER_DEFAULT,
        keepTextConditioning: KEEP_TEXT_CONDITIONING_SERVER_DEFAULT,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: EMBED_MP4_METADATA_SERVER_DEFAULT,
      });
    });

    act(() => result.current.setVaeMode("default"));
    expect(result.current.acceleration.vaeMode).toBe("default");
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).vaeMode).toBe("default");
    });
  });

  // 台帳 §3-114 (2026-09-03): the sixth persisted field. Like the fused kernel
  // and the VAE row, and UNLIKE the keep-resident field it is named after, it is
  // folded by nothing — what is stored is what every reader sees.
  it("restores a persisted keepResidentEmbeddings=true from the JSON form", () => {
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({ attentionBackend: "sdpa", blockSwapPrefetch: true, keepResidentEmbeddings: true }),
    );
    const { result } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.keepResidentEmbeddings).toBe(true);
    expect(result.current.acceleration.attentionBackend).toBe("sdpa");
  });

  it("setKeepResidentEmbeddings updates state, writes through, and does not disturb the other five", async () => {
    const { result } = renderHook(() => useAccelerationSettings());

    act(() => result.current.setAttentionBackend("sage"));
    act(() => result.current.setKeepResident(true));
    act(() => result.current.setKeepResidentEmbeddings(true));

    expect(result.current.acceleration.keepResidentEmbeddings).toBe(true);
    expect(result.current.acceleration.attentionBackend).toBe("sage");
    expect(result.current.acceleration.keepResident).toBe(true);
    expect(result.current.acceleration.vaeMode).toBe(VAE_MODE_DEFAULT);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sage",
        blockSwapPrefetch: true,
        keepResident: true,
        fusedGgufDequantKernel: FUSED_GGUF_DEQUANT_KERNEL_SERVER_DEFAULT,
        vaeMode: VAE_MODE_DEFAULT,
        keepResidentEmbeddings: true,
        vram16Mode: VRAM16_MODE_SERVER_DEFAULT,
        piH3: PI_H3_DEFAULT,
        solVae: SOL_VAE_SERVER_DEFAULT,
        keepReferenceLatents: KEEP_REFERENCE_LATENTS_SERVER_DEFAULT,
        keepTextConditioning: KEEP_TEXT_CONDITIONING_SERVER_DEFAULT,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: EMBED_MP4_METADATA_SERVER_DEFAULT,
      });
    });

    act(() => result.current.setKeepResidentEmbeddings(false));
    expect(result.current.acceleration.keepResidentEmbeddings).toBe(false);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).keepResidentEmbeddings).toBe(false);
    });
  });

  it("keepResidentEmbeddings is NOT folded by prefetch being off — an independent toggle", () => {
    // The distinction that matters, since the two rows share a name:
    // `keepResident` is folded down while prefetch is off (§1-10), and this one
    // is a switch over a different object on a different engine, with no such
    // pairing to honour.
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({
        attentionBackend: "sdpa",
        blockSwapPrefetch: false,
        keepResident: true,
        keepResidentEmbeddings: true,
      }),
    );
    const { result } = renderHook(() => useAccelerationSettings(false));
    expect(result.current.acceleration.keepResident).toBe(false);
    expect(result.current.acceleration.keepResidentEmbeddings).toBe(true);
  });

  it("vaeMode is NOT folded by prefetch being off — an independent toggle", () => {
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({
        attentionBackend: "sdpa",
        blockSwapPrefetch: false,
        keepResident: true,
        vaeMode: "prune_vaed",
      }),
    );
    const { result } = renderHook(() => useAccelerationSettings(false));
    expect(result.current.acceleration.keepResident).toBe(false);
    expect(result.current.acceleration.vaeMode).toBe("prune_vaed");
  });

  it("restores a persisted vaeMode across remount", async () => {
    const { result, unmount } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setVaeMode("prune_vaed"));
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).vaeMode).toBe("prune_vaed");
    });
    unmount();

    const { result: result2 } = renderHook(() => useAccelerationSettings());
    expect(result2.current.acceleration.vaeMode).toBe("prune_vaed");
  });

  // §3-135: the seventh entry point into the same state — not a user action but
  // the cleanup `AppShell` runs when the loaded base model HIDES a Settings row.
  it("resetToServerDefaults moves the named field back AND writes that through to localStorage", async () => {
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({ attentionBackend: "sage", blockSwapPrefetch: true, vaeMode: "prune_vaed" }),
    );
    const { result } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.vaeMode).toBe("prune_vaed");

    act(() => result.current.resetToServerDefaults(["vaeMode"]));

    expect(result.current.acceleration.vaeMode).toBe(VAE_MODE_DEFAULT);
    // Persisting it is the point: leaving the reset in memory only would bring
    // `prune_vaed` straight back on the next reload of a base model that 422s it.
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sage",
        blockSwapPrefetch: true,
        keepResident: KEEP_RESIDENT_SERVER_DEFAULT,
        fusedGgufDequantKernel: FUSED_GGUF_DEQUANT_KERNEL_SERVER_DEFAULT,
        vaeMode: VAE_MODE_DEFAULT,
        keepResidentEmbeddings: KEEP_RESIDENT_EMBEDDINGS_SERVER_DEFAULT,
        vram16Mode: VRAM16_MODE_SERVER_DEFAULT,
        piH3: PI_H3_DEFAULT,
        solVae: SOL_VAE_SERVER_DEFAULT,
        keepReferenceLatents: KEEP_REFERENCE_LATENTS_SERVER_DEFAULT,
        keepTextConditioning: KEEP_TEXT_CONDITIONING_SERVER_DEFAULT,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: EMBED_MP4_METADATA_SERVER_DEFAULT,
      });
    });
  });

  // §3-164: the Settings panel's Output row shares this store.
  it("setEmbedMp4Metadata updates state, writes through, and survives a remount", async () => {
    const { result, unmount } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.embedMp4Metadata).toBe(true);

    act(() => result.current.setEmbedMp4Metadata(false));

    expect(result.current.acceleration.embedMp4Metadata).toBe(false);
    expect(result.current.acceleration.attentionBackend).toBe(ATTENTION_BACKEND_DEFAULT);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).embedMp4Metadata).toBe(false);
    });
    unmount();

    const { result: result2 } = renderHook(() => useAccelerationSettings());
    expect(result2.current.acceleration.embedMp4Metadata).toBe(false);
  });

  // 台帳 §1-101: VRAM 16GB mode, persisted from its first day.
  it("setVram16Mode updates state, writes through, and survives a remount", async () => {
    const { result, unmount } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.vram16Mode).toBe(VRAM16_MODE_SERVER_DEFAULT);

    act(() => result.current.setVram16Mode(false));

    expect(result.current.acceleration.vram16Mode).toBe(false);
    expect(result.current.acceleration.attentionBackend).toBe(ATTENTION_BACKEND_DEFAULT);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).vram16Mode).toBe(false);
    });
    unmount();

    const { result: result2 } = renderHook(() => useAccelerationSettings());
    expect(result2.current.acceleration.vram16Mode).toBe(false);
  });

  // Ruling 107 / 2026-11-24: the "Fast VAE" row's one setter writes pi-H3
  // and Sol together, persisted from their first day.
  it("setFastVae (a pi-H3 choice) updates state, writes through, and survives a remount", async () => {
    const { result, unmount } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.piH3).toBe("off");
    expect(result.current.acceleration.solVae).toBe(false);

    act(() => result.current.setFastVae("4steps"));

    expect(result.current.acceleration.piH3).toBe("4steps");
    expect(result.current.acceleration.solVae).toBe(false);
    expect(result.current.acceleration.vram16Mode).toBe(VRAM16_MODE_SERVER_DEFAULT);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).piH3).toBe("4steps");
    });
    unmount();

    const { result: result2 } = renderHook(() => useAccelerationSettings());
    expect(result2.current.acceleration.piH3).toBe("4steps");

    act(() => result2.current.setFastVae("2steps"));
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).piH3).toBe("2steps");
    });
  });

  // Ruling 118: the two v1.5 choices go through the same setter and survive a
  // remount the same way.
  it("setFastVae (a v1.5 choice) updates state, writes through, and survives a remount", async () => {
    const { result, unmount } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setFastVae("v15_4steps"));
    expect(result.current.acceleration.piH3).toBe("v15_4steps");
    expect(result.current.acceleration.solVae).toBe(false);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).piH3).toBe("v15_4steps");
    });
    unmount();

    const { result: result2 } = renderHook(() => useAccelerationSettings());
    expect(result2.current.acceleration.piH3).toBe("v15_4steps");

    act(() => result2.current.setFastVae("sol"));
    act(() => result2.current.setFastVae("v15_2steps"));
    expect(result2.current.acceleration.piH3).toBe("v15_2steps");
    expect(result2.current.acceleration.solVae).toBe(false);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).piH3).toBe("v15_2steps");
    });
  });

  it("setFastVae(\"sol\") turns pi-H3 off and Sol on, persisted across a remount", async () => {
    const { result, unmount } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setFastVae("4steps"));
    act(() => result.current.setFastVae("sol"));

    expect(result.current.acceleration.piH3).toBe("off");
    expect(result.current.acceleration.solVae).toBe(true);
    await waitFor(() => {
      const stored = JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!);
      expect(stored.piH3).toBe("off");
      expect(stored.solVae).toBe(true);
    });
    unmount();

    const { result: result2 } = renderHook(() => useAccelerationSettings());
    expect(result2.current.acceleration.piH3).toBe("off");
    expect(result2.current.acceleration.solVae).toBe(true);
  });

  it("setFastVae from Sol to a pi-H3 choice or Off turns Sol off — the pair never forms", () => {
    const { result } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setFastVae("sol"));
    act(() => result.current.setFastVae("2steps"));
    expect(result.current.acceleration.piH3).toBe("2steps");
    expect(result.current.acceleration.solVae).toBe(false);

    act(() => result.current.setFastVae("sol"));
    act(() => result.current.setFastVae("off"));
    expect(result.current.acceleration.piH3).toBe("off");
    expect(result.current.acceleration.solVae).toBe(false);
  });

  it("resetToServerDefaults([\"solVae\"]) writes Sol back to off and persists it", async () => {
    const { result } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setFastVae("sol"));
    act(() => result.current.resetToServerDefaults(["solVae"]));
    expect(result.current.acceleration.solVae).toBe(false);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).solVae).toBe(false);
    });
  });

  it("resetToServerDefaults([\"piH3\"]) writes pi-H3 back to off and persists it", async () => {
    const { result } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setFastVae("2steps"));
    act(() => result.current.resetToServerDefaults(["piH3"]));
    expect(result.current.acceleration.piH3).toBe("off");
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).piH3).toBe("off");
    });
    // A v1.5 choice is written back the same way (the LTX feature-scope reset).
    act(() => result.current.setFastVae("v15_2steps"));
    act(() => result.current.resetToServerDefaults(["piH3"]));
    expect(result.current.acceleration.piH3).toBe("off");
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).piH3).toBe("off");
    });
  });

  // 台帳 §1-297: keep reference latents resident, persisted from its first day.
  it("setKeepReferenceLatents updates state, writes through, and survives a remount", async () => {
    const { result, unmount } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.keepReferenceLatents).toBe(KEEP_REFERENCE_LATENTS_SERVER_DEFAULT);

    act(() => result.current.setKeepReferenceLatents(true));

    expect(result.current.acceleration.keepReferenceLatents).toBe(true);
    // Does not disturb the neighbouring H3 rows.
    expect(result.current.acceleration.vram16Mode).toBe(VRAM16_MODE_SERVER_DEFAULT);
    expect(result.current.acceleration.solVae).toBe(SOL_VAE_SERVER_DEFAULT);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).keepReferenceLatents).toBe(true);
    });
    unmount();

    const { result: result2 } = renderHook(() => useAccelerationSettings());
    expect(result2.current.acceleration.keepReferenceLatents).toBe(true);
  });

  // 台帳 §1-298: text encoder conditioning cache, persisted from its first day.
  it("setKeepTextConditioning updates state, writes through, and survives a remount", async () => {
    const { result, unmount } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.keepTextConditioning).toBe(KEEP_TEXT_CONDITIONING_SERVER_DEFAULT);

    act(() => result.current.setKeepTextConditioning(true));

    expect(result.current.acceleration.keepTextConditioning).toBe(true);
    // Independent of the reference-latents row and the other H3 rows.
    expect(result.current.acceleration.keepReferenceLatents).toBe(KEEP_REFERENCE_LATENTS_SERVER_DEFAULT);
    expect(result.current.acceleration.vram16Mode).toBe(VRAM16_MODE_SERVER_DEFAULT);
    expect(result.current.acceleration.solVae).toBe(SOL_VAE_SERVER_DEFAULT);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).keepTextConditioning).toBe(true);
    });
    unmount();

    const { result: result2 } = renderHook(() => useAccelerationSettings());
    expect(result2.current.acceleration.keepTextConditioning).toBe(true);
    expect(result2.current.acceleration.keepReferenceLatents).toBe(false);
  });

  it("the two memory settings change independently and persist independently", async () => {
    const { result } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setKeepReferenceLatents(true));
    act(() => result.current.setKeepTextConditioning(true));
    act(() => result.current.setKeepReferenceLatents(false));
    expect(result.current.acceleration.keepReferenceLatents).toBe(false);
    expect(result.current.acceleration.keepTextConditioning).toBe(true);
    await waitFor(() => {
      const stored = JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!);
      expect(stored.keepReferenceLatents).toBe(false);
      expect(stored.keepTextConditioning).toBe(true);
    });
  });

  it("resetToServerDefaults([\"keepTextConditioning\"]) writes it back to off, persists it, and leaves keepReferenceLatents", async () => {
    const { result } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setKeepReferenceLatents(true));
    act(() => result.current.setKeepTextConditioning(true));
    act(() => result.current.resetToServerDefaults(["keepTextConditioning"]));
    expect(result.current.acceleration.keepTextConditioning).toBe(false);
    expect(result.current.acceleration.keepReferenceLatents).toBe(true);
    await waitFor(() => {
      const stored = JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!);
      expect(stored.keepTextConditioning).toBe(false);
      expect(stored.keepReferenceLatents).toBe(true);
    });
  });

  // 台帳 §1-303: text encoder combined read, persisted from its first day.
  it("setTeCombinedRead updates state, writes through, and survives a remount", async () => {
    const { result, unmount } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.teCombinedRead).toBe(TE_COMBINED_READ_SERVER_DEFAULT);

    act(() => result.current.setTeCombinedRead(true));

    expect(result.current.acceleration.teCombinedRead).toBe(true);
    // Independent of the conditioning-cache row and the other H3 rows.
    expect(result.current.acceleration.keepTextConditioning).toBe(KEEP_TEXT_CONDITIONING_SERVER_DEFAULT);
    expect(result.current.acceleration.keepReferenceLatents).toBe(KEEP_REFERENCE_LATENTS_SERVER_DEFAULT);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).teCombinedRead).toBe(true);
    });
    unmount();

    const { result: result2 } = renderHook(() => useAccelerationSettings());
    expect(result2.current.acceleration.teCombinedRead).toBe(true);
    expect(result2.current.acceleration.keepTextConditioning).toBe(false);
  });

  it("resetToServerDefaults([\"teCombinedRead\"]) writes it back to off, persists it, and leaves keepTextConditioning", async () => {
    const { result } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setKeepTextConditioning(true));
    act(() => result.current.setTeCombinedRead(true));
    act(() => result.current.resetToServerDefaults(["teCombinedRead"]));
    expect(result.current.acceleration.teCombinedRead).toBe(false);
    expect(result.current.acceleration.keepTextConditioning).toBe(true);
    await waitFor(() => {
      const stored = JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!);
      expect(stored.teCombinedRead).toBe(false);
      expect(stored.keepTextConditioning).toBe(true);
    });
  });

  it("resetToServerDefaults([\"keepReferenceLatents\"]) writes it back to off and persists it", async () => {
    const { result } = renderHook(() => useAccelerationSettings());
    act(() => result.current.setKeepReferenceLatents(true));
    act(() => result.current.resetToServerDefaults(["keepReferenceLatents"]));
    expect(result.current.acceleration.keepReferenceLatents).toBe(false);
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).keepReferenceLatents).toBe(false);
    });
  });

  it("a stored JSON blob written before §3-164 (no embedMp4Metadata key) reads back as the default (on)", () => {
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({ attentionBackend: "sage", blockSwapPrefetch: true, keepResidentEmbeddings: true }),
    );
    const { result } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.embedMp4Metadata).toBe(EMBED_MP4_METADATA_SERVER_DEFAULT);
    expect(result.current.acceleration.attentionBackend).toBe("sage");
  });

  it("the pre-2026-08-01 bare backend string reads back with embedMp4Metadata at its default", () => {
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, "sage");
    const { result } = renderHook(() => useAccelerationSettings());
    expect(result.current.acceleration.embedMp4Metadata).toBe(EMBED_MP4_METADATA_SERVER_DEFAULT);
  });

  it("resetToServerDefaults on a field already at its default keeps the SAME object (no re-render)", () => {
    // The effect that calls this is allowed to re-fire on any rebuilt field
    // list, so the no-op path must not hand consumers a new object — every
    // reader of `acceleration` takes it as a dependency.
    let renders = 0;
    const { result } = renderHook(() => {
      renders += 1;
      return useAccelerationSettings();
    });
    const before = result.current.acceleration;
    const rendersBefore = renders;

    act(() => result.current.resetToServerDefaults(["vaeMode", "keepResidentEmbeddings"]));

    expect(result.current.acceleration).toBe(before);
    expect(renders).toBe(rendersBefore);
  });
});
