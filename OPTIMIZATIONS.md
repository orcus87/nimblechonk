# NimbleChonk Optimizations

A complete technical reference of every compute, memory, storage, vision, and caching optimization implemented in NimbleChonk (`core/` + `handling/`).

---

## 1. GPU Compute & Quantization (`core/kernels/gpu/`)

- **Runtime GPU-Architecture Kernel Dispatch (`gpu/{blackwell,ada,ampere}`):** Separates architecture-tuned CUDA/NVRTC kernels by SM generation (`sm_120` Blackwell, `sm_89` Ada, `sm_86` Ampere) and selects optimal paths automatically at boot.
- **BF16 Tensor Core Layer-Major Prefill (`pexp.cpp` + `gemm_tc`):** Uses `mma.m16n8k16` BF16 Tensor Core GEMMs for MXFP4 routed experts plus coalesced `K_FP8`, `K_BF16`, and `K_P12` dense projections. Sustains **3,184 tok/s @ 33K** and **3,170 tok/s @ 66K** on RTX 5070 Ti 16 GB with **100% verbatim buried-needle recall**.
- **RHT-128 Blackwell NVFP4 GDP (`core.gdp_nvfp4: true`):** Applies a Random Hadamard Transform (block size 128) + NVFP4 quantization to Gated DeltaNet (`wqkvg`) dense projections while keeping `wo` in MXFP8. Delivers **100.00% (`256/256`) Top-1 agreement** and **`0.00034` median KLD** (`0.0027` mean KLD, `+0.20%` PPL) vs BF16 while freeing **~850 MiB VRAM** (~255 extra hot VRAM experts).
- **Optional RHT-64 6-bit Output Head (`core.head_q6`):** Compresses `lm_head` to 6.5 bpw (**99.61% Top-1**, **+720 MiB VRAM** freed — ideal for 12 GB GPUs).
- **Lossless 12-Bit BF16 Dense Packing (`core.pack12`):** Packs remaining BF16 dense weights with lossless 12-bit storage, trimming dense footprint without numerical drift.
- **Streaming-Aware MXFP4 Expert Kernels (`L2::evict_first` + Q8 `__dp4a`):** Hints GPU L2 eviction for one-shot streamed experts so hot dense weights and KV stay resident in L2, combined with single-launch sparse-column FFN (`ffn1` / `ffn_cols`).
- **Host-Gated CUDA Graphs & Doorbell Overlap (`graphs`, `bell`):** Eliminates per-layer CUDA launch overhead while overlapping CPU expert evaluation with GPU execution; removes all per-block `cuMemFree` synchronization stalls.

---

## 2. KV Cache & Long-Context Scaling (`512K` – `1M` Tokens)

- **Progressive GDDR7 FP8 K/V (`kv_fp8`, `kv_grow`, `iq_fp8`):** Allocates FP8 attention K/V and indexer caches progressively on demand (~165 MB at 32K, ~660 MB at 128K, reclaimed on reset) for full **3,184 tok/s** prefill throughput.
- **Optional Zero-Copy PCIe Host-Mapped K/V (`memory.kv_host_kv: true`):** Places FP8 K/V in pinned host memory mapped directly into CUDA address space (**0 MiB GPU K/V**, `0.000000` extra KLD) for 8–12 GB GPUs or 1M-token contexts.
- **DuoAttention Sink+Window KV Compaction (`memory.kv_window`, `kv_sink`):** Byte-exact D2D compaction bounding attention KV VRAM while preserving all 45 Gated DeltaNet recurrent states intact.

---

## 3. Exclusive 3-Tier Memory Paging, CPU SIMD & `io_uring` Storage

- **Exclusive VRAM / RAM / NVMe Tiering (`core/tier/`):** Every one of the 14,336 full native MXFP4 experts lives in at most one tier at a time (zero double-buffering), with asynchronous VRAM promotion/eviction, 6-layer routing lookahead, and post-ingest hottest-expert VRAM refill.
- **Native Linux `io_uring` + `O_DIRECT` Storage (`core/platform/win_compat.cpp`):** Asynchronous positional direct I/O bypassing the Linux page cache completely (**10.4–14.0 GiB/s** sustained NVMe read throughput, zero double-buffering or desktop stutter).
- **Compact Expert Arena (`experts2.ncx` + `.ncxmodel`):** Pre-compacted 16-size-class RAM arena packing ~7,987 experts into 23.4 GiB DDR5 (vs ~7,000 raw), evaluated via hardware **AVX-512 VNNI (`dpbusd`) / VBMI**.
- **256-Bit Compact Kernels (`core/kernels/cpu/{avxvnni,avx2}`):** The same compact records are evaluated directly, without expanding them, on CPUs without AVX-512: one 256-bit implementation built for **AVX-VNNI** (`vpdpbusd ymm`) and for plain **AVX2** (`vpmaddubsw` + `vpmaddwd`). Every scale unit is decoded once per task and shared by the inputs of a batch (MTP B=2 up to B=8). Results are bit-identical to the AVX-512 kernel's arithmetic (`build/t_compact`; `t_compact --file experts2.ncx` also prints the time per expert).
- **Hybrid CPU Scheduling:** On Intel P/E-core processors the engine thread runs on a P-core, and the last tasks of a call go only to threads that are free to run them.
- **Online EMA + IDF Active Topic Clustering (`topics-build`):** Runs asynchronously on a background worker thread (zero decode hot-path overhead) to pre-warm domain-specific experts from conversation topics.
- **Hard + Soft Resource Guardrails:** Enforces physical-core-only CPU caps (`cpu_hard_cap_pct` / `cpu_soft_cap_pct` via `/proc/loadavg`), NVML physical VRAM floor (`vram_reserve_hard_mb` / `soft`), and `/proc/meminfo` `MemAvailable` floors (`ram_reserve_hard_gib` / `soft`) so your desktop stays responsive.

---

## 4. Speculative Decoding & Certified Output Head

- **Two-Pass Certified BF16 Head (`head2`) + 2-Bit `draft_head`:** Mathematically lossless BF16 top-k/sampling certification with minimal VRAM overhead.
- **Built-in MTP B=2 Speculation (`core.mtp_spec`):** Keeps 192 hot MTP routed experts in 2-bit VRAM for **up to 213.4 tok/s** warm decode (**177.6 tok/s** on C++20 code).
- **Opt-In Quantized DFlash2 Multi-Token Drafter (`--dflash`):** Q8 `__dp4a` + CUDA-graphed block drafter (**0.91 ms/round**, `2.11×` speedup over v0, `cos=0.999997` GPU/CPU parity) with an automatic rolling SSD-miss bypass gate (`--dflash-miss-gate`).

---

## 5. Native Zero-VRAM CPU Vision (`core/vision/`)

- **30-Layer 1.67B Pixtral ViT on CPU (0 MiB GPU VRAM):** Runs PatchMerger + 30 ViT blocks + VisionLanguageAdapter entirely on physical CPU cores using **AVX-512 BF16 (`vdpbf16ps` 6×4 micro-kernel + `vcvtne2ps2bf16` + 16-wide polynomial softmax)** with an **AVX2 FMA** fallback — never evicts a single GPU expert slot.
- **Native Linux Image Decoding + LRU Embedding Cache:** Direct `libpng`, `libjpeg` (with EXIF orientation uprighting), `libwebp`, and BMP decoding + Catmull-Rom bicubic preprocessing + 8-entry content-hash LRU cache (`encode_image_cached`) with live per-layer telemetry (`state: "encoding_image"`).

---

## 6. 5-Tier Hybrid Radix Cache & NVMe Spillover (`handling/radix/`)

Improves agentic multi-turn **cache hit rate performance from 94% to 99.98%** using a 5-tier prefix & state hierarchy:

1. **Tier 1 — `msg-continue` (0 ms, 100% cached):** Appends only newly added messages without re-tokenizing history; resilient to stripped reasoning tokens and uses **semantic JSON comparison** for tool-call arguments (invariant to key order, whitespace, and `"" == "{}"`).
2. **Tier 1.25 — `radix-turn-rewind` (~5 ms):** Keeps a rolling history of recent turn anchors (`pre_gen_pos`). When a coding harness rewrites an unknown tool name (e.g. `websearch` → `web`) or mutates the last assistant turn, NimbleChonk rewinds **only that single turn** (~100–200 tokens) instead of cold-resetting 130K+ tokens.
3. **Tier 2 — `exact-prefix` (0 ms):** Live token-ID prefix match for raw completions and branch continuations.
4. **Tier 3 — Multi-Branch Compressed-Edge RAM Radix Trie (`radix-rewind`, ~5 ms):** Saves ~30.2 MB GDP mixer-state checkpoints at `"root"` (system + tools) and turn boundaries. Smart chain/LRU eviction protects `"root"`, branch forks, and the **3 freshest turns** (preventing linear-chain LIFO thrashing).
5. **Tier 1.5 / 3.5 — Identity-Checked Ancestor-Superseding NVMe Spillover (`nvme-msg-continue` / `nvme-radix`):** Spills full GDP + attention KV sessions to NVMe via `O_DIRECT` + CRC32C (~**0.6s** restore for 150K tokens). Validates 1 KB headers via `session_peek` at startup, compares NVMe depth against live RAM Trie so shorter disk snapshots never override deeper live state, and supersedes only shorter **plain token-prefix checkpoints**. Saved conversation snapshots are retained so divergent follow-ups remain restorable. Switching conversations saves the completed live chat even when it is shorter than `disk_min_tokens`; that threshold applies only to background/idle spills. The entry being restored is protected from supersession and LRU eviction, and an internal cold reset keeps the reusable RAM trie (the explicit cache-clear API still clears it). Multimodal entries persist image hashes/metadata; images in the new tail are encoded during restore.

---

## 7. Serving, API & Telemetry (`handling/api/` + `handling/web-svelte/`)

- **Modular C++20 Server (`http_proto`, `runtime`, `http_server`):** 12 unpinned HTTP worker threads off the engine core, `Expect: 100-continue`, chunked transfer decoding, streaming `StopFilter` holdback (zero stop-string leaks), intra-burst SSE delta coalescing, optional `server.api_key` auth, `POST /v1/tokenize`, `POST /api/cache/{spill,clear}`, and `GET /api/stats` JSON + `GET /api/events` SSE.
- **SvelteKit 5 Static Console:** 284 KB zero-dependency static bundle served directly from `nimblechonk serve` with live SSE telemetry, multimodal chat, Radix/NVMe cache inspector, and filterable log viewer.
