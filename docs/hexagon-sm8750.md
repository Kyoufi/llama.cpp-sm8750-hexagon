# `llama.cpp-sm8750-hexagon`: Qwen4-35B-A3B 100% NPU Engine on Snapdragon 8 Elite (Hexagon V79)

Production-verified `llama.cpp` fork optimized for running **Qwen4-35B-A3B** (including Unsloth dynamic 2-bit quants, built-in `blk.40` MTP speculative decoding, and `mmproj-F16` ViT vision) **100% natively on the Qualcomm Hexagon V79 HTP NPU** (`SM8750` / Snapdragon 8 Elite, Android/Termux, zero GPU thermal throttling, zero accuracy degradation).

## Target Hardware Profile
- **SoC:** Qualcomm Snapdragon 8 Elite (`SM8750` / `sun`), tested on RedMagic 10 Pro / 10S Pro (`NX789J`, 24 GB LPDDR5X).
- **NPU:** Hexagon V79 HTP (`domain=cdsp:3`, 6 HVX threads, 1 HMX, 8 MB VTCM, ~2112 MHz burst clock).
- **Memory Bandwidth:** `63.3 GB/s` peak LPDDR5X read (`~45–52 GB/s` sustained).

## Architectural Changes (PR Index)
1. **PR #1** — Fix `HEXAGON_Tools 21.0.04` `qf32` branch-PHI miscompile in `hvx-copy.h`, fix `hmx-utils.h` odd-row guard, pin `matmul-hmx-w8a8.c` + `gated-delta-net-ops.c` to `-O2` in `htp/CMakeLists.txt`, and allow pass-through copy in `llama-quant.cpp`.
2. **PR #2** — Eliminate NPU graph/server bottlenecks: unrolled `ple_conv1d` (`881 ms → <2 ms`), 8-entry LRU graph cache (`-13.8 ms/step` under MTP), zero-copy strided QSA indexer pool view (`-10.5 to -22.5 ms/tok` at 55K–118K), skip wasted `model.output` on MTP catch-up (`-5.3 ms/step`), and remove mid-prompt checkpoint splits.
3. **PR #3** — Add `GGML_HEXAGON_W8A8_ONLY` selective quant whitelist for optimal hybrid W8A8/FP16 HMX dispatch (`q4_K,q8_0,q6_K` with `GGML_HEXAGON_MM_FWHT=0`).
4. **PR #4** — Native V79 HVX + HMX support for **`IQ2_XS`**, **`IQ2_S`**, and **`IQ3_XXS`** (enabling Unsloth `UD-IQ2_XXS` 100% on `HTP0`), zero-cycle HMX hardware column scaling (`0x3000` / `0x3400`), 256× fewer VTCM LUT copies, and 4× faster `IQ3_XXS` HVX nibble unpack.
5. **PR #5** — Flatten cross-expert HVX MoE decode with hazard-free async DMA writeback, pipeline all 4 `M = 2..8` HVX verify kernels (`92.4 ms → ~60 ms`), and fuse FP16-HMX `gate_exps + up_exps` activation sharing & weight DMA overlap.
6. **PR #6** — Enable 16-aligned `F16`/`F32`/`BF16` tiled HMX padding (`K = 4304 → 4320`, `k_valid = 4304`), speeding up all 27 ViT `ffn_down` layers by **45.8×** (`3,248.7 ms → 70.9 ms`).
7. **PR #7** — Token-adjacent **`HTP-INT8-KV`** (`272 B/head` for `D=256`, `136 B/head` for `D=128`, precomputed FP16 scales, 384 B VTCM stride), `Br <= 256` VTCM tiling, and optional **SageAttention** (`GGML_HEXAGON_USE_SAGE=1`).
8. **PR #8** — Unified **TileWeave O(1) Sparse QSA** (`execute_flash_attn_tileweave_hmx`) with compact `[544, n_tokens]` `I32` pool+tail masks (constant **`359.2 MiB`** compute buffer up to 128K+) and DMA-coherent O(1) `TOP_K_MASK(I32)`.

## Critical Hexagon V79 Hardware & Toolchain Rules
- **VTCM Scalar Hazard:** VTCM (`8 MB`) is uncached for scalar loads/stores (~25–40 cycles vs ~1–3 cycles in L1D/L2-cached DDR). Keep scalar hash/sort/index metadata in L1D/L2-cached DDR.
- **DMA vs L2 Coherency:** HTP DMA bypasses L2 cache. Invalidate L2 (`qurt_mem_cache_clean(..., QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE)`) before scalar reads of DMA-written DDR, and write DMA-consumed outputs via DMA.
- **HVX Stack Limit:** `4 KB` per QuRT HVX worker thread; never place multi-KB scratch buffers on worker stacks.
- **`HEXAGON_Tools 21.0.04`:** `matmul-hmx-w8a8.c` and `gated-delta-net-ops.c` must remain at `-O2` (enforced in `htp/CMakeLists.txt`); all other 41 HTP kernels compile cleanly at `-O3`. Avoid `qf32` register PHIs across branches.

## Recommended Runtime Environment (`Qwen4-35B-A3B-UD-IQ2_XXS`)
```bash
./scripts/run-qwen4-unsloth-npu.sh
```
Key settings:
- `LLAMA_ATTN_ROT_DISABLE=1` + `-ctk q8_0 -ctv q8_0` (`HTP-INT8-KV`)
- `GGML_HEXAGON_MM_SELECT=3`, `GGML_HEXAGON_MM_FWHT=0`, `GGML_HEXAGON_W8A8_ONLY="q4_K,q8_0,q6_K"`
- `GGML_HEXAGON_FA_SELECT=2`, `GGML_HEXAGON_MBUF=1g`, `GGML_HEXAGON_OPPOLL=15`
- `-b 3584 -ub 1792 -t 6 -c 65536 --cache-ram 512` (cap `--cache-ram` on 24 GB Android devices to avoid LMK from recurrent-state checkpoint accumulation)
- `--spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-sampling probabilistic`
- `-mm ~/models/Qwen4-35B-A3B-mmproj-F16.gguf -mmdev HTP0` (`F16` mmproj is recommended over `BF16` because V79 HMX has no native BF16 hardware and converts BF16 → F16 during repacking)

## Verified Benchmarks (`Qwen4-35B-A3B-UD-IQ2_XXS` + `mmproj-F16` + MTP, `HTP0`)

### Text Prefill & Decode (Live Server)
| Context | Prefill Speed | Decode Speed (MTP `n_max=1`) | MTP Accept |
|---|---:|---:|---:|
| **4.5K (`4,477` tok)** | **`512.7–523.5 t/s`** | **`18.53–19.79 t/s`** | `91.9%` |
| **5.4K (`5,370` tok)** | **`538.9 t/s`** | **`19.38 t/s`** | `92.0%` |
| **10.2K (`10,223` tok)** | **`518.0–518.3 t/s`** | **`17.95–19.11 t/s`** | `85–90%` |
| **17.4K (`17,431` tok)** | **`502.5 t/s`** | **`18.27–19.23 t/s`** | `78.8–91.7%` |
| **55.4K–115.5K (`-c 131072`, no MTP)** | **`422–492 t/s`** | **`14.82–15.24 t/s`** | — (`359.2 MiB` compute buf) |

### Multimodal Vision (`Qwen4-35B-A3B-mmproj-F16.gguf`, `HTP0` vs Pure CPU)
| Resolution | `HTP0` Encode | Speedup vs CPU | NaNs | Cosine Sim vs CPU |
|---|---:|---:|---:|---:|
| `224×224` | **`77.4 ms`** | `18.1×` | `0` | `0.999868` |
| `320×320` | **`109.4 ms`** | `27.6×` | `0` | `0.996676` |
| `512×512` | **`248.5 ms`** | `33.4×` | `0` | `0.998409` |
| `640×480` | **`313.9 ms`** | `32.2×` | `0` | `0.999386` |
| `768×768` | **`634.4 ms`** | `34.2×` | `0` | `0.999540` |
| `1280×720` (`880` img tok) | **`1,217.7 ms`** (`705.8 img_tok/s`) | `30.3×` | `0` | `0.999160` |

### Quality Parity vs Pure CPU & Official Alibaba Cloud API (`qwen/qwen4-35b-a3b`, 768 `M=1` Decode Tokens across 6 Domains)
| Backend (`UD-IQ2_XXS`) | PPL (vs API `1.5905`) | KLD vs API (Top-5+Tail) | KLD vs API (Full-Vocab MC) | Top-1 Agreement | RMS Δp |
|---|---:|---:|---:|---:|---:|
| **Pure CPU (`F16` KV)** | `2.0102` | `0.2259 ± 0.0170` | `0.2342 ± 0.0279` | **`86.33%`** | `21.70%` |
| **Hexagon V79 NPU (`HTP-INT8-KV`)** | `2.0154` | **`0.2220 ± 0.0163`** | `0.2368 ± 0.0280` | **`86.33%`** | **`21.09%`** |
