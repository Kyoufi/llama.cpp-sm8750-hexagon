# llama.cpp-sm8750-hexagon

> **100% Qualcomm Hexagon V79 NPU (`HTP0`) inference engine for `Qwen4-35B-A3B` (text + `blk.40` MTP + `mmproj-F16` ViT vision) on Snapdragon 8 Elite (`SM8750` / Android Termux) — zero GPU usage, zero quality degradation vs Pure CPU.**

Tested on **RedMagic 10 Pro / 10S Pro (`NX789J`, Snapdragon 8 Elite `SM8750`, 24 GB LPDDR5X, Hexagon V79 HTP: 6 HVX threads, 1 HMX, 8 MB VTCM)** running Unsloth's dynamic 2-bit quant **`Qwen4-35B-A3B-UD-IQ2_XXS`** (`21.78 GiB`, `per_layer_token_embd.weight` lazy-`mmap`'d on disk/CPU) + **`Qwen4-35B-A3B-mmproj-F16.gguf`** (`858 MiB`) + built-in **`blk.40` MTP** speculative decoding (`n_max=1`, probabilistic).

---

## Highlights & Key Engineering Contributions

| PR | Area | What Changed & Impact |
|---|---|---|
| **[PR #1](https://github.com/Kyoufi/llama.cpp-sm8750-hexagon/pull/1)** | Toolchain & Correctness | Fixed `HEXAGON_Tools 21.0.04` `qf32` branch-PHI miscompile in `hvx-copy.h` (`2,625` ViT NaNs → `0` NaNs, `cos = 0.9967–0.9999`), odd-row guard in `hmx-utils.h`, per-file `-O2` pinning in `htp/CMakeLists.txt`, and `llama-quant.cpp` pass-through copy. |
| **[PR #2](https://github.com/Kyoufi/llama.cpp-sm8750-hexagon/pull/2)** | Graph & Server Opts | Unrolled `ple_conv1d` (`881 ms → <2 ms`), 8-entry LRU graph cache (`-13.8 ms/step` under MTP), skip `model.output` on MTP catch-up (`-5.3 ms/step`), zero-copy strided QSA `kpool` view (`-10.5 to -22.5 ms/tok` at 55K–118K), and NPU-friendly prompt batching. |
| **[PR #3](https://github.com/Kyoufi/llama.cpp-sm8750-hexagon/pull/3)** | Hybrid W8A8/FP16 | Added `GGML_HEXAGON_W8A8_ONLY` whitelist for optimal hybrid dispatch (`q4_K,q8_0,q6_K` with `GGML_HEXAGON_MM_FWHT=0`; keeps `IQ2_*`/`IQ3_XXS` on faster FP16 HMX, `+21.5 t/s` over all-W8A8). |
| **[PR #4](https://github.com/Kyoufi/llama.cpp-sm8750-hexagon/pull/4)** | Native `IQ2_XS` / `IQ2_S` / `IQ3_XXS` | Full 1:1 compact tiled repacking + V79 HVX/HMX kernels for Unsloth's dynamic quant types, zero-cycle HMX hardware column scale (`0x3000`/`0x3400`, removing 32 HVX ops/tile), 256× fewer VTCM LUT copies, and 4× faster `IQ3_XXS` nibble unpack. |
| **[PR #5](https://github.com/Kyoufi/llama.cpp-sm8750-hexagon/pull/5)** | MoE & MTP Verify | Flattened cross-expert HVX MoE decode with async DMA writeback (`9.73 → 7.95 ms`), pipelined `M=2..8` HVX verify (`92.4 → ~60 ms`, unlocking `18–20.7 t/s` MTP), and fused FP16-HMX `gate_exps + up_exps` activation sharing & DMA overlap. |
| **[PR #6](https://github.com/Kyoufi/llama.cpp-sm8750-hexagon/pull/6)** | Vision (`mmproj-F16`) | Enabled 16-aligned `F16`/`F32`/`BF16` tiled HMX padding (`4304 → 4320`, `k_valid = 4304`), speeding up all 27 ViT `ffn_down` layers **45.8×** (`3,248.7 ms → 70.9 ms`; `1280×720` encode `1,218 ms`, **30.3×** CPU). |
| **[PR #7](https://github.com/Kyoufi/llama.cpp-sm8750-hexagon/pull/7)** | `HTP-INT8-KV` & VTCM Tiling | Token-adjacent `272 B/head` (`D=256`) / `136 B/head` (`D=128`) INT8 KV with precomputed FP16 scales, `384 B` VTCM stride, full 8 MB VTCM `Br<=256` tiling (`+13.7%` on `Llama-3.2-3B`), and opt-in SageAttention (`GGML_HEXAGON_USE_SAGE=1`). |
| **[PR #8](https://github.com/Kyoufi/llama.cpp-sm8750-hexagon/pull/8)** | TileWeave O(1) QSA | Unified reuse-partitioned O(1) sparse QSA HMX kernel (`execute_flash_attn_tileweave_hmx`) with compact `[544, n_tokens]` `I32` pool masks (constant **`359.2 MiB`** compute buffer to `128K+`) and DMA-coherent O(1) `TOP_K_MASK(I32)`. |
| **[PR #9](https://github.com/Kyoufi/llama.cpp-sm8750-hexagon/pull/9)** | Launcher & Guide | Added `scripts/run-qwen4-unsloth-npu.sh` (with `--cache-ram 512` LMK cap) and `docs/hexagon-sm8750.md`. |

---

## Verified Performance (`Qwen4-35B-A3B`, 100% Hexagon V79 `HTP0`)

### 1. Text Prefill (`pp`) & Decode (`tg`) — Live Server (`UD-IQ2_XXS` + `mmproj-F16` + MTP `n_max=1` Probabilistic)
| Workload / Context | Prefill (`pp`) | Decode (`tg`) | MTP Accept | Compute Buffer |
|---|---:|---:|---:|---:|
| **Pure CPU Baseline (`-dev none -t 6`, no MTP)** | `~60 t/s` | `11.25 ± 1.65 t/s` | — | — |
| **4.5K real doc (`4,477` tok, `HTP0` + MTP)** | **`512.7–523.5 t/s`** | **`18.53–19.79 t/s`** | `91.9%` | `359.2 MiB` |
| **5.4K real doc (`5,370` tok, `HTP0` + MTP)** | **`538.9 t/s`** | **`19.38 t/s`** | `92.0%` | `359.2 MiB` |
| **10.2K real doc (`10,223` tok, `HTP0` + MTP)** | **`518.0–518.3 t/s`** | **`17.95–19.11 t/s`** | `85–90%` | `359.2 MiB` |
| **17.4K real doc (`17,431` tok, `HTP0` + MTP)** | **`502.5 t/s`** | **`18.27–19.23 t/s`** | `78.8–91.7%` | `359.2 MiB` |
| **Casual high-temp chat (`temp = 0.7–1.0`, MTP)** | **`512+ t/s`** | **`18.27–18.47 t/s`** | `73.8–76.3%` | `359.2 MiB` |
| **55.4K real diverse text (`-c 65536`, no MTP)** | **`492.3 t/s`** | **`15.24 t/s`** (`65.6 ms/tok`) | — | **`359.2 MiB`** |
| **115.5K real diverse text (`-c 131072`, no MTP)** | **`422.2 t/s`** | **`14.82 t/s`** (`67.5 ms/tok`, **`10.2×`** vs `1.45 t/s` orig) | — | **`359.2 MiB`** |

### 2. Multimodal Vision (`Qwen4-35B-A3B-mmproj-F16.gguf`, 100% `HTP0` vs Pure CPU)
| Resolution | Pure CPU (`-t 6`) | **Hexagon V79 `HTP0`** | Speedup vs CPU | NaNs | Cosine Sim vs CPU | End-to-End Prompt + MTP Decode |
|---|---:|---:|---:|---:|---:|---|
| `224×224` | `1,397.9 ms` | **`77.4 ms`** | `18.1×` | `0` | `0.999868` | — |
| `320×320` | `3,020.7 ms` | **`109.4 ms`** | `27.6×` | `0` | `0.996676` | `1.28 s` @ `5.4K` / **`20.66 t/s`** (`98%` accept) |
| `512×512` | `8,298.5 ms` | **`248.5 ms`** | `33.4×` | `0` | `0.998409` | `1.76 s` @ `5.4K` / **`19.40 t/s`** (`88%` accept) |
| `640×480` | `10,103.7 ms` | **`313.9 ms`** | `32.2×` | `0` | `0.999386` | — |
| `768×768` | `21,720.7 ms` | **`634.4 ms`** | `34.2×` | `0` | `0.999540` | `2.72 s` (`224.8 t/s`) / **`19.37 t/s`** |
| `1280×720` (`880` img tok) | `36,853.8 ms` | **`1,217.7 ms`** (`705.8 img_tok/s`) | **`30.3×`** | `0` | `0.999160` | `3.56 s` (`257.1 t/s`) / **`19.83 t/s`** |

---

## Quality Parity: Same GGUF on Pure CPU (`F16` KV) vs Hexagon V79 NPU (`HTP-INT8-KV`) vs Official Qwen API

### 1. Local NPU vs Pure CPU — Exact Same `Qwen4-35B-A3B-UD-IQ2_XXS` GGUF
- **Prefill KLD (`llama-perplexity --kl-divergence`, `-c 512 --chunks 2`, Pure CPU `PPL = 2.5145 ± 0.2141`):**
  - **Same top p:** **`95.490 ± 0.920 %`** | **RMS Δp:** **`2.396 ± 0.207 %`**
- **Direct IQ kernel unit tests (`MUL_MAT [256, 32]`, `HTP0` vs Pure CPU):**
  - `IQ2_XXS`: `rel_err = 0.00126` (`M=1`) / `0.00178` (`M=32`)
  - `IQ2_XS`: `rel_err = 0.00140` (`M=1`) / `0.00169` (`M=32`)
  - `IQ2_S`: `rel_err = 0.00145` (`M=1`) / `0.00167` (`M=32`)
  - `IQ3_XXS`: `rel_err = 0.00132` (`M=1`) / `0.00169` (`M=32`)

### 2. Full `M = 1` Decode Parity vs Official Alibaba Cloud / Qwen API (`qwen/qwen4-35b-a3b` via OpenRouter)
Teacher-forced next-token logprobs (`n_probs = 2000`, `0` missed tokens) across **6 domains × 128 tokens (`N = 768`, ancestral `temp = 1.0, top_p = 1.0`, `reasoning: off`)** comparing **Pure CPU (`F16` KV)** and **Hexagon V79 NPU (`HTP0`, `HTP-INT8-KV`)** on the exact same `Qwen4-35B-A3B-UD-IQ2_XXS` GGUF against the official Alibaba Cloud API (`PPL_API = 1.5905`, `top_logprobs = 5` covering `98.47%` probability mass):

| Domain (`N = 128` each) | Official API PPL | Pure CPU (`F16` KV) PPL | **NPU `HTP0` (`INT8` KV) PPL** | Pure CPU KLD (Top-5 / MC) | **NPU `HTP0` KLD (Top-5 / MC)** | Pure CPU Top-1 | **NPU `HTP0` Top-1** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Math (proof)** | `1.163` | `1.163` | **`1.175`** | `0.0654` / `0.0004` | **`0.0568` / `0.0106`** | `97.7%` | **`99.2%`** |
| **Coding (Python LRU)** | `1.128` | `1.225` | **`1.231`** | `0.0657` / `0.0820` | **`0.0691` / `0.0875`** | `96.1%` | **`96.1%`** |
| **Science (ATP bio)** | `1.329` | `1.532` | **`1.506`** | `0.2068` / `0.1416` | **`0.1887` / `0.1245`** | `85.9%` | **`86.7%`** |
| **Systems (`fork()` / VM)** | `2.180` | `2.698` | **`2.781`** | `0.1939` / `0.2132` | **`0.2157` / `0.2434`** | `83.6%` | **`82.0%`** |
| **Chinese (Transformer)** | `1.406` | `1.875` | **`1.848`** | `0.2333` / `0.2878` | **`0.2256` / `0.2731`** | `85.9%` | **`86.7%`** |
| **Creative (prose)** | `3.029` | `5.980` | **`5.987`** | `0.5906` / `0.6803` | **`0.5762` / `0.6815`** | `68.8%` | **`67.2%`** |
| **OVERALL (`N = 768`)** | **`1.5905`** | **`2.0102`** | **`2.0154`** | **`0.2259 ± 0.0170`** / `0.2342` | **`0.2220 ± 0.0163`** / `0.2368` | **`86.33%`** | **`86.33%`** |

- **RMS Δp vs Official API (`N = 768`):** Pure CPU `21.70%` vs Hexagon V79 NPU **`21.09%`** (API Top-1 in NPU Top-2: `94.27%`, Top-3: `96.35%`, Top-5: **`98.18%`**; median per-token KLD: `0.0208`; non-creative 5-domain mean KLD: **`0.151`** NPU vs **`0.153`** CPU).
- **Greedy suite (`temp = 0.0`, `N = 768`, NPU vs Official API):** API PPL `1.2191` → NPU `1.6650`, KLD (Top-5+Tail) `0.2458 ± 0.0219`, Top-1 `84.38%`, Top-5 `98.05%`.
- **Conclusion:** Hexagon V79 NPU (`HTP-INT8-KV` + custom HVX `IQ2`/`IQ3` + TileWeave O(1) + W8A8/FP16 hybrid HMX) introduces **zero measurable quality degradation** compared to Pure CPU (`F16` KV) on the exact same GGUF.

---

## Quickstart (Android / Termux on SM8750)

```bash
./scripts/run-qwen4-unsloth-npu.sh
```

See **[`docs/hexagon-sm8750.md`](docs/hexagon-sm8750.md)** for full Hexagon V79 hardware rules, `HEXAGON_Tools 21.0.04` build notes, and tuning flags.

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
