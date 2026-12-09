#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
BIN=/data/data/com.termux/files/home/llama.cpp/build-hex/bin
MODEL="${MODEL:-/data/data/com.termux/files/home/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
MMPROJ="${MMPROJ:-/data/data/com.termux/files/home/models/Qwen4-35B-A3B-mmproj-F16.gguf}"
MMPROJ_ON_DEMAND="${MMPROJ_ON_DEMAND:-0}"
MOE_IDLE_SEC="${MOE_IDLE_SEC:--1}"
CTX="${CTX:-65536}"
PORT="${PORT:-5001}"
SPEC_MAX="${SPEC_MAX:-1}"
SPEC_SAMPLING="${SPEC_SAMPLING:-probabilistic}"
CACHE_RAM="${CACHE_RAM:-512}"
CPU_MASK="${CPU_MASK:-}"       # Optional: e.g. CPU_MASK=0-5 to stay off 4.47 GHz Prime cores
CPU_POLL="${CPU_POLL:-}"       # Optional: e.g. CPU_POLL=0 to eliminate CPU worker spinning

export LD_LIBRARY_PATH="$BIN:/vendor/lib64:/system/lib64:$PREFIX/lib"
export ADSP_LIBRARY_PATH="$BIN;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/vendor/lib64/rfsa/adsp;/dsp"
export LLAMA_ATTN_ROT_DISABLE=1
export GGML_HEXAGON_MBUF="${GGML_HEXAGON_MBUF:-1g}"
export GGML_HEXAGON_OPPOLL="${GGML_HEXAGON_OPPOLL:-15}"
export GGML_HEXAGON_MM_SELECT=3
export GGML_HEXAGON_MM_FWHT=0
export GGML_HEXAGON_W8A8_ONLY="q4_K,q8_0,q6_K"
export GGML_HEXAGON_FA_SELECT=2

EXTRA_ARGS=()
if [ -n "$MMPROJ" ] && [ "$MMPROJ" != "none" ] && [ -f "$MMPROJ" ]; then
  EXTRA_ARGS+=(-mm "$MMPROJ" -mmdev HTP0)
  if [ "$MMPROJ_ON_DEMAND" != "0" ]; then
    EXTRA_ARGS+=(--mmproj-on-demand)
  fi
fi
if [ "$MOE_IDLE_SEC" -ge 0 ]; then
  EXTRA_ARGS+=(--moe-idle-seconds "$MOE_IDLE_SEC")
fi
if [ "$SPEC_MAX" -gt 0 ]; then
  EXTRA_ARGS+=(--spec-type draft-mtp --spec-draft-n-max "$SPEC_MAX" --spec-draft-sampling "$SPEC_SAMPLING")
fi
if [ -n "$CPU_POLL" ]; then
  EXTRA_ARGS+=(--poll "$CPU_POLL")
fi

CMD=(
  "$BIN/llama-server"
  -m "$MODEL"
  -dev HTP0 -ngl 99 -fa on
  -lm mmap -lzm on
  -ot 'per_layer_token_embd\.weight=CPU'
  -ctk q8_0 -ctv q8_0
  -b 3584 -ub 1792 -t 6 -c "$CTX"
  --host 0.0.0.0 --port "$PORT" --jinja -np 1 --cache-ram "$CACHE_RAM"
  "${EXTRA_ARGS[@]}"
  "$@"
)

if [ -n "$CPU_MASK" ]; then
  exec taskset -c "$CPU_MASK" "${CMD[@]}"
else
  exec "${CMD[@]}"
fi
