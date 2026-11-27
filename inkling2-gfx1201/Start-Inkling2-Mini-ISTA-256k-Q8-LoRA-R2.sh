#!/usr/bin/env bash
set -e

# Custom-compiled ROCm gfx1201 + Zen 4 AVX-512 engine for ISTA-DASLab Inkling-2-Mini-GSQ-RCO-IQ3_S (256k context, q8_0 KV)
# Option 2 fallback: defaults to rank-2 zero-padded Uncensored LoRA so even upstream engines without mm_rank1 avoid rocBLAS host-sync leaks.
LLAMA_SERVER="/home/fabi/models/llamacpps/unsloth-inkling2-gfx1201-src/build/bin/llama-server"
MODEL="/home/fabi/models/Inkling-2-Mini-GGUF/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CONTEXT_SIZE="${CONTEXT_SIZE:-262144}"
# q8_0 fits 100% GPU (~348 MiB idle / ~261 MiB sustained free VRAM with LoRA); KV_TYPE=q4_0 gives ~2.4 GiB free VRAM
KV_TYPE="${KV_TYPE:-q8_0}"
# 256 default keeps strong VRAM headroom; UBATCH_SIZE=512 boosts prefill at tighter VRAM margin
UBATCH_SIZE="${UBATCH_SIZE:-256}"
# Uses ported --cache-ram auto (~5.9 GiB cap on 30 GiB RAM)
CACHE_RAM="${CACHE_RAM:-auto}"
# Safest default for ROCm 7.1 across variable-length requests (env-overridable with DISABLE_HIP_GRAPHS=0)
DISABLE_HIP_GRAPHS="${DISABLE_HIP_GRAPHS:-1}"
# Empty by default = 0 CPU offload (100% GPU); e.g. OT_PATTERN='blk\.0\.ffn_.*exps\.=CPU' if offloading is ever needed
OT_PATTERN="${OT_PATTERN:-}"
# Rank-2 padded Uncensored LoRA adapter (98 tensors, ~82 MiB VRAM, 2.0x alpha -> identical weights); set LORA="" / LORA=none to disable
LORA="${LORA-/home/fabi/models/Inkling-2-Mini-GGUF/ISTA-DASLab/Inkling-2-Mini-Uncensored-LoRA-r2pad.gguf}"
LORA_SCALE="${LORA_SCALE:-1.0}"
if [ "$LORA" = "none" ] || [ "$LORA" = "0" ]; then
  LORA=""
fi

if [ "$DISABLE_HIP_GRAPHS" = "1" ]; then
  export GGML_CUDA_DISABLE_GRAPHS=1
fi

EXTRA_ARGS=()
if [ -n "$OT_PATTERN" ]; then
  EXTRA_ARGS+=(-ot "$OT_PATTERN")
fi
if [ -n "$LORA" ]; then
  EXTRA_ARGS+=(--lora-scaled "${LORA}:${LORA_SCALE}")
fi

LORA_LABEL="none"
if [ -n "$LORA" ]; then
  LORA_LABEL="$(basename "$LORA"):${LORA_SCALE}"
fi

echo "Starting ISTA-DASLab Inkling-2-Mini IQ3_S 256k (${KV_TYPE} KV, LoRA-R2 fallback) on http://${HOST}:${PORT} (ctx=${CONTEXT_SIZE}, ub=${UBATCH_SIZE}, graphs_disabled=${DISABLE_HIP_GRAPHS}, cache_ram=${CACHE_RAM}, OT=${OT_PATTERN:-none}, lora=${LORA_LABEL})..."

exec "$LLAMA_SERVER" \
  --model "$MODEL" \
  --device ROCm0 \
  --load-mode none \
  --no-op-offload \
  -fit off \
  -ngl 99 \
  -t 8 \
  -tb 16 \
  --cache-type-k "$KV_TYPE" \
  --cache-type-v "$KV_TYPE" \
  --cache-ram "$CACHE_RAM" \
  -c "$CONTEXT_SIZE" \
  -b 2048 \
  -ub "$UBATCH_SIZE" \
  -fa on \
  -np 1 \
  --temp 1.0 \
  --top-p 1.0 \
  --top-k 0 \
  --min-p 0.0 \
  --host "$HOST" \
  --port "$PORT" \
  "${EXTRA_ARGS[@]}" \
  "$@"
