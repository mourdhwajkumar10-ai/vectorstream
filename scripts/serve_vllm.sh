#!/usr/bin/env bash
set -euo pipefail

PROFILE="${VECTORSTREAM_GPU_PROFILE:-a100-80gb}"
MODEL="${VECTORSTREAM_HF_MODEL:-baidu/Unlimited-SVG}"
SERVED_NAME="${VECTORSTREAM_MODEL:-Unlimited-SVG}"
HOST="${VECTORSTREAM_VLLM_HOST:-0.0.0.0}"
PORT="${VECTORSTREAM_VLLM_PORT:-8000}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Launch the vLLM V1 OpenAI-compatible server tuned for baidu/Unlimited-SVG.

Options:
  --profile <a100-80gb|gpu-24gb>  Hardware preset (default: a100-80gb)
  --model <hf-repo-or-path>       Hugging Face model ID or local path (default: baidu/Unlimited-SVG)
  --served-name <name>            Served OpenAI model name (default: Unlimited-SVG)
  --host <addr>                   Bind host (default: 0.0.0.0)
  --port <port>                   Bind port (default: 8000)
  -h, --help                      Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="$2"
      shift 2
      ;;
    --model)
      MODEL="$2"
      shift 2
      ;;
    --served-name)
      SERVED_NAME="$2"
      shift 2
      ;;
    --host)
      HOST="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

case "$PROFILE" in
  a100-80gb)
    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
    MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
    MAX_CUDAGRAPH_SIZE="${MAX_CUDAGRAPH_SIZE:-64}"
    MM_CACHE_GB="${MM_CACHE_GB:-4}"
    EXTRA_ARGS=()
    ;;
  gpu-24gb)
    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
    MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
    MAX_CUDAGRAPH_SIZE="${MAX_CUDAGRAPH_SIZE:-32}"
    MM_CACHE_GB="${MM_CACHE_GB:-2}"
    EXTRA_ARGS=()
    ;;
  *)
    echo "Unsupported profile '$PROFILE'. Expected 'a100-80gb' or 'gpu-24gb'." >&2
    exit 1
    ;;
esac

echo "Starting vLLM V1 server (profile=$PROFILE, model=$MODEL, port=$PORT)"

export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-0}"
# Enables VectorStream's vLLM plugin (single 2048x2048 view). Without it vLLM would silently
# tile images at 640px, so refuse to start if the plugin is not installed next to vLLM.
export VECTORSTREAM_VLLM_2048=1
if ! python -c 'from importlib.metadata import entry_points as e; e(group="vllm.general_plugins")["vectorstream_2048"]' 2>/dev/null; then
  echo "VectorStream's vLLM plugin is missing. In vLLM's environment, run: pip install --no-deps -e ." >&2
  exit 1
fi

export TRITON_ALLOW_NON_CONSTEXPR_GLOBALS="${TRITON_ALLOW_NON_CONSTEXPR_GLOBALS:-1}"

if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  for cudnn_dir in "$VIRTUAL_ENV"/lib/python*/site-packages/nvidia/cudnn/lib; do
    if [[ -d "$cudnn_dir" ]]; then
      export LD_LIBRARY_PATH="${cudnn_dir}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
  done
fi

exec vllm serve "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name "$SERVED_NAME" \
  --trust-remote-code \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --block-size 16 \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --max-cudagraph-capture-size "$MAX_CUDAGRAPH_SIZE" \
  --mm-processor-cache-gb "$MM_CACHE_GB" \
  --limit-mm-per-prompt '{"image": 1}' \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --async-scheduling \
  "${EXTRA_ARGS[@]}"
