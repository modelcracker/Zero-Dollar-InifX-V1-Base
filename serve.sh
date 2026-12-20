#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd -P)"
cd "$root"
python3 verify.py
image="infixmodels/sglang@sha256:235d3353255fc24c362c38f3339f90447a5ef4046a27cd84e90f0503d267400e"
exec docker run --rm --gpus all --shm-size=64g \
  -p 127.0.0.1:30000:30000 \
  -v "$root:/accord/weights:ro" \
  -v "$root/runtime:/accord/runtime:ro" \
  -v "$root/runtime/glm4_moe.py:/sgl-workspace/sglang/python/sglang/srt/models/glm4_moe.py:ro" \
  -e PYTHONPATH=/accord/runtime:/sgl-workspace/sglang/python \
  -e HF_HUB_OFFLINE=1 \
  "$image" /opt/sglang/bin/sglang serve \
    --model-path /accord/weights --model-impl sglang --trust-remote-code \
    --served-model-name Zero-Dollar-InifX-V1-Base --host 0.0.0.0 --port 30000 \
    --tp-size 8 --ep-size 4 --dtype bfloat16 --moe-runner-backend triton \
    --disable-shared-experts-fusion --mem-fraction-static 0.88 \
    --disable-prefill-cuda-graph --disable-decode-cuda-graph \
    --max-running-requests 64 --context-length 8192 --chunked-prefill-size 8192
