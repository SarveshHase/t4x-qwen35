#!/usr/bin/env bash
# One-command build & hardware benchmark script for Vivo T4x 5G (Termux)
set -euo pipefail

echo "[1/3] Compiling bare-metal Qwen3.5-2B engine + Dimensity 7300 benchmark..."
clang -O3 -std=c11 -mcpu=cortex-a78 -march=armv8.2-a+dotprod+fp16 -fno-math-errno -pthread \
    bench_t4x.c -lm -o bench_t4x

clang -O3 -std=c11 -mcpu=cortex-a78 -march=armv8.2-a+dotprod+fp16 -fno-math-errno -pthread \
    t4x_engine.c -lm -o t4x_qwen35

echo "[2/3] Running Dimensity 7300 hardware micro-benchmark..."
./bench_t4x

echo ""
echo "[3/3] Build complete! Next steps:"
echo "  1. Download Qwen/Qwen3.5-2B from HuggingFace (on PC or phone):"
echo "     pip install huggingface_hub numpy"
echo "     huggingface-cli download Qwen/Qwen3.5-2B --local-dir ./Qwen3.5-2B"
echo "  2. Convert to single-file T4X Q4_0 (~1.1 GB):"
echo "     python3 convert_qwen35.py --model-dir ./Qwen3.5-2B --out-model qwen35_2b_q4.t4x --out-tok qwen35_2b.tok"
echo "  3. Run bare-metal chat on your Vivo T4x 5G:"
echo "     ./t4x_qwen35 qwen35_2b_q4.t4x qwen35_2b.tok --chat"
echo "     (add --ufs-embed to stream input embeddings straight from UFS 3.1 via O_DIRECT)"
