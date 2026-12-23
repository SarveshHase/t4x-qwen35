# t4x-qwen35

A **zero-dependency, bare-metal C11 LLM engine** written from scratch for running **`Qwen/Qwen3.5-2B`** on the **Vivo T4x 5G** (**MediaTek Dimensity 7300**, 4× Cortex-A78, 8 GB LPDDR4X, UFS 3.1).

No `llama.cpp`, no PyTorch, no ONNX Runtime, no NeuroPilot—just **~120 KB of pure C11 + ARMv8.2-A `SDOT` (`vdotq_s32`) + pthreads + Linux UFS `O_DIRECT` + an embedded offline mobile PWA & OpenAI-compatible HTTP/SSE server**.

> **New to AI / LLMs?** Read the full beginner-friendly walkthrough in **[GUIDE.md](GUIDE.md)**—it explains tokens, quantization, Gated DeltaNet, Dimensity 7300 `SDOT` tricks, and every file in plain English.

---

## Real Benchmarks on Vivo T4x 5G (Dimensity 7300)

Measured directly on a stock, non-rooted **Vivo T4x 5G** (8 GB LPDDR4X, UFS 3.1, Termux `clang -O3 -mcpu=cortex-a78 -march=armv8.2-a+dotprod+fp16`):

| Metric | Measured Result | Hardware Notes |
|---|---|---|
| **Decode ("writing")** | **10.7 tok/s** | **98% of the 10.9 tok/s LPDDR4X ceiling** (`11.98 GB/s` real `SDOT` bandwidth) |
| **Prefill ("reading")** | **17.2 – 17.7 tok/s** (34-tok prompt) | Batched 32-token L1-packed `SDOT` GEMM |
| **Peak RAM (VmRSS)** | **1050 – 1085 MB** | Fits in real LPDDR4X RAM—zero "Extended RAM" flash swap |
| **Model File Size** | **1015.2 MB** (`qwen35_2b_q4.t4x`) | Block-32 `Q4_0` pre-packed for Cortex-A78 `SDOT` |
| **Gated DeltaNet Overhead** | **~0.82 ms/token** across all 18 layers | 64 KB FP32 state/head (4 heads/core = 256 KB, L2-cache resident) |
| **UFS 3.1 `O_DIRECT` Streaming** | **193 µs/lookup** (5,177 IOPS) | Zero Linux page-cache pollution (`--ufs-embed`) |
| **Compiled Binary Size** | **120 KB** (`t4x_qwen35`) | Includes full engine, Byte-Level BPE tokenizer, HTTP/SSE server & mobile PWA |

---

## Architecture Highlights

1. **Exact `Qwen/Qwen3.5-2B` Hybrid Architecture (24 layers):**
   - **18 Gated DeltaNet linear-attention layers** (`16` K/V heads, `head_dim=128`, depthwise causal `conv1d` `k=4` + SiLU, L2-normalized Q/K, gated RMSNorm, fixed `1 MB/layer` recurrent state).
   - **6 Full GQA softmax-attention layers** (every 4th layer: `8` Q heads, `2` KV heads, `head_dim=256`, zero-centered QK-RMSNorm, Partial RoPE `64/256` with `theta=10,000,000`, sigmoid output gate, FP16 KV cache = only **12 KB/token**).
   - **Verified math parity** against an independent NumPy reference of Hugging Face `modeling_qwen3_5.py` (`cosine similarity = 0.998518`, exact argmax match).
2. **Dimensity 7300 Cortex-A78 Specializations:**
   - Auto-detects CPU max frequencies via sysfs and pins 4 worker threads exclusively to the **4× Cortex-A78** performance cores (`cpu4–7`), ignoring the 4× Cortex-A55 cores.
   - Custom atomic spin-barrier threadpool eliminates Linux futex/mutex jitter between layers.
   - 4-row unrolled `Q4_0 × Q8_0` `vdotq_s32` (`SDOT`) + `vpaddq_s32` vectorized horizontal reduction + software prefetching.
   - Fused 2-pass NEON Gated DeltaNet kernel keeps each `128×128` head state hot inside Cortex-A78 L2 cache.
   - Batched `T4X_PREFILL_CHUNK=32` L1-contiguous packed GEMM for prompt prefill and fused SwiGLU `gate+up` dispatch.
3. **UFS 3.1 `O_DIRECT` Flash Streaming (`--ufs-embed`):**
   - `t4x_ufs.h` reads 4096-byte aligned Q4_0 rows directly from UFS 3.1 flash using `O_DIRECT`, keeping lookup tables out of RAM and preventing Android from thrashing swap/Extended RAM.
4. **Built-in Offline Mobile PWA + OpenAI-Compatible API (`--serve`):**
   - Single binary embeds a responsive, offline-first mobile chat UI (`GET /`, `/manifest.json`, `/icon.svg`) with dark/light theme, token-by-token SSE streaming, Stop button, collapsible `<think>` blocks, Markdown + copyable code blocks, and live `tok/s` + RAM telemetry.
   - OpenAI-compatible `GET /v1/models` and `POST /v1/chat/completions` (`stream: true` and `false`) so Android apps like **ChatterUI**, **RikkaHub**, or **Obsidian** can connect to `http://127.0.0.1:8080/v1`.

---

## Quick Start

### 1. Convert Official `Qwen/Qwen3.5-2B` Weights (Recommended on PC)

Only `numpy` is required (safetensors files are parsed directly in pure Python):

```bash
pip install numpy huggingface_hub
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-2B', local_dir='./Qwen3.5-2B')"
python3 convert_qwen35.py --model-dir ./Qwen3.5-2B \
    --out-model qwen35_2b_q4.t4x --out-tok qwen35_2b.tok
```

This produces two files:
- `qwen35_2b_q4.t4x` (~1.01 GB)
- `qwen35_2b.tok` (~5.1 MB)

### 2. Build & Benchmark on Vivo T4x 5G (Termux, No Root)

```bash
pkg update && pkg install -y clang
git clone https://github.com/SarveshHase/t4x-qwen35.git
cd t4x-qwen35
chmod +x build_t4x.sh start_ui.sh
./build_t4x.sh
```

`build_t4x.sh` compiles with `-mcpu=cortex-a78 -march=armv8.2-a+dotprod+fp16` and runs `./bench_t4x` to measure your device's exact big-core `SDOT` bandwidth, Gated DeltaNet latency, and UFS 3.1 `O_DIRECT` IOPS.

### 3. Run the Offline Mobile Web UI

Copy `qwen35_2b_q4.t4x` and `qwen35_2b.tok` into `~/t4x-qwen35/`, then run:

```bash
./start_ui.sh
```

Open **http://127.0.0.1:8080** in Chrome on your phone → tap **⋮ → Add to Home screen** for a full-screen offline AI app icon.

### 4. CLI Usage & Flags

```bash
# Interactive terminal chat
./t4x_qwen35 qwen35_2b_q4.t4x qwen35_2b.tok --chat

# Single prompt (greedy decoding)
./t4x_qwen35 qwen35_2b_q4.t4x qwen35_2b.tok --temp 0 -p "Explain linear attention in 2 sentences."

# Embedded Web UI + OpenAI API server on port 8080
./t4x_qwen35 qwen35_2b_q4.t4x qwen35_2b.tok --serve 8080

# Stream input embeddings directly from UFS 3.1 flash via O_DIRECT
./t4x_qwen35 qwen35_2b_q4.t4x qwen35_2b.tok --ufs-embed --chat
```

### 5. Build & Run Math-Parity Test on Linux PC

```bash
make test
```

Generates a synthetic exact-width 4-layer Qwen3.5-2B model (3 Gated DeltaNet + 1 Full Attention), runs both `./t4x_qwen35` and an independent NumPy reference of `modeling_qwen3_5.py`, and verifies logit cosine similarity and argmax parity.

---

## Repository Layout

| File | Description |
|---|---|
| `t4x_engine.c` | Standalone CLI, interactive chat, and server entrypoint |
| `t4x_format.h` | `Qwen3.5-2B` compile-time constants and 4096-aligned `T4XQ` binary format |
| `t4x_kernels.h` | Big-core spin-pool, ARMv8.2 `SDOT` GEMV/GEMM, fused SwiGLU, L2-resident Gated DeltaNet, Partial RoPE, GQA |
| `t4x_ufs.h` | Zero-page-cache UFS 3.1 `O_DIRECT` row streamer |
| `t4x_tokenizer.h` | Zero-dependency Byte-Level BPE tokenizer in C |
| `t4x_server.h` | Embedded POSIX HTTP/1.1 + SSE + OpenAI-compatible `/v1/chat/completions` server |
| `web/index.html` | Offline mobile PWA chat interface (baked into `t4x_web_ui.h`) |
| `bench_t4x.c` | Dimensity 7300 hardware micro-benchmark |
| `convert_qwen35.py` | Pure-NumPy safetensors + `tokenizer.json` converter & parity verifier |
| `build_t4x.sh` / `start_ui.sh` | One-command Termux build and launcher scripts |

---

## License

MIT License — see [LICENSE](LICENSE). `Qwen/Qwen3.5-2B` model weights are licensed separately under Apache 2.0 by the Qwen Team.
