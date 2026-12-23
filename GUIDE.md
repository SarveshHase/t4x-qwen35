# The Complete Beginner’s Guide to `t4x-qwen35`

Welcome! Even if you have **zero background in AI**, this guide explains everything inside the project you just built and deployed onto your **Vivo T4x 5G**—from what an AI model actually is, to how we ran a 2-billion-parameter brain at **10.7 words/tokens per second** inside a **120 KB** C program completely offline.

---

## 1. The Big Picture: What Did We Actually Build?

Most people use AI through apps like ChatGPT or Gemini, where your message travels over the internet to a warehouse of \$30,000 datacenter GPUs.

What you now have on your Vivo T4x 5G is **the entire AI engine running locally on your phone’s own chip**, with:
- **No internet required** (works in Airplane Mode)
- **No third-party AI frameworks** (no PyTorch, no `llama.cpp`, no TensorFlow, no ONNX)
- **Just two things on your phone:**
  1. **`qwen35_2b_q4.t4x` (1.01 GB)** — the AI’s "brain" (2 billion learned numbers compressed to 4 bits each).
  2. **`t4x_qwen35` (120 KB)** — the custom C program we wrote from scratch that reads those numbers, runs the math on your phone’s CPU, and serves a mobile Chat UI in Chrome.

> [!NOTE]
> Why is the code only **120 KB** (smaller than a single phone photo) while the model file is **1.01 GB**?
> Because the **math rules** of an AI are surprisingly short—just matrix multiplications, simple curves, and loops. All the "intelligence" (language, grammar, facts, coding) lives inside the **2 billion tuned numbers** (called **weights**) stored in `qwen35_2b_q4.t4x`.

---

## 2. How a Message Travels Through Your Phone

When you type *"What is the capital of Japan?"* in Chrome on your Vivo T4x 5G, here is the exact pipeline that happens inside your phone:

```mermaid
flowchart TD
    A["You type prompt in Chrome PWA"] --> B["Embedded HTTP Server (t4x_server.h)"]
    B --> C["Byte-Level BPE Tokenizer (t4x_tokenizer.h)"]
    C --> D["Token Embedding Lookup (2048 numbers per token)"]
    D --> E["24-Layer Brain Stack (3:1 Hybrid)"]
    E --> F["18 Gated DeltaNet Layers (Fast 1 MB Summary Notebook)"]
    E --> G["6 Full Attention Layers (Exact Word-to-Word Recall)"]
    F --> H["SwiGLU MLP (Knowledge & Reasoning Muscle)"]
    G --> H
    H --> I["Final RMSNorm + LM Head (Scores all 248,320 possible next tokens)"]
    I --> J["Sampler (Temperature & Top-p picks 1 next token)"]
    J --> K["SSE Stream sends token live to Chrome"]
    K -->|"Loop until <|im_end|>"| D
```

Every single word you see appear on screen is one full lap around that loop!

---

## 3. Core AI Concepts (Explained Without Math Jargon)

### Tokens & The Tokenizer (`t4x_tokenizer.h`)
Computers don't understand English letters directly—they only understand numbers. Before the AI reads your sentence, a **tokenizer** chops your text into common word-pieces called **tokens** (usually 3–4 characters or a whole common word):

- `"Hello world!"` → `[9707, 1879, 0]` (3 integer IDs)
- `"smartphones"` might become `["smart", "phones"]` (2 integer IDs)

`Qwen3.5-2B` knows a dictionary (**vocabulary**) of **248,320** pieces (covering English, Hindi, code, emojis, punctuation, and dozens of languages). Our [t4x_tokenizer.h](t4x_tokenizer.h) converts your text into token IDs going in, and turns predicted IDs back into readable UTF-8 text coming out.

### Embeddings (Turning an ID into Meaning)
A raw ID like `9707` doesn't tell the math anything about meaning. So the first step looks up row `9707` in a giant table (`embed_tokens`), which returns a list of **2,048 decimal numbers** (a **vector**).
- Think of those 2,048 numbers as GPS coordinates in a "meaning space": words like *"dog"* and *"puppy"* have nearby coordinates, while *"bicycle"* is far away.

### Parameters & Weights (The "Brain")
During training (done by Alibaba's Qwen team on huge supercomputers), the model read trillions of words and adjusted **~2 billion numbers** (called **weights** or **parameters**) until it became great at predicting the right next token.
- At runtime on your phone, those weights are **frozen / read-only**. Running the AI simply means multiplying your input vector by these weight matrices layer after layer.

### Quantization: Shrinking 4.5 GB → 1.01 GB (`Q4_0`)
Originally, `Qwen/Qwen3.5-2B` ships in **BF16** (16 bits = 2 bytes per weight), taking **4.54 GB**. That wouldn't fit comfortably in your phone's usable RAM and would run 4× slower.

**Quantization** compresses each number from **16 bits down to 4 bits** (only 16 possible steps: `-8` to `+7`), grouped into tiny chunks of **32 weights** that share one shared multiplier (**scale**):
- Think of measuring height: instead of recording `172.48391 cm`, you record *"scale = 25 cm, step = 7"* (`7 × 25 = 175 cm`).
- Each 32-weight block shrinks from **64 bytes → 18 bytes** (`2 bytes` scale + `16 bytes` of two 4-bit numbers packed per byte).
- Total model size drops from **4.54 GB → 1.01 GB** while preserving **>99.8% mathematical similarity**!

### Prefill ("Reading") vs. Decode ("Writing")
You saw two speeds in your benchmark:
- **Prefill (`17.2 – 17.7 tok/s`)** — reading your prompt. Because the phone already has ALL your prompt words at once, it can process **32 tokens in a batch** while reading the 1 GB weights from RAM only **once**.
- **Decode (`10.7 tok/s`)** — writing the reply. The AI must generate word #1 before it knows word #2, so it has to stream **all ~1.0 GB of weights from RAM once for every single generated token**.

> [!IMPORTANT]
> **Why `10.7 tok/s` is actually a huge engineering win on your phone:**
> Token generation is limited by **memory bandwidth** (how fast your phone's RAM chip can feed data to the CPU):
> $$\text{Max tok/s} \approx \frac{\text{Real RAM Speed (11.98 GB/s)}}{\text{Model Size Read per Token (1.01 GB)}} \approx 10.9\text{ tok/s}$$
> Your engine hits **10.7 tok/s**—that is **98% of the physical speed limit of your Vivo T4x 5G’s LPDDR4X RAM!**

### Sampling: Temperature & Top-p
At the end of all 24 layers, the model outputs **248,320 scores** (one for every word-piece in its dictionary, called **logits**):
- **Temperature = `0.0` (Greedy):** Always pick the single highest-scoring word. 100% deterministic, great for facts/math.
- **Temperature = `0.6`:** Slightly softens the scores so the AI can pick naturally among the top few good words—better for creative writing and conversation.
- **Top-p = `0.9`:** Ignores the bottom 10% unlikely/weird words so the AI never outputs gibberish.

---

## 4. What Makes `Qwen3.5-2B` Special? (The 3:1 Hybrid Brain)

Older LLMs (like Llama 3 or GPT-2) used **100% Full Attention** in every layer. The problem with Full Attention on a phone is its **KV Cache** (conversation memory): as your chat gets longer, the memory grows bigger and bigger until your phone runs out of RAM and slows to a crawl.

`Qwen3.5-2B` solves this with a **3:1 hybrid architecture** across its **24 layers**:

| Layer Type | Count | Everyday Analogy | Memory Used | Why It’s Great for Your Phone |
|---|---|---|---|---|
| **Gated DeltaNet** *(Linear Attention)* | **18 layers** (layers 0,1,2, 4,5,6, …) | A **fixed-size summary notebook** you update after each word (erase old irrelevant notes with a decay gate, write new corrections via the "delta rule") | **Fixed 1 MB/layer** (18 MB total—never grows, even at 100,000 words!) | Each of its 16 heads is only **64 KB**, fitting directly inside your CPU’s ultra-fast **L2 cache** |
| **Full GQA Attention** *(Softmax Attention)* | **6 layers** (layers 3, 7, 11, 15, 19, 23) | **Sticky notes** of every exact word so far—slower to scan, but razor-sharp for exact details ("What was the name I told you 10 messages ago?") | Only **12 KB/token** (~48 MB at 4,096 tokens) | Gives you exact needle-in-a-haystack recall at 1/4 the usual RAM cost |
| **SwiGLU MLP** *(Feed-Forward)* | **All 24 layers** | The **long-term knowledge & reasoning muscle** that processes what attention gathered | Part of the 1.01 GB weights | Fused `gate + up` projections cut memory trips |

A few extra Qwen3.5 details we implemented to match Hugging Face's official math:
- **Causal Conv1d (`k=4`):** Inside each Gated DeltaNet layer, a tiny 4-word sliding filter looks at the last 4 tokens before updating the summary notebook.
- **Partial RoPE (`64 / 256`):** In the 6 full-attention layers, rotates the first 64 coordinates by a position angle so the model knows word order (*"dog bites man"* vs. *"man bites dog"*).
- **Zero-centered RMSNorm (`1 + w`):** Stabilizes numbers between layers so they never blow up to infinity or shrink to zero.
- **Attention Output Gate:** Multiplies attention output by `sigmoid(gate)` so the layer can cleanly mute irrelevant heads.

---

## 5. How We Tuned It Specifically for Your Vivo T4x 5G

Your **Vivo T4x 5G** uses a **MediaTek Dimensity 7300** chip. Here is every hardware-specific trick inside our engine:

### 1. Pinning Only to the 4 Big Cores (Cortex-A78)
Your phone has **8 CPU cores**, but they are NOT equal:
- `cpu0 – cpu3`: **4× Cortex-A55** (tiny battery-saver cores)
- `cpu4 – cpu7`: **4× Cortex-A78 @ 2.50 GHz** (fast performance cores)

If you naively launch 8 threads, the 4 fast A78 cores finish early and sit idle waiting for the slow A55 cores! Our engine reads Linux's `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq` at startup, automatically finds `cpu4–7`, and **pins 4 threads exclusively to the 4× Cortex-A78 cores**.

### 2. Zero-Futex Spin-Barrier Threadpool
A 24-layer model synchronizes threads **~150 times per single word**. Normal OS locks (`pthread_mutex` / `cond_wait`) put threads to sleep and wake Android's scheduler, wasting milliseconds every word. Our atomic spin-barrier (`t4x_pool_t`) lets the 4 A78 cores synchronize in **sub-microseconds**.

### 3. ARMv8.2 `SDOT` (`vdotq_s32`) + `vpaddq_s32` Vectorization
Your Cortex-A78 cores have a special AI instruction called **`SDOT`** (`vdotq_s32`) that multiplies and adds **16 pairs of 8-bit integers in a single hardware instruction**.
- Before every matrix multiply, we compress the input activation vector to 8-bit (`Q8_0`).
- Our `Q4_0` weight layout packs nibbles so `lo` (`0..15`) and `hi` (`16..31`) unpack straight into `SDOT` registers with **zero shuffling**.
- Processing **4 output rows simultaneously** and reducing all 4 accumulators in one vector instruction (`vpaddq_s32` + `vcvtq_f32_s32`) is what **doubled your phone's real decode speed from `5.3 tok/s` to `10.7 tok/s`**!

### 4. L2-Cache-Resident 2-Pass Gated DeltaNet
Each Cortex-A78 core has **256–512 KB of ultra-fast L2 cache**. In our 18 Gated DeltaNet layers, the 16 heads are split 4 per core (`4 × 64 KB = 256 KB`), and our fused 2-pass NEON kernel updates the state and computes the output entirely inside L2 cache—taking only **0.82 ms per token across all 18 layers combined**!

### 5. Respecting Real RAM vs. "8 GB Extended RAM"
Your phone advertises *"8 GB + 8 GB Extended RAM"*. That extra 8 GB is actually **flash storage swap**—10–50× slower than real LPDDR4X RAM. By keeping our entire engine + weights + KV cache around **1.08 GB**, Android keeps it 100% inside real physical RAM.

### 6. UFS 3.1 `O_DIRECT` Streaming (`--ufs-embed`)
Your Vivo T4x 5G has fast **UFS 3.1** flash storage. In [t4x_ufs.h](t4x_ufs.h), opening the model with Linux's `O_DIRECT` flag lets the engine read 4 KB aligned rows **straight from flash without letting Linux copy them into RAM page cache**—verified on your phone at **193 µs per lookup (5,177 IOPS)**. This is the exact same technique used to stream multi-gigabyte Engram/embedding tables on mobile devices without eating RAM.

---

## 6. File-by-File Tour of Your GitHub Repository

Every file in [t4x-qwen35](.) has one clear job:

| File | What It Does |
|---|---|
| [t4x_format.h](t4x_format.h) | Defines the exact `Qwen3.5-2B` dimensions (`2048` hidden, `24` layers, `248,320` vocab) and the 4096-byte-aligned `T4XQ` file header & `block_q4_0_t` struct. |
| [t4x_kernels.h](t4x_kernels.h) | The math engine: big-core spin-pool, `Q8_0` quantizer, 4-row `SDOT` GEMV (decode), 32-token L1-packed `SDOT` GEMM (prefill), fused SwiGLU, L2-resident 2-pass Gated DeltaNet, Partial RoPE, and GQA attention. |
| [t4x_ufs.h](t4x_ufs.h) | Reads 4096-byte-aligned rows straight from UFS 3.1 flash via `O_DIRECT` so large tables never pollute RAM. |
| [t4x_tokenizer.h](t4x_tokenizer.h) | Zero-dependency Byte-Level BPE tokenizer in C: loads `qwen35_2b.tok`, splits special chat tags (`<|im_start|>`, `<|im_end|>`), runs $O(1)$ hash-table BPE merges, and decodes token IDs to UTF-8. |
| [web/index.html](web/index.html) | The offline mobile PWA chat interface (HTML + CSS + JS, zero external libraries): dark/light themes, Markdown + code copy, `<think>` collapse, Stop button, settings drawer, and live speed stats. |
| [t4x_web_ui.h](t4x_web_ui.h) | Auto-generated C byte array containing `web/index.html` so the entire Web UI is compiled directly inside the single `120 KB` executable. |
| [t4x_server.h](t4x_server.h) | Embedded POSIX TCP/HTTP server: serves the PWA (`/`), PWA manifest (`/manifest.json`), app icon (`/icon.svg`), live SSE chat (`/api/chat`), context reset (`/api/reset`), and OpenAI-compatible API (`/v1/models`, `/v1/chat/completions`). |
| [t4x_engine.c](t4x_engine.c) | Ties everything together: zero-copy `mmap` model loader, 24-layer forward pass (single-token decode & batched prefill), Top-p/greedy sampler, CLI `--chat`, and `--serve` web mode. |
| [bench_t4x.c](bench_t4x.c) | Standalone hardware micro-benchmark that measures your phone's big cores, `SDOT` GB/s, Gated DeltaNet µs/layer, and UFS 3.1 `O_DIRECT` IOPS. |
| [convert_qwen35.py](convert_qwen35.py) | Pure-NumPy script that reads Hugging Face `safetensors` + `tokenizer.json`, folds zero-centered RMSNorm weights (`1 + w`), quantizes matrices to `Q4_0`, writes `.t4x` + `.tok`, and includes `--verify-synthetic` math-parity testing. |
| [build_t4x.sh](build_t4x.sh) & [start_ui.sh](start_ui.sh) | One-command Termux compiler/benchmark script and 1-tap Chrome Web UI launcher. |

---

## 7. How the Offline Mobile App & OpenAI API Work

When `./start_ui.sh` runs `./t4x_qwen35 ... --serve 8080`:
1. Your phone creates a **loopback web server** at `127.0.0.1:8080`. `127.0.0.1` means **"this phone talking only to itself"**—zero traffic leaves your device!
2. Chrome opens `http://127.0.0.1:8080/` and loads the embedded HTML/JS interface directly from `t4x_qwen35`.
3. When you press Send, Chrome opens an **SSE (Server-Sent Events)** stream to `POST /api/chat`. Each time the C loop predicts one new token (~every 93 milliseconds!), it immediately pushes `data: {"type":"token","text":"..."}` down the socket so words appear smoothly in real time.
4. If you tap **Stop**, Chrome aborts the socket; `t4x_server.h` detects the closed connection (`SIGPIPE` ignored) and stops generating immediately without crashing.
5. Because `/manifest.json` declares `"display": "standalone"`, Android Chrome lets you **Add to Home screen**, turning it into a full-screen app icon.
6. Meanwhile, `/v1/models` and `/v1/chat/completions` speak the universal **OpenAI API format**, so any third-party Android AI app can plug straight into your bare-metal C engine.

---

## 8. Quick AI & Systems Glossary (Cheat Sheet)

| Term | Plain-English Meaning |
|---|---|
| **LLM** | Large Language Model—a neural network trained to predict the next token given previous tokens. |
| **Parameter / Weight** | One of the billions of learned decimal numbers stored in the model file. |
| **Token** | A word or sub-word chunk (~0.75 English words on average). `10 tok/s` ≈ 7–8 words/sec (faster than humans read). |
| **Quantization (`Q4_0`)** | Compressing 16-bit weights down to 4-bit integers to cut RAM usage 4× and speed up decode 4×. |
| **Prefill / Decode** | Prefill = reading your prompt in parallel; Decode = generating the reply one token at a time. |
| **KV Cache** | Stored memory of past tokens for Full Attention layers so the model doesn't re-read your whole chat every word. |
| **Gated DeltaNet** | A modern linear-attention layer that compresses conversation history into a fixed-size matrix instead of a growing KV cache. |
| **RoPE** | Rotary Position Embedding—encodes word order by rotating query/key vectors by angles proportional to token position. |
| **RMSNorm** | Normalization step that keeps activation numbers well-scaled between layers. |
| **SDOT (`vdotq_s32`)** | ARMv8.2 CPU hardware instruction that computes 16 integer multiply-adds in one shot. |
| **L2 Cache** | Tiny (256–512 KB), blazingly fast memory built right next to each CPU core—much faster than main LPDDR4X RAM. |
| **`mmap`** | Linux feature that maps a file on storage directly into memory addresses without manually copying it into a separate buffer first. |
| **`O_DIRECT`** | Linux flag that reads directly from flash storage, bypassing OS RAM caching. |
| **SSE** | Server-Sent Events—one-way live stream over HTTP used to print AI words as they are generated. |
| **PWA** | Progressive Web App—a webpage with a manifest that installs onto your phone's Home Screen like a native app. |

---

## 9. Fun Experiments You Can Try Next on Your Phone

Now that you own every single line of code, you can experiment directly:
1. **Compare `--temp 0` vs `--temp 1.0`** in the Settings drawer to feel how temperature changes factual precision vs. creativity.
2. **Test `--ufs-embed` vs default `mmap`** in Termux to see `O_DIRECT` flash streaming in action.
3. **Inspect `bench_t4x.c`** — try running it with 1, 2, 3, and 4 threads to see how LPDDR4X bandwidth scales and then hits the hardware ceiling around `12 GB/s`.
4. **Edit `web/index.html`** — change colors, starter prompts, or the system prompt in `t4x_server.h`, re-embed with the 3-line Python snippet, recompile in 2 seconds with `clang`, and see your own custom AI app update immediately!
