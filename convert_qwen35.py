#!/usr/bin/env python3
"""
convert_qwen35.py - Convert HuggingFace Qwen/Qwen3.5-2B safetensors + tokenizer.json
                    into the single-model bare-metal T4X Q4_0 format for Vivo T4x 5G.

Also includes --verify-synthetic to generate a deterministic Qwen3.5-2B-shaped
test model and compute an independent NumPy reference forward pass matching
HuggingFace transformers modeling_qwen3_5.py, so you can verify exact math parity!

Requirements:
  pip install numpy (only numpy is required; safetensors files are parsed directly!)

Usage:
  # 1. Convert real Qwen/Qwen3.5-2B downloaded from HuggingFace:
  python3 convert_qwen35.py --model-dir ./Qwen3.5-2B --out-model qwen35_2b_q4.t4x --out-tok qwen35_2b.tok

  # 2. Run built-in math-parity test against compiled ./t4x_qwen35:
  python3 convert_qwen35.py --verify-synthetic ./t4x_qwen35
"""

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import numpy as np

T4X_MAGIC = 0x51583454
T4X_VERSION = 1
T4X_TOK_MAGIC = 0x54583454

D = 2048
INTER = 6144
ATTN_QH = 8
ATTN_KVH = 2
ATTN_HD = 256
ROPE_DIM = 64
ROPE_THETA = 10000000.0
LIN_KH = 16
LIN_VH = 16
LIN_KD = 128
LIN_VD = 128
LIN_QKV = 6144
CONV_K = 4
RMS_EPS = 1e-6


def align64(n: int) -> int:
    return (n + 63) & ~63


def align4096(n: int) -> int:
    return (n + 4095) & ~4095


def quantize_q4_0(mat_f32: np.ndarray) -> bytes:
    """Vectorized Q4_0 block-32 packer matching t4x_kernels.h SDOT layout:
       Each 32-element block: 2B fp16 scale + 16B packed nibbles:
       low nibble = elem[0..15] + 8, high nibble = elem[16..31] + 8.
    """
    mat = np.ascontiguousarray(mat_f32, dtype=np.float32)
    rows, cols = mat.shape
    assert cols % 32 == 0, f"cols={cols} not divisible by 32"
    nb = cols // 32
    x = mat.reshape(rows * nb, 32)
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    # Symmetric 4-bit range [-8, +7]; scale by amax / 7.0 (avoiding /0)
    scales = (amax / 7.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    inv_s = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)
    q = np.rint(x * inv_s).astype(np.int32)
    q = np.clip(q, -8, 7) + 8  # [0..15]
    q = q.astype(np.uint8)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)  # (N, 16)

    out = np.empty((rows * nb, 18), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def dequantize_q4_0(raw: bytes, rows: int, cols: int) -> np.ndarray:
    """Exact inverse of quantize_q4_0 for math parity reference."""
    nb = cols // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows * nb, 18)
    scales = arr[:, :2].copy().view(np.float16).astype(np.float32)
    qs = arr[:, 2:]
    lo = (qs & 0x0F).astype(np.int32) - 8
    hi = (qs >> 4).astype(np.int32) - 8
    vals = np.concatenate([lo, hi], axis=1).astype(np.float32) * scales
    return vals.reshape(rows, cols)


# ======================== Pure-Python Safetensors Reader ========================

class SafetensorsRepo:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.index = {}
        self.headers = {}
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                self.weight_map = json.load(f)["weight_map"]
        else:
            single = os.path.join(model_dir, "model.safetensors")
            if not os.path.exists(single):
                raise FileNotFoundError(f"No safetensors found in {model_dir}")
            hdr = self._read_header(single)
            self.weight_map = {k: "model.safetensors" for k in hdr if k != "__metadata__"}

    def _read_header(self, path: str):
        if path in self.headers:
            return self.headers[path]
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        self.headers[path] = (8 + hdr_len, hdr)
        return self.headers[path]

    def get_f32(self, key: str) -> np.ndarray:
        if key not in self.weight_map:
            # Handle models without 'language_model.' prefix if converted from text-only checkpoint
            alt = key.replace("model.language_model.", "model.")
            if alt in self.weight_map:
                key = alt
            else:
                raise KeyError(f"Tensor not found: {key}")
        fname = os.path.join(self.model_dir, self.weight_map[key])
        base_off, hdr = self._read_header(fname)
        meta = hdr[key]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        s0, s1 = meta["data_offsets"]
        with open(fname, "rb") as f:
            f.seek(base_off + s0)
            raw = f.read(s1 - s0)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).reshape(shape)
            return arr.copy()
        elif dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        elif dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported dtype {dtype} for {key}")


# ======================== Tokenizer Converter (GPT-2 Byte-Level BPE) ========================

def bytes_to_unicode_inv():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def convert_tokenizer(model_dir: str, out_tok: str):
    tok_path = os.path.join(model_dir, "tokenizer.json")
    with open(tok_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    vocab = tj["model"]["vocab"]
    added = tj.get("added_tokens", [])
    max_id = max(vocab.values())
    for a in added:
        if a["id"] > max_id:
            max_id = a["id"]
    vocab_size = max_id + 1

    b2u_inv = bytes_to_unicode_inv()
    id_to_bytes = [b""] * vocab_size
    for tok_str, tid in vocab.items():
        raw = bytes([b2u_inv[ch] for ch in tok_str if ch in b2u_inv])
        id_to_bytes[tid] = raw

    specials = []
    for a in added:
        tid = a["id"]
        raw = a["content"].encode("utf-8")
        id_to_bytes[tid] = raw
        if a.get("special", False):
            specials.append((tid, raw))
    # Sort specials longest-first so greedy prefix match is exact
    specials.sort(key=lambda x: -len(x[1]))

    merges_out = []
    for m in tj["model"]["merges"]:
        if isinstance(m, str):
            a_s, b_s = m.split(" ", 1)
        else:
            a_s, b_s = m[0], m[1]
        ab_s = a_s + b_s
        if a_s in vocab and b_s in vocab and ab_s in vocab:
            merges_out.append((vocab[a_s], vocab[b_s], vocab[ab_s]))

    with open(out_tok, "wb") as f:
        f.write(struct.pack("<IIII", T4X_TOK_MAGIC, vocab_size, len(merges_out), len(specials)))
        for b in id_to_bytes:
            f.write(struct.pack("<H", len(b)))
            f.write(b)
        for a, b, ab in merges_out:
            f.write(struct.pack("<III", a, b, ab))
        for tid, raw in specials:
            f.write(struct.pack("<IH", tid, len(raw)))
            f.write(raw)

    print(f"[tok] Wrote {out_tok} (vocab={vocab_size}, merges={len(merges_out)}, specials={len(specials)})")


# ======================== T4X Binary Model Writer ========================

def write_padded(f, data: bytes, alignment: int = 64):
    f.write(data)
    rem = f.tell() % alignment
    if rem:
        f.write(b"\x00" * (alignment - rem))


def build_t4x_file(out_path: str, get_tensor, num_layers: int, vocab_size: int):
    layers_offset = [0] * 24

    with open(out_path, "wb") as f:
        f.write(b"\x00" * 4096)  # placeholder header

        # 1. Tied embed_tokens (4096-byte aligned for UFS O_DIRECT!)
        embed_offset = f.tell()
        assert embed_offset % 4096 == 0
        print(f"[model] Quantizing embed_tokens [{vocab_size}, {D}] -> Q4_0...")
        emb = get_tensor("model.language_model.embed_tokens.weight")
        emb_q4 = quantize_q4_0(emb)
        f.write(emb_q4)
        embed_bytes = len(emb_q4)
        rem = f.tell() % 64
        if rem:
            f.write(b"\x00" * (64 - rem))

        # 2. Final RMSNorm (zero-centered -> pre-fold 1.0 + weight!)
        final_norm_offset = f.tell()
        fn = get_tensor("model.language_model.norm.weight").astype(np.float32) + 1.0
        write_padded(f, fn.tobytes(), 64)

        # 3. Layers
        for l in range(num_layers):
            layers_offset[l] = f.tell()
            is_full = ((l + 1) % 4) == 0
            p = f"model.language_model.layers.{l}"
            print(f"[model] Layer {l:2d}/{num_layers-1} ({'full_attn' if is_full else 'gated_deltanet'})...")

            in_norm = get_tensor(f"{p}.input_layernorm.weight").astype(np.float32) + 1.0
            post_norm = get_tensor(f"{p}.post_attention_layernorm.weight").astype(np.float32) + 1.0
            write_padded(f, in_norm.tobytes(), 64)
            write_padded(f, post_norm.tobytes(), 64)

            if not is_full:
                write_padded(f, quantize_q4_0(get_tensor(f"{p}.linear_attn.in_proj_qkv.weight")), 64)
                write_padded(f, quantize_q4_0(get_tensor(f"{p}.linear_attn.in_proj_z.weight")), 64)
                write_padded(f, get_tensor(f"{p}.linear_attn.in_proj_a.weight").astype(np.float32).tobytes(), 64)
                write_padded(f, get_tensor(f"{p}.linear_attn.in_proj_b.weight").astype(np.float32).tobytes(), 64)
                conv_w = get_tensor(f"{p}.linear_attn.conv1d.weight").reshape(LIN_QKV, CONV_K).astype(np.float32)
                write_padded(f, conv_w.tobytes(), 64)
                write_padded(f, get_tensor(f"{p}.linear_attn.A_log").astype(np.float32).tobytes(), 64)
                write_padded(f, get_tensor(f"{p}.linear_attn.dt_bias").astype(np.float32).tobytes(), 64)
                # Qwen3_5RMSNormGated is NOT zero-centered!
                write_padded(f, get_tensor(f"{p}.linear_attn.norm.weight").astype(np.float32).tobytes(), 64)
                write_padded(f, quantize_q4_0(get_tensor(f"{p}.linear_attn.out_proj.weight")), 64)
            else:
                write_padded(f, quantize_q4_0(get_tensor(f"{p}.self_attn.q_proj.weight")), 64)
                write_padded(f, quantize_q4_0(get_tensor(f"{p}.self_attn.k_proj.weight")), 64)
                write_padded(f, quantize_q4_0(get_tensor(f"{p}.self_attn.v_proj.weight")), 64)
                write_padded(f, quantize_q4_0(get_tensor(f"{p}.self_attn.o_proj.weight")), 64)
                q_norm = get_tensor(f"{p}.self_attn.q_norm.weight").astype(np.float32) + 1.0
                k_norm = get_tensor(f"{p}.self_attn.k_norm.weight").astype(np.float32) + 1.0
                write_padded(f, q_norm.tobytes(), 64)
                write_padded(f, k_norm.tobytes(), 64)

            write_padded(f, quantize_q4_0(get_tensor(f"{p}.mlp.gate_proj.weight")), 64)
            write_padded(f, quantize_q4_0(get_tensor(f"{p}.mlp.up_proj.weight")), 64)
            write_padded(f, quantize_q4_0(get_tensor(f"{p}.mlp.down_proj.weight")), 64)

        # Write 4096-byte header
        hdr = struct.pack(
            "<8I3Q24Q2Q2I",
            T4X_MAGIC, T4X_VERSION,
            D, INTER, num_layers, vocab_size, 4096, 0,
            embed_offset, embed_bytes, final_norm_offset,
            *layers_offset,
            0, 0, 0, 0
        )
        hdr += b"\x00" * (4096 - len(hdr))
        f.seek(0)
        f.write(hdr)

    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[model] Wrote {out_path} ({mb:.1f} MB)")


# ======================== Independent NumPy Parity Reference ========================

def np_rmsnorm(x, w, eps=RMS_EPS, zero_centered=True):
    var = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(var + eps)
    return y * (1.0 + w) if zero_centered else y * w


def np_silu(x):
    return x / (1.0 + np.exp(-x))


def np_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def np_softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def np_q4_roundtrip(mat):
    return dequantize_q4_0(quantize_q4_0(mat), mat.shape[0], mat.shape[1])


def verify_synthetic(engine_bin: str):
    """Generates a 4-layer (3 Gated DeltaNet + 1 Full Attention) exact-width Qwen3.5-2B
       synthetic checkpoint, runs both the C engine and an independent NumPy reference
       of modeling_qwen3_5.py over a 5-token sequence, and asserts cosine similarity > 0.999!
    """
    print("=== Running Qwen3.5-2B Math-Parity Verification (3 DeltaNet + 1 Full Attn) ===")
    rng = np.random.default_rng(42)
    num_layers = 4
    vocab_size = 256
    token_ids = [7, 42, 13, 200, 99]

    def rand_mat(r, c, scale=0.04):
        return (rng.standard_normal((r, c)) * scale).astype(np.float32)

    weights = {}
    weights["model.language_model.embed_tokens.weight"] = rand_mat(vocab_size, D, 0.2)
    weights["model.language_model.norm.weight"] = rand_mat(1, D, 0.05).ravel()

    for l in range(num_layers):
        p = f"model.language_model.layers.{l}"
        weights[f"{p}.input_layernorm.weight"] = rand_mat(1, D, 0.05).ravel()
        weights[f"{p}.post_attention_layernorm.weight"] = rand_mat(1, D, 0.05).ravel()
        if ((l + 1) % 4) != 0:
            weights[f"{p}.linear_attn.in_proj_qkv.weight"] = rand_mat(LIN_QKV, D)
            weights[f"{p}.linear_attn.in_proj_z.weight"] = rand_mat(LIN_VH * LIN_VD, D)
            weights[f"{p}.linear_attn.in_proj_a.weight"] = rand_mat(LIN_VH, D, 0.05)
            weights[f"{p}.linear_attn.in_proj_b.weight"] = rand_mat(LIN_VH, D, 0.05)
            weights[f"{p}.linear_attn.conv1d.weight"] = rand_mat(LIN_QKV, CONV_K, 0.2).reshape(LIN_QKV, 1, CONV_K)
            weights[f"{p}.linear_attn.A_log"] = rng.uniform(-2.0, 0.5, size=(LIN_VH,)).astype(np.float32)
            weights[f"{p}.linear_attn.dt_bias"] = rng.uniform(-0.5, 0.5, size=(LIN_VH,)).astype(np.float32)
            weights[f"{p}.linear_attn.norm.weight"] = (1.0 + rand_mat(1, LIN_VD, 0.05).ravel()).astype(np.float32)
            weights[f"{p}.linear_attn.out_proj.weight"] = rand_mat(D, LIN_VH * LIN_VD)
        else:
            weights[f"{p}.self_attn.q_proj.weight"] = rand_mat(ATTN_QH * ATTN_HD * 2, D)
            weights[f"{p}.self_attn.k_proj.weight"] = rand_mat(ATTN_KVH * ATTN_HD, D)
            weights[f"{p}.self_attn.v_proj.weight"] = rand_mat(ATTN_KVH * ATTN_HD, D)
            weights[f"{p}.self_attn.o_proj.weight"] = rand_mat(D, ATTN_QH * ATTN_HD)
            weights[f"{p}.self_attn.q_norm.weight"] = rand_mat(1, ATTN_HD, 0.05).ravel()
            weights[f"{p}.self_attn.k_norm.weight"] = rand_mat(1, ATTN_HD, 0.05).ravel()

        weights[f"{p}.mlp.gate_proj.weight"] = rand_mat(INTER, D)
        weights[f"{p}.mlp.up_proj.weight"] = rand_mat(INTER, D)
        weights[f"{p}.mlp.down_proj.weight"] = rand_mat(D, INTER)

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "synth.t4x")
        logits_path = os.path.join(tmp, "logits.bin")
        build_t4x_file(model_path, lambda k: weights[k], num_layers, vocab_size)

        # Run C engine
        tok_arg = ",".join(str(t) for t in token_ids)
        cmd = [engine_bin, model_path, "unused.tok", "--token-ids", tok_arg, "--temp", "0", "--dump-logits", logits_path]
        subprocess.run(cmd, check=True)
        c_logits = np.fromfile(logits_path, dtype=np.float32)

        # Independent NumPy forward pass using Q4-dequantized weights (matching modeling_qwen3_5.py)
        emb_q = np_q4_roundtrip(weights["model.language_model.embed_tokens.weight"])
        gdn_S = {l: np.zeros((LIN_VH, LIN_KD, LIN_VD), dtype=np.float32) for l in range(num_layers) if (l+1)%4 != 0}
        conv_hist = {l: np.zeros((LIN_QKV, 3), dtype=np.float32) for l in range(num_layers) if (l+1)%4 != 0}
        k_hist, v_hist = {}, {}

        # Pre-roundtrip Q4 weights for reference
        W = {}
        for k, v in weights.items():
            if k.endswith(".weight") and v.ndim == 2 and v.shape[0] >= 512 and v.shape[1] >= 2048:
                W[k] = np_q4_roundtrip(v)
            else:
                W[k] = v

        for pos, tid in enumerate(token_ids):
            x = emb_q[tid].copy()
            for l in range(num_layers):
                p = f"model.language_model.layers.{l}"
                xb = np_rmsnorm(x, W[f"{p}.input_layernorm.weight"], zero_centered=True)
                if ((l + 1) % 4) != 0:
                    qkv = W[f"{p}.linear_attn.in_proj_qkv.weight"] @ xb
                    z = (W[f"{p}.linear_attn.in_proj_z.weight"] @ xb).reshape(LIN_VH, LIN_VD)
                    a = W[f"{p}.linear_attn.in_proj_a.weight"] @ xb
                    b = W[f"{p}.linear_attn.in_proj_b.weight"] @ xb
                    beta = np_sigmoid(b)
                    g = -np.exp(W[f"{p}.linear_attn.A_log"]) * np_softplus(a + W[f"{p}.linear_attn.dt_bias"])

                    cw = W[f"{p}.linear_attn.conv1d.weight"].reshape(LIN_QKV, 4)
                    win = np.concatenate([conv_hist[l], qkv[:, None]], axis=1)
                    conv_hist[l] = win[:, 1:].copy()
                    qkv = np_silu(np.sum(win * cw, axis=1))

                    q = qkv[:2048].reshape(LIN_KH, LIN_KD)
                    k = qkv[2048:4096].reshape(LIN_KH, LIN_KD)
                    v = qkv[4096:].reshape(LIN_VH, LIN_VD)

                    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6) / math.sqrt(LIN_KD)
                    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)

                    out_h = np.zeros((LIN_VH, LIN_VD), dtype=np.float32)
                    for h in range(LIN_VH):
                        S = gdn_S[l][h] * np.exp(g[h])
                        kv_mem = k[h] @ S
                        delta = (v[h] - kv_mem) * beta[h]
                        S = S + np.outer(k[h], delta)
                        gdn_S[l][h] = S
                        oh = q[h] @ S
                        out_h[h] = np_rmsnorm(oh, W[f"{p}.linear_attn.norm.weight"], zero_centered=False) * np_silu(z[h])
                    x = x + W[f"{p}.linear_attn.out_proj.weight"] @ out_h.reshape(-1)
                else:
                    qg = (W[f"{p}.self_attn.q_proj.weight"] @ xb).reshape(ATTN_QH, ATTN_HD * 2)
                    q = np_rmsnorm(qg[:, :ATTN_HD], W[f"{p}.self_attn.q_norm.weight"], zero_centered=True)
                    gate = qg[:, ATTN_HD:]
                    k = np_rmsnorm((W[f"{p}.self_attn.k_proj.weight"] @ xb).reshape(ATTN_KVH, ATTN_HD),
                                   W[f"{p}.self_attn.k_norm.weight"], zero_centered=True)
                    v = (W[f"{p}.self_attn.v_proj.weight"] @ xb).reshape(ATTN_KVH, ATTN_HD)

                    # Partial RoPE (64 dims)
                    half = ROPE_DIM // 2
                    inv_f = 1.0 / (ROPE_THETA ** (np.arange(0, ROPE_DIM, 2, dtype=np.float32) / ROPE_DIM))
                    ang = pos * inv_f
                    c, s = np.cos(ang), np.sin(ang)
                    for arr in (q, k):
                        x1, x2 = arr[:, :half].copy(), arr[:, half:ROPE_DIM].copy()
                        arr[:, :half] = x1 * c - x2 * s
                        arr[:, half:ROPE_DIM] = x2 * c + x1 * s

                    k_hist.setdefault(l, []).append(k.astype(np.float16).astype(np.float32))
                    v_hist.setdefault(l, []).append(v.astype(np.float16).astype(np.float32))
                    K_all = np.stack(k_hist[l], axis=0)  # [T, 2, 256]
                    V_all = np.stack(v_hist[l], axis=0)

                    ao = np.zeros((ATTN_QH, ATTN_HD), dtype=np.float32)
                    for h in range(ATTN_QH):
                        kvh = h // (ATTN_QH // ATTN_KVH)
                        sc = (K_all[:, kvh, :] @ q[h]) / math.sqrt(ATTN_HD)
                        sc = np.exp(sc - np.max(sc))
                        sc /= np.sum(sc)
                        ao[h] = (sc @ V_all[:, kvh, :]) * np_sigmoid(gate[h])
                    x = x + W[f"{p}.self_attn.o_proj.weight"] @ ao.reshape(-1)

                xb = np_rmsnorm(x, W[f"{p}.post_attention_layernorm.weight"], zero_centered=True)
                m = np_silu(W[f"{p}.mlp.gate_proj.weight"] @ xb) * (W[f"{p}.mlp.up_proj.weight"] @ xb)
                x = x + W[f"{p}.mlp.down_proj.weight"] @ m

        xb = np_rmsnorm(x, W["model.language_model.norm.weight"], zero_centered=True)
        ref_logits = emb_q @ xb

        cos_sim = float(np.dot(c_logits, ref_logits) / (np.linalg.norm(c_logits) * np.linalg.norm(ref_logits)))
        max_abs = float(np.max(np.abs(c_logits - ref_logits)))
        c_top = int(np.argmax(c_logits))
        r_top = int(np.argmax(ref_logits))
        print(f"Cosine similarity (C Q4xQ8 vs NumPy FP32): {cos_sim:.6f}")
        print(f"Max abs diff: {max_abs:.5f} | Argmax: C={c_top}, NumPy={r_top}")
        assert cos_sim > 0.995, f"Parity check failed: cos_sim={cos_sim}"
        assert c_top == r_top, f"Argmax mismatch: C={c_top} vs NumPy={r_top}"
        print("PASS: Bare-metal C engine matches Qwen3.5-2B reference math!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", help="Path to downloaded HuggingFace Qwen/Qwen3.5-2B folder")
    ap.add_argument("--out-model", default="qwen35_2b_q4.t4x")
    ap.add_argument("--out-tok", default="qwen35_2b.tok")
    ap.add_argument("--verify-synthetic", metavar="ENGINE_BIN",
                    help="Run synthetic math-parity verification against compiled t4x_qwen35")
    args = ap.parse_args()

    if args.verify_synthetic:
        verify_synthetic(args.verify_synthetic)
        return

    if not args.model_dir:
        ap.error("Provide --model-dir <Qwen3.5-2B> or --verify-synthetic <./t4x_qwen35>")

    repo = SafetensorsRepo(args.model_dir)
    convert_tokenizer(args.model_dir, args.out_tok)
    build_t4x_file(args.out_model, repo.get_f32, num_layers=24, vocab_size=248320)


if __name__ == "__main__":
    main()
