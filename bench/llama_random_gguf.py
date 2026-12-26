"""Write a Llama-3-8B-shaped F16 GGUF with random weights, for llama-bench without downloading a model.

Decode and prefill speed depend on the shapes and the weight format, not on the weight values, so
llama-bench on this file times the same kernels as on the real model (the generated text is noise).
The hyperparameters and the tokenizer come from llama.cpp's own models/ggml-vocab-llama-bpe.gguf
(Llama-3 vocabulary, 32 layers, 4096 / 14336, 32 heads, 8 KV heads). Quantize with llama-quantize.

    python llama_random_gguf.py <llama.cpp dir> <out.gguf> [--layers 32]

Tensors are streamed to the file one at a time, so peak RAM is about one 1 GB embedding.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("llama_cpp", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--layers", type=int, default=32)
a = ap.parse_args()
sys.path.insert(0, str(a.llama_cpp / "gguf-py"))
import gguf  # noqa: E402

src = gguf.GGUFReader(a.llama_cpp / "models" / "ggml-vocab-llama-bpe.gguf")
kv = {k: f for k, f in src.fields.items() if not k.startswith("GGUF.")}
hp = {k: kv[f"llama.{k}"].contents() for k in ("embedding_length", "feed_forward_length", "attention.head_count",
                                                 "attention.head_count_kv", "vocab_size")}
d, ff, nh, nkv, V = (hp[k] for k in ("embedding_length", "feed_forward_length", "attention.head_count",
                                      "attention.head_count_kv", "vocab_size"))
dkv = d // nh * nkv

w = gguf.GGUFWriter(a.out, "llama")
for k, f in kv.items():
    if k in ("general.architecture", "general.file_type", "general.name", "llama.block_count"):
        continue
    t = f.types[0]
    if t == gguf.GGUFValueType.ARRAY:
        w.add_key_value(k, f.contents(), t, sub_type=f.types[1])
    else:
        w.add_key_value(k, f.contents(), t)
w.add_block_count(a.layers)
w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
w.add_name("random-llama-3-8b-shape")

# (name, numpy shape [rows, cols], dtype); ggml stores [cols, rows], the writer reverses
shapes = [("token_embd.weight", (V, d), np.float16)]
for i in range(a.layers):
    b = f"blk.{i}."
    shapes += [(b + "attn_norm.weight", (d,), np.float32), (b + "attn_q.weight", (d, d), np.float16),
               (b + "attn_k.weight", (dkv, d), np.float16), (b + "attn_v.weight", (dkv, d), np.float16),
               (b + "attn_output.weight", (d, d), np.float16), (b + "ffn_norm.weight", (d,), np.float32),
               (b + "ffn_gate.weight", (ff, d), np.float16), (b + "ffn_up.weight", (ff, d), np.float16),
               (b + "ffn_down.weight", (d, ff), np.float16)]
shapes += [("output_norm.weight", (d,), np.float32), ("output.weight", (V, d), np.float16)]
for name, shp, dt in shapes:
    w.add_tensor_info(name, shp, np.dtype(dt), int(np.prod(shp)) * np.dtype(dt).itemsize)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
rng = np.random.default_rng(0)
for name, shp, dt in shapes:
    # norms at 1, weights ~N(0, 0.02): keeps activations finite through 32 layers
    t = np.ones(shp, dt) if len(shp) == 1 else (rng.standard_normal(shp, np.float32) * 0.02).astype(dt)
    w.write_tensor_data(t)
w.close()
print(f"wrote {a.out} ({a.out.stat().st_size / 2**30:.2f} GiB, {len(shapes)} tensors)")
