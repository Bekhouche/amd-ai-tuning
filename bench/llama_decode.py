"""End-to-end batch-1 decode speed of a Llama-3-8B-shaped model in PyTorch eager (transformers).

The model is built from the Llama-3-8B config with random FP16 weights, directly on
the GPU, so nothing is downloaded. Speed does not depend on the weight values.
Decode rate = new tokens / (time of generate(prompt, n+1 tokens) - time of generate(prompt, 1 token)),
so the prefill is subtracted. EOS is disabled so every run generates exactly n tokens.

    python llama_decode.py --json ../results/llama8b_decode_<card>_<os>.json [--tunableop]

--tunableop sets PYTORCH_TUNABLEOP_ENABLED=1 before torch is imported; tuning happens in
the warm-up runs and is saved to --tunableop-file.
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--prompt", type=int, default=128)
ap.add_argument("--new", type=int, default=128)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--layers", type=int, default=32)
ap.add_argument("--tunableop", action="store_true")
ap.add_argument("--tunableop-file", default="tunableop_llama8b.csv")
ap.add_argument("--json")
a = ap.parse_args()

if a.tunableop:
    os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
    os.environ["PYTORCH_TUNABLEOP_FILENAME"] = a.tunableop_file

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

cfg = LlamaConfig(hidden_size=4096, intermediate_size=14336, num_hidden_layers=a.layers,
                  num_attention_heads=32, num_key_value_heads=8, vocab_size=128256,
                  max_position_embeddings=8192, rope_theta=500000.0, tie_word_embeddings=False,
                  bos_token_id=None, eos_token_id=None, pad_token_id=0)


def main():
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float16)
    with torch.device("cuda"):
        model = LlamaForCausalLM(cfg).eval()
    torch.set_default_dtype(torch.float32)
    nparam = sum(p.numel() for p in model.parameters())
    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name} ({p.gcnArchName}), torch {torch.__version__}, transformers {transformers.__version__}")
    print(f"model: Llama-3-8B shape, {a.layers} layers, {nparam / 1e9:.2f} B params, "
          f"{nparam * 2 / 2**30:.1f} GiB FP16; TunableOp {'on' if a.tunableop else 'off'}")

    ids = torch.randint(1, cfg.vocab_size, (1, a.prompt), device="cuda")

    def gen(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, min_new_tokens=n,
                                 do_sample=False, eos_token_id=None, pad_token_id=0)
        torch.cuda.synchronize()
        assert out.shape[1] == a.prompt + n, out.shape
        return time.perf_counter() - t0

    for _ in range(2):  # warm-up (and TunableOp tuning for every shape that appears)
        gen(1); gen(a.new + 1)
    pre, full = [], []
    for _ in range(a.reps):
        pre.append(gen(1)); full.append(gen(a.new + 1))
    t_pre, t_full = statistics.median(pre), statistics.median(full)
    tps = a.new / (t_full - t_pre)
    gbs = nparam * 2 / ((t_full - t_pre) / a.new) / 1e9  # weight bytes read per token (lower bound)
    print(f"prefill {a.prompt} tok: {t_pre * 1e3:.1f} ms; decode: {tps:.1f} tok/s "
          f"({1e3 / tps:.2f} ms/token, >= {gbs:.0f} GB/s of weights)")
    print("decode tok/s per rep:", [round(a.new / (f - q), 1) for f, q in zip(full, pre)])
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"meta": {"device": p.name, "arch": p.gcnArchName, "torch": torch.__version__,
                                "hip": torch.version.hip, "transformers": transformers.__version__,
                                "os": platform.platform(), "python": sys.version.split()[0],
                                "tunableop": a.tunableop, "layers": a.layers, "params": nparam,
                                "prompt": a.prompt, "new": a.new, "reps": a.reps},
                       "prefill_s": pre, "full_s": full, "decode_tok_s": tps, "weight_gbs": gbs}, f, indent=2)


if __name__ == "__main__":
    main()
