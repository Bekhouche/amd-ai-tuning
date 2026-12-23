"""Is HF eager decode bound by the host? Host enqueue time per decode step against wall time.

Builds the same Llama-3-8B-shaped model as llama_decode.py (random FP16, on the GPU), prefills,
then runs single-token forward passes with the KV cache. For each step it records the time for
the Python call to return without synchronizing (host enqueue time) and the wall time per step
over many steps with one synchronize at the end. If enqueue is close to wall time, the GPU waits
for the host and a faster GEMM cannot show.

    python hf_host_probe.py --json ../results/<card>_<os>/hf_host_probe_<card>_<os>.json [--tunableop]
"""
import argparse
import json
import os
import statistics
import time

ap = argparse.ArgumentParser()
ap.add_argument("--prompt", type=int, default=128)
ap.add_argument("--steps", type=int, default=64)
ap.add_argument("--tunableop", action="store_true")
ap.add_argument("--tunableop-file", default="tunableop_hf_probe.csv")
ap.add_argument("--json")
a = ap.parse_args()
if a.tunableop:
    os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
    os.environ["PYTORCH_TUNABLEOP_FILENAME"] = a.tunableop_file

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM  # noqa: E402

cfg = LlamaConfig(hidden_size=4096, intermediate_size=14336, num_hidden_layers=32,
                  num_attention_heads=32, num_key_value_heads=8, vocab_size=128256,
                  max_position_embeddings=8192, rope_theta=500000.0, tie_word_embeddings=False,
                  bos_token_id=None, eos_token_id=None, pad_token_id=0)


def decode(model, ids, steps, sync_each):
    cache = DynamicCache()
    out = model(ids, past_key_values=cache, use_cache=True)
    tok = out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    enq = []
    t0 = time.perf_counter()
    for _ in range(steps):
        t = time.perf_counter()
        out = model(tok, past_key_values=cache, use_cache=True)
        tok = out.logits[:, -1:].argmax(-1)  # stays on the GPU, no sync
        enq.append(time.perf_counter() - t)
        if sync_each:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / steps, enq


def main():
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float16)
    with torch.device("cuda"):
        model = LlamaForCausalLM(cfg).eval()
    torch.set_default_dtype(torch.float32)
    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name} ({p.gcnArchName}), torch {torch.__version__}, transformers {transformers.__version__}; "
          f"TunableOp {'on' if a.tunableop else 'off'}")
    ids = torch.randint(1, cfg.vocab_size, (1, a.prompt), device="cuda")
    with torch.inference_mode():
        for _ in range(2):
            decode(model, ids, 16, False)  # warm-up and tuning
        wall, enq = decode(model, ids, a.steps, False)
        wall_sync, enq_sync = decode(model, ids, a.steps, True)
    r = dict(wall_ms=wall * 1e3, enqueue_ms_median=statistics.median(enq) * 1e3,
             wall_ms_sync_each=wall_sync * 1e3, enqueue_ms_median_sync_each=statistics.median(enq_sync) * 1e3)
    print(f"no sync per step: wall {r['wall_ms']:.2f} ms/token, host enqueue {r['enqueue_ms_median']:.2f} ms")
    print(f"sync each step  : wall {r['wall_ms_sync_each']:.2f} ms/token, host enqueue {r['enqueue_ms_median_sync_each']:.2f} ms")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(device=p.name, torch=torch.__version__, transformers=transformers.__version__,
                           tunableop=a.tunableop, prompt=a.prompt, steps=a.steps, **r), f, indent=1)


if __name__ == "__main__":
    main()
    os._exit(0)  # shortcut: skips interpreter teardown, which hangs on some ROCm Windows exits
