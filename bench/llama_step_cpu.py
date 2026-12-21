"""Is batch-1 decode CPU-bound? Time one decode step's CPU enqueue time vs its completion time.

If enqueue ~= completion, the GPU waits on Python/launches and faster GEMMs cannot help.
    python llama_step_cpu.py [--tunableop-file build/<host>/tunableop_llama8b0.csv]
"""
import argparse, os, statistics, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("--tunableop-file"); ap.add_argument("--layers", type=int, default=32)
ap.add_argument("--hang-s", type=int, default=600, help="dump stacks and exit if not done by then")
a = ap.parse_args()
import faulthandler; faulthandler.dump_traceback_later(a.hang_s, exit=True)
if a.tunableop_file:  # use saved tuning, no new tuning
    os.environ.update(PYTORCH_TUNABLEOP_ENABLED="1", PYTORCH_TUNABLEOP_TUNING="0",
                      PYTORCH_TUNABLEOP_FILENAME=a.tunableop_file.replace("0.csv", ".csv"))
import torch
from transformers import LlamaConfig, LlamaForCausalLM, DynamicCache
cfg = LlamaConfig(hidden_size=4096, intermediate_size=14336, num_hidden_layers=a.layers, num_attention_heads=32,
                  num_key_value_heads=8, vocab_size=128256, max_position_embeddings=8192, rope_theta=500000.0,
                  tie_word_embeddings=False)
torch.manual_seed(0); torch.set_default_dtype(torch.float16)
with torch.device("cuda"):
    m = LlamaForCausalLM(cfg).eval()
print("model built", flush=True)
ids = torch.randint(1, cfg.vocab_size, (1, 128), device="cuda")
enq, done = [], []
with torch.no_grad():
    cache = DynamicCache(); out = m(ids, past_key_values=cache, use_cache=True)
    tok = out.logits[:, -1:].argmax(-1); torch.cuda.synchronize(); print("prefill done", flush=True)
    for i in range(60):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = m(tok, past_key_values=cache, use_cache=True)
        t1 = time.perf_counter(); torch.cuda.synchronize(); t2 = time.perf_counter()
        tok = out.logits[:, -1:].argmax(-1)
        if i % 20 == 0: print("step", i, flush=True)
        if i >= 10: enq.append(t1 - t0); done.append(t2 - t0)
print(f"tunableop={'on' if a.tunableop_file else 'off'}: per decode step, CPU enqueue {statistics.median(enq)*1e3:.1f} ms, "
      f"complete {statistics.median(done)*1e3:.1f} ms, GPU tail after enqueue {statistics.median(d-e for d,e in zip(done,enq))*1e3:.1f} ms")
# shortcut: on Windows ROCm this script hangs at interpreter shutdown (spinning on one core); skip teardown.
sys.stdout.flush(); os._exit(0)
