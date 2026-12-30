"""vLLM decode time with VLLM_ROCM_USE_SKINNY_GEMM on and off (one setting per process, set it in the environment).

Random Llama-3-8B weights (vLLM's dummy loader, from a config.json only), FP16, no tokenizer. For each batch size
the decode time per token is (time to generate T tokens - time to generate 1 token) / (T - 1), so prefill and
request setup cancel out. vLLM v0.19.0 sends n = 1 to 4 tokens per GEMM to wvSplitK on gfx1x when the flag is on;
batch 8 is a control that takes F.linear either way.

  VLLM_ROCM_USE_SKINNY_GEMM=1 python bench/vllm_skinny_ab.py --model-dir ~/models/llama3-8b-config --out a.jsonl
  VLLM_ROCM_USE_SKINNY_GEMM=1 python bench/vllm_skinny_ab.py --model-dir ... --check   # eager + profiler: GEMM kernels per step
"""
import argparse, json, os, time

LLAMA3_8B = {
    "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 4096, "intermediate_size": 14336,
    "num_attention_heads": 32, "num_key_value_heads": 8, "num_hidden_layers": 32, "vocab_size": 128256,
    "max_position_embeddings": 8192, "rms_norm_eps": 1e-5, "rope_theta": 500000.0, "hidden_act": "silu",
    "tie_word_embeddings": False, "bos_token_id": 128000, "eos_token_id": 128001, "torch_dtype": "float16",
    "attention_bias": False, "mlp_bias": False,
}


def main():  # vLLM spawns its engine process, which re-imports this file
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="folder for config.json (written if missing)")
    ap.add_argument("--batches", default="1,2,4,8")
    ap.add_argument("--prompt", type=int, default=128, help="prompt tokens per request")
    ap.add_argument("--tokens", type=int, default=129, help="T, generated tokens in the long run")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", help="jsonl file to append results to")
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    ap.add_argument("--check", action="store_true", help="eager mode, profile one batch-1 and one batch-8 generate")
    a = ap.parse_args()

    os.makedirs(a.model_dir, exist_ok=True)
    cfg = os.path.join(a.model_dir, "config.json")
    if not os.path.exists(cfg):
        json.dump(LLAMA3_8B, open(cfg, "w"), indent=1)
    if a.check:  # keep the engine in this process so the profiler sees its kernels
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    from vllm import LLM, SamplingParams  # noqa: E402  (after the config exists)
    from vllm.inputs import TokensPrompt  # noqa: E402
    import torch  # noqa: E402

    skinny = os.environ.get("VLLM_ROCM_USE_SKINNY_GEMM", "1")  # vLLM's default is on
    llm = LLM(model=a.model_dir, load_format="dummy", dtype="float16", skip_tokenizer_init=True, max_model_len=1024,
              gpu_memory_utilization=a.gpu_mem, enforce_eager=a.check, seed=0)


    def prompts(b):
        return [TokensPrompt(prompt_token_ids=[(1000 + 7 * i + j) % 128000 for j in range(a.prompt)]) for i in range(b)]


    def gen(b, t):
        sp = SamplingParams(max_tokens=t, min_tokens=t, ignore_eos=True, temperature=0.0, detokenize=False)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = llm.generate(prompts(b), sp, use_tqdm=False)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        assert all(len(o.outputs[0].token_ids) == t for o in out), "a request stopped early"
        return dt


    if a.check:
        from torch.profiler import profile, ProfilerActivity
        for b in (1, 8):
            gen(b, 4)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                gen(b, 9)
            names = {}
            for e in prof.events():
                if e.device_type.name == "CUDA":
                    names[e.name] = names.get(e.name, 0) + 1
            gemm = {k: v for k, v in names.items() if any(s in k.lower() for s in ("wvsplitk", "llmm1", "gemm", "cijk", "matmul"))}
            print(f"skinny={skinny} batch {b}: GEMM-like kernels over 9 tokens")
            for k, v in sorted(gemm.items(), key=lambda kv: -kv[1])[:8]:
                print(f"  {v:6d}  {k[:110]}")
        return

    for b in (int(x) for x in a.batches.split(",")):
        gen(b, a.tokens)  # warm-up: graph capture for this batch size, allocator
        for r in range(a.reps):
            t1, tT = gen(b, 1), gen(b, a.tokens)
            ms = 1000 * (tT - t1) / (a.tokens - 1)
            row = {"skinny": skinny, "batch": b, "rep": r + 1, "prompt": a.prompt, "tokens": a.tokens,
                   "t1_s": round(t1, 4), "tT_s": round(tT, 4), "ms_per_step": round(ms, 3), "tok_s": round(1000 * b / ms, 1)}
            print(json.dumps(row), flush=True)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
