import csv
import time
from pathlib import Path

import torch
from vllm import LLM, SamplingParams


MODEL_PATH = "/home/xue/workspace/models/opt-125m"
OUT_CSV = Path("result/vllm_benchmark_results.csv")


def gpu_mem_mb():
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.max_memory_allocated() / 1024 / 1024


def make_prompt(repeat: int) -> str:
    base = "Explain what KV Cache is and why it improves LLM inference."
    return base * repeat


def run_case(llm, case_name, batch_size, prompt_repeat, max_tokens):
    prompts = [make_prompt(prompt_repeat) for _ in range(batch_size)]
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    input_tokens = sum(len(o.prompt_token_ids) for o in outputs)
    output_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    total_tokens = input_tokens + output_tokens

    return {
        "case": case_name,
        "batch_size": batch_size,
        "prompt_repeat": prompt_repeat,
        "max_tokens": max_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "latency_s": round(elapsed, 4),
        "output_tokens_per_s": round(output_tokens / elapsed, 4),
        "total_tokens_per_s": round(total_tokens / elapsed, 4),
        "peak_gpu_mem_mb": round(gpu_mem_mb(), 2),
    }


def main():
    llm = LLM(
        model=MODEL_PATH,
        gpu_memory_utilization=0.5,
        max_model_len=1024,
        enforce_eager=True,
    )

    cases = []

    for batch in [1, 2, 4, 8]:
        cases.append(("batch_sweep", batch, 8, 32))

    for max_tokens in [16, 32, 64]:
        cases.append(("output_len_sweep", 4, 8, max_tokens))

    for prompt_repeat in [1, 8, 32]:
        cases.append(("prompt_len_sweep", 4, prompt_repeat, 32))

    rows = []
    for case_name, batch_size, prompt_repeat, max_tokens in cases:
        print(
            f"Running {case_name}: "
            f"batch={batch_size}, prompt_repeat={prompt_repeat}, max_tokens={max_tokens}"
        )
        row = run_case(llm, case_name, batch_size, prompt_repeat, max_tokens)
        print(row)
        rows.append(row)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved results to {OUT_CSV.resolve()}")


if __name__ == "__main__":
    main()