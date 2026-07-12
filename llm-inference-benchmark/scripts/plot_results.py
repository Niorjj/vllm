from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


CSV_PATH = Path("result/vllm_benchmark_results.csv")
OUT_DIR = Path("result/figures")
OUT_DIR.mkdir(exist_ok=True)


def save_plot(fig_name):
    path = OUT_DIR / fig_name
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    print(f"saved: {path}")
    plt.close()


def plot_batch_sweep(df):
    data = df[df["case"] == "batch_sweep"].sort_values("batch_size")

    plt.figure(figsize=(7, 4))
    plt.plot(data["batch_size"], data["output_tokens_per_s"], marker="o")
    plt.xlabel("Batch size")
    plt.ylabel("Output tokens / s")
    plt.title("Batch Size vs Output Throughput")
    plt.grid(True, alpha=0.3)
    save_plot("batch_size_vs_output_throughput.png")

    plt.figure(figsize=(7, 4))
    plt.plot(data["batch_size"], data["latency_s"], marker="o", color="tab:orange")
    plt.xlabel("Batch size")
    plt.ylabel("Latency (s)")
    plt.title("Batch Size vs Latency")
    plt.grid(True, alpha=0.3)
    save_plot("batch_size_vs_latency.png")

    plt.figure(figsize=(7, 4))
    plt.plot(data["batch_size"], data["peak_gpu_mem_mb"], marker="o", color="tab:green")
    plt.xlabel("Batch size")
    plt.ylabel("Peak GPU Memory (MB)")
    plt.title("Batch Size vs Peak GPU Memory")
    plt.grid(True, alpha=0.3)
    save_plot("batch_size_vs_gpu_memory.png")


def plot_prompt_len_sweep(df):
    data = df[df["case"] == "prompt_len_sweep"].sort_values("input_tokens")

    plt.figure(figsize=(7, 4))
    plt.plot(data["input_tokens"], data["latency_s"], marker="o", color="tab:red")
    plt.xlabel("Input tokens")
    plt.ylabel("Latency (s)")
    plt.title("Prompt Length vs Latency")
    plt.grid(True, alpha=0.3)
    save_plot("prompt_length_vs_latency.png")


def plot_output_len_sweep(df):
    data = df[df["case"] == "output_len_sweep"].sort_values("max_tokens")

    plt.figure(figsize=(7, 4))
    plt.plot(data["max_tokens"], data["output_tokens_per_s"], marker="o", color="tab:purple")
    plt.xlabel("Max output tokens")
    plt.ylabel("Output tokens / s")
    plt.title("Output Length vs Decode Throughput")
    plt.grid(True, alpha=0.3)
    save_plot("output_length_vs_output_throughput.png")

    plt.figure(figsize=(7, 4))
    plt.plot(data["max_tokens"], data["latency_s"], marker="o", color="tab:brown")
    plt.xlabel("Max output tokens")
    plt.ylabel("Latency (s)")
    plt.title("Output Length vs Latency")
    plt.grid(True, alpha=0.3)
    save_plot("output_length_vs_latency.png")


def main():
    df = pd.read_csv(CSV_PATH)

    plot_batch_sweep(df)
    plot_prompt_len_sweep(df)
    plot_output_len_sweep(df)

    print(f"\nAll figures saved to: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()