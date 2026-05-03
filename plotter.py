"""Plot generation for benchmark outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def plot_recall_vs_dataset_size(df: pd.DataFrame, output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(data=df, x="dataset_size", y="recall_at_10", hue="engine", marker="o", ax=ax)
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Recall@10 vs Dataset Size")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_qps_vs_dataset_size(df: pd.DataFrame, output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(data=df, x="dataset_size", y="qps", hue="engine", marker="o", ax=ax)
    ax.set_xscale("log")
    ax.set_title("Queries Per Second vs Dataset Size")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_build_time_comparison(df: pd.DataFrame, output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=df, x="dataset_size", y="build_time_seconds", hue="engine", ax=ax)
    ax.set_title("Index Build Time Comparison")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_memory_footprint(df: pd.DataFrame, output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=df, x="dataset_size", y="memory_mb", hue="engine", ax=ax)
    ax.set_title("Memory Footprint by Engine and Dataset Size")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_recall_qps_tradeoff(df: pd.DataFrame, output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df, x="recall_at_10", y="qps", hue="engine", style="dataset_size", s=100, ax=ax)
    for _, row in df.iterrows():
        ax.annotate(str(int(row["dataset_size"])), (row["recall_at_10"], row["qps"]))
    ax.set_title("Recall vs QPS Tradeoff")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_concurrency_latency(df: pd.DataFrame, output_path: str | Path) -> None:
    plot_df = df.copy()
    if "dataset_size" in plot_df.columns:
        plot_df["scenario"] = plot_df.apply(
            lambda r: f"{int(r['num_clients'])}c/{int(r['dataset_size'])}", axis=1
        )
        hue_col = "scenario"
    else:
        hue_col = "num_clients"

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=plot_df, x="engine", y="mean_latency_ms", hue=hue_col, ax=ax)
    # Draw p95 as small error bars above mean.
    for patch, (_, row) in zip(ax.patches, plot_df.iterrows(), strict=False):
        x = patch.get_x() + patch.get_width() / 2
        y = row["mean_latency_ms"]
        p95 = row["p95_latency_ms"]
        ax.plot([x, x], [y, p95], color="black", linewidth=1)
    ax.set_title("Latency Under Concurrent Queries")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_concurrency_throughput(df: pd.DataFrame, output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    if "dataset_size" in df.columns:
        sns.lineplot(
            data=df,
            x="num_clients",
            y="throughput_qps",
            hue="engine",
            style="dataset_size",
            marker="o",
            ax=ax,
        )
    else:
        sns.lineplot(data=df, x="num_clients", y="throughput_qps", hue="engine", marker="o", ax=ax)
    ax.set_title("Throughput vs Concurrency Level")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_all_plots(metrics_dict: dict, output_dir: str | Path) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    recall_qps_df = metrics_dict["recall_qps"]
    build_df = metrics_dict["build"]
    concurrency_df = metrics_dict["concurrency"]

    plot_recall_vs_dataset_size(recall_qps_df, out / "recall_vs_dataset_size.png")
    print("Saved plot: recall_vs_dataset_size.png")
    plot_qps_vs_dataset_size(recall_qps_df, out / "qps_vs_dataset_size.png")
    print("Saved plot: qps_vs_dataset_size.png")
    plot_build_time_comparison(build_df, out / "build_time_comparison.png")
    print("Saved plot: build_time_comparison.png")
    plot_memory_footprint(build_df, out / "memory_footprint.png")
    print("Saved plot: memory_footprint.png")
    plot_recall_qps_tradeoff(recall_qps_df, out / "recall_qps_tradeoff.png")
    print("Saved plot: recall_qps_tradeoff.png")
    plot_concurrency_latency(concurrency_df, out / "concurrency_latency.png")
    print("Saved plot: concurrency_latency.png")
    plot_concurrency_throughput(concurrency_df, out / "concurrency_throughput.png")
    print("Saved plot: concurrency_throughput.png")
