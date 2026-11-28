"""Generate all four Phase 2 publication figures at 300 dpi using Matplotlib Agg."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CHUNKS,
    NUM_BINS,
    PATTERNS,
    PLOTS_DIR,
    ensure_project_directories,
    get_dataset_csv_path,
)
from src.validate_data import compute_histogram, compute_probabilities, validate_all_datasets


def generate_phase2_figures() -> List[Path]:
    """Generate and save all 4 Phase 2 analysis plots at 300 dpi."""
    ensure_project_directories()
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )

    summary_df, chunk_df, report = validate_all_datasets()
    datasets: Dict[str, pd.DataFrame] = {
        pattern: pd.read_csv(get_dataset_csv_path(pattern)) for pattern in PATTERNS
    }

    saved_paths: List[Path] = []
    palette = ["#2b6cb0", "#dd6b20", "#c53030", "#2f855a"]
    bins = np.arange(NUM_BINS)

    # 1. 2x2 grid of value histograms
    fig1, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, pattern, color in zip(axes.flat, PATTERNS, palette):
        vals = datasets[pattern]["value"].to_numpy()
        hist = compute_histogram(vals, num_bins=NUM_BINS)
        ax.bar(bins, hist, width=1.0, color=color, alpha=0.88)
        row = summary_df.loc[summary_df["dataset"] == pattern].iloc[0]
        ax.set_title(
            f"{pattern} (H_norm={row['normalized_entropy']:.3f}, P_coll={row['collision_prob']:.4f})"
        )
        ax.set_xlabel("Bin (value)")
        ax.set_ylabel("Element Count")
    fig1.suptitle(
        "Phase 2 Value Histograms Across Skew Patterns (N=100,000, 256 Bins)",
        fontsize=13,
        fontweight="bold",
    )
    fig1.tight_layout()
    fig1_path = PLOTS_DIR / "01_value_histograms_2x2.png"
    fig1.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.close(fig1)
    saved_paths.append(fig1_path)

    # 2. Bar chart comparing normalized entropy and collision probability
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(PATTERNS))
    ordered = summary_df.set_index("dataset").loc[list(PATTERNS)]

    bars1 = ax1.bar(x, ordered["normalized_entropy"], color="#3182ce", width=0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(PATTERNS, rotation=15)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Normalized Shannon Entropy [0, 1]")
    ax1.set_title("Normalized Entropy by Pattern")
    for bar in bars1:
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{bar.get_height():.3f}",
            ha="center",
            fontsize=9,
        )

    bars2 = ax2.bar(x, ordered["collision_prob"], color="#e53e3e", width=0.55)
    ax2.set_xticks(x)
    ax2.set_xticklabels(PATTERNS, rotation=15)
    ax2.set_ylim(0, max(ordered["collision_prob"]) * 1.18)
    ax2.set_ylabel("Collision Probability sum(p_i^2)")
    ax2.set_title("Collision Probability by Pattern")
    for bar in bars2:
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.004,
            f"{bar.get_height():.4f}",
            ha="center",
            fontsize=9,
        )

    fig2.suptitle(
        "Skew Characterization: Entropy vs. Collision Probability",
        fontsize=12,
        fontweight="bold",
    )
    fig2.tight_layout()
    fig2_path = PLOTS_DIR / "02_entropy_collision_comparison.png"
    fig2.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    saved_paths.append(fig2_path)

    # 3. Heatmap for dynamic_skew (chunks on y, bins on x)
    dyn_df = datasets["dynamic_skew"]
    heatmap_mat = np.zeros((CHUNKS, NUM_BINS), dtype=np.float64)
    for cid in range(CHUNKS):
        vals = dyn_df.loc[dyn_df["chunk_id"] == cid, "value"].to_numpy()
        heatmap_mat[cid] = compute_probabilities(compute_histogram(vals, num_bins=NUM_BINS))

    fig3, ax3 = plt.subplots(figsize=(12, 4.8))
    im = ax3.imshow(heatmap_mat, aspect="auto", cmap="inferno", interpolation="nearest")
    ax3.set_xlabel("Histogram Bin (0-255)")
    ax3.set_ylabel("Chunk ID")
    ax3.set_yticks(np.arange(CHUNKS))
    ax3.set_title("dynamic_skew Per-Chunk Probability Heatmap (Rotation Stride = 25 Bins/Chunk)")
    cbar = fig3.colorbar(im, ax=ax3)
    cbar.set_label("Bin Probability p_i")
    fig3.tight_layout()
    fig3_path = PLOTS_DIR / "03_dynamic_skew_heatmap.png"
    fig3.savefig(fig3_path, dpi=300, bbox_inches="tight")
    plt.close(fig3)
    saved_paths.append(fig3_path)

    # 4. Line plot of consecutive-chunk JSD for all four datasets
    fig4, ax4 = plt.subplots(figsize=(10, 5))
    markers = {"uniform": "o", "moderate_skew": "s", "extreme_skew": "^", "dynamic_skew": "D"}
    line_colors = {
        "uniform": "#2b6cb0",
        "moderate_skew": "#dd6b20",
        "extreme_skew": "#c53030",
        "dynamic_skew": "#2f855a",
    }
    for pattern in PATTERNS:
        sub = chunk_df.loc[(chunk_df["dataset"] == pattern) & (chunk_df["chunk_id"] > 0)]
        ax4.plot(
            sub["chunk_id"],
            sub["jsd_prev"],
            marker=markers[pattern],
            color=line_colors[pattern],
            linewidth=2.0,
            label=pattern,
        )
    ax4.axhline(
        report["jsd_threshold"],
        color="black",
        linestyle="--",
        linewidth=1.4,
        label=f"Data-derived JSD threshold ({report['jsd_threshold']:.3f})",
    )
    ax4.set_xlabel("Chunk ID (compared against Chunk ID - 1)")
    ax4.set_ylabel("Jensen-Shannon Divergence (bits, [0, 1])")
    ax4.set_xticks(range(1, CHUNKS))
    ax4.set_ylim(-0.02, 0.75)
    ax4.set_title("Consecutive-Chunk Jensen-Shannon Divergence (Static vs. Dynamic Skew)")
    ax4.legend(loc="center right", frameon=True)
    fig4.tight_layout()
    fig4_path = PLOTS_DIR / "04_consecutive_chunk_jsd.png"
    fig4.savefig(fig4_path, dpi=300, bbox_inches="tight")
    plt.close(fig4)
    saved_paths.append(fig4_path)

    return saved_paths


def main() -> None:
    """CLI entry point to render and report all Phase 2 figures."""
    paths = generate_phase2_figures()
    for p in paths:
        print(f"Saved {p} ({p.stat().st_size} B)")


if __name__ == "__main__":
    main()
