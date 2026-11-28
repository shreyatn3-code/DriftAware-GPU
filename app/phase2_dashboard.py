"""Interactive Phase 2 Streamlit + Plotly exploration dashboard for DriftAware GPU."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHUNKS, N, NUM_BINS, PATTERNS, SEED
from src.data_generator import generate_dataset
from src.validate_data import compute_chunk_metrics, compute_histogram, compute_probabilities


@st.cache_data(show_spinner=False)
def cached_generate_and_analyze(
    pattern: str,
    n_rows: int,
    num_bins: int,
    chunks: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Generate a dataset and compute per-chunk metrics and probability matrix."""
    df = generate_dataset(
        pattern=pattern,
        n=n_rows,
        num_bins=num_bins,
        chunks=chunks,
        seed=seed,
    )

    chunk_records: List[Dict[str, float]] = []
    prob_matrix = np.zeros((chunks, num_bins), dtype=np.float64)
    prev_probs = None

    for cid in range(chunks):
        vals = df.loc[df["chunk_id"] == cid, "value"].to_numpy()
        metrics, probs = compute_chunk_metrics(vals, num_bins=num_bins, prev_probs=prev_probs)
        prob_matrix[cid] = probs
        chunk_records.append({"chunk_id": float(cid), **metrics})
        prev_probs = probs

    metrics_df = pd.DataFrame(chunk_records)
    metrics_df["chunk_id"] = metrics_df["chunk_id"].astype(int)
    return df, metrics_df, prob_matrix


def main() -> None:
    """Render the DriftAware GPU Phase 2 interactive dashboard."""
    st.set_page_config(page_title="DriftAware GPU — Phase 2 Explorer", layout="wide")
    st.title("DriftAware GPU — Phase 2 Workload & Drift Explorer")
    st.caption(
        "Interactive CPU-only explorer using src/data_generator.py and src/validate_data.py."
    )

    st.sidebar.header("Workload Configuration")
    pattern = st.sidebar.selectbox("Skew Pattern", list(PATTERNS), index=3)
    raw_rows = st.sidebar.slider("Total Rows (N)", min_value=2_000, max_value=200_000, value=N, step=1_000)
    num_bins = st.sidebar.slider("Histogram Bins", min_value=16, max_value=512, value=NUM_BINS, step=16)
    chunks = st.sidebar.slider("Number of Chunks", min_value=2, max_value=40, value=CHUNKS, step=1)
    seed = int(st.sidebar.number_input("Seed", min_value=0, max_value=1_000_000, value=SEED, step=1))

    if raw_rows % chunks != 0:
        effective_rows = max(chunks, (raw_rows // chunks) * chunks)
        st.sidebar.warning(
            f"Rows ({raw_rows}) is not divisible by chunks ({chunks}). "
            f"Adjusted to {effective_rows} rows ({effective_rows // chunks} per chunk)."
        )
    else:
        effective_rows = raw_rows

    selected_chunk = st.sidebar.slider(
        "Selected Chunk ID", min_value=0, max_value=chunks - 1, value=0, step=1
    )
    generate_clicked = st.sidebar.button("Generate", type="primary")

    if "active_params" not in st.session_state or generate_clicked:
        st.session_state["active_params"] = (
            pattern,
            effective_rows,
            num_bins,
            chunks,
            seed,
        )

    active_pattern, active_rows, active_bins, active_chunks, active_seed = st.session_state[
        "active_params"
    ]
    if active_chunks != chunks or (
        (
            active_pattern,
            active_rows,
            active_bins,
            active_chunks,
            active_seed,
        )
        != (pattern, effective_rows, num_bins, chunks, seed)
    ):
        # Keep visualizations responsive when sliders move while still honoring Generate button.
        active_pattern, active_rows, active_bins, active_chunks, active_seed = (
            pattern,
            effective_rows,
            num_bins,
            chunks,
            seed,
        )
        st.session_state["active_params"] = (
            active_pattern,
            active_rows,
            active_bins,
            active_chunks,
            active_seed,
        )

    df, metrics_df, prob_matrix = cached_generate_and_analyze(
        active_pattern, active_rows, active_bins, active_chunks, active_seed
    )

    chunk_idx = min(selected_chunk, active_chunks - 1)
    chunk_row = metrics_df.loc[metrics_df["chunk_id"] == chunk_idx].iloc[0]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Shannon Entropy (bits)",
        f"{chunk_row['shannon_entropy']:.3f}",
        delta=f"Norm: {chunk_row['normalized_entropy']:.3f}",
    )
    col2.metric("Collision Probability", f"{chunk_row['collision_prob']:.5f}")
    col3.metric("Max-Bin Share", f"{chunk_row['max_bin_share']:.4f}")
    col4.metric("JSD vs Previous Chunk", f"{chunk_row['jsd_prev']:.5f}")

    chunk_vals = df.loc[df["chunk_id"] == chunk_idx, "value"].to_numpy()
    chunk_hist = compute_histogram(chunk_vals, num_bins=active_bins)
    chunk_probs = compute_probabilities(chunk_hist)

    left_col, right_col = st.columns(2)
    with left_col:
        hist_fig = go.Figure(
            data=[
                go.Bar(
                    x=np.arange(active_bins),
                    y=chunk_hist,
                    hovertemplate="Bin %{x}<br>Count %{y}<extra></extra>",
                )
            ]
        )
        hist_fig.update_layout(
            title=f"Chunk {chunk_idx} Histogram ({active_pattern}, n={len(chunk_vals)})",
            xaxis_title="Bin Index",
            yaxis_title="Count",
            margin=dict(l=40, r=20, t=50, b=40),
        )
        st.plotly_chart(hist_fig, use_container_width=True)

    with right_col:
        jsd_fig = go.Figure()
        jsd_fig.add_trace(
            go.Scatter(
                x=metrics_df["chunk_id"],
                y=metrics_df["jsd_prev"],
                mode="lines+markers",
                name="JSD vs Prev Chunk",
            )
        )
        jsd_fig.add_trace(
            go.Scatter(
                x=[chunk_idx],
                y=[chunk_row["jsd_prev"]],
                mode="markers",
                marker=dict(size=13, color="red", symbol="diamond"),
                name=f"Selected Chunk ({chunk_idx})",
            )
        )
        jsd_fig.update_layout(
            title="Consecutive-Chunk JSD (Selected Chunk Highlighted)",
            xaxis_title="Chunk ID",
            yaxis_title="JSD (bits)",
            yaxis_range=[-0.02, 1.02],
            margin=dict(l=40, r=20, t=50, b=40),
        )
        st.plotly_chart(jsd_fig, use_container_width=True)

    heatmap_fig = go.Figure(
        data=[
            go.Heatmap(
                z=prob_matrix,
                x=np.arange(active_bins),
                y=np.arange(active_chunks),
                colorscale="Inferno",
                colorbar=dict(title="p_i"),
            )
        ]
    )
    heatmap_fig.update_layout(
        title=f"Chunk-by-Bin Probability Heatmap ({active_pattern})",
        xaxis_title="Bin Index",
        yaxis_title="Chunk ID",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    st.plotly_chart(heatmap_fig, use_container_width=True)

    csv_payload = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Generated Dataset CSV",
        data=csv_payload,
        file_name=f"{active_pattern}_n{active_rows}_bins{active_bins}_seed{active_seed}.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
