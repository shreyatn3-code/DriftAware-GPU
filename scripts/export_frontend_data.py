"""Read-only data exporter for the DriftAware-GPU React dashboard (Phase 1).

Reads verified CSV and JSON files from the existing research repository and
exports schema-validated, provenance-tagged JSON bundles into
``frontend/src/data/``. Never modifies any existing research files.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0.0"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adaptive_controller import (  # noqa: E402
    CONTEXT_DIM_6D,
    TunedSeed1Params,
    build_chunk_records,
    build_replay_context_6d,
)
from src.linucb import DisjointLinUCB, RewardNormalizer  # noqa: E402
RAW_DIR = REPO_ROOT / "experiments" / "results" / "raw"
PROC_DIR = REPO_ROOT / "experiments" / "results" / "processed"
F3_DIR = REPO_ROOT / "experiments" / "results" / "f3_ablation_seed2"
DATASETS_DIR = REPO_ROOT / "datasets"
OUT_DIR = REPO_ROOT / "frontend" / "src" / "data"

EXPECTED_TIMING_COLS = [
    "workload", "seed", "chunk_id", "arm", "kernel_ms_median", "kernel_ms_iqr",
    "e2e_ms_median", "correct", "n_elements", "num_bins", "dtype", "gpu_name",
    "driver", "cuda_version", "block_size", "grid_size", "repeats",
    "collision_prob", "norm_entropy", "max_bin_share", "jsd_prev",
    "feat_extract_ms_colab",
]
EXPECTED_REPEAT_COLS = ["workload", "seed", "chunk_id", "arm", "repeat_idx", "kernel_ms"]
EXPECTED_OVERHEAD_COLS = [
    "chunk_id", "feat_extract_ms_colab", "select_ms_colab",
    "update_ms_colab", "total_decision_ms_colab",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def rel_path(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def read_checked_csv(
    path: Path,
    expected_cols: Sequence[str] | None = None,
    expected_rows: int | None = None,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required source file: {rel_path(path)}")
    df = pd.read_csv(path)
    if expected_cols is not None:
        missing = [c for c in expected_cols if c not in df.columns]
        if missing:
            raise ValueError(f"{rel_path(path)} missing columns: {missing}")
    null_count = int(df.isna().sum().sum())
    if null_count != 0:
        raise ValueError(f"{rel_path(path)} contains {null_count} unexpected null values")
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(
            f"{rel_path(path)} row count mismatch: expected {expected_rows}, got {len(df)}"
        )
    return df


def df_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        clean: Dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, (np.integer,)):
                clean[k] = int(v)
            elif isinstance(v, (np.floating,)):
                clean[k] = float(v)
            elif isinstance(v, (np.bool_,)):
                clean[k] = bool(v)
            else:
                clean[k] = v
        records.append(clean)
    return records


def write_json(filename: str, payload: Dict[str, Any]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return out_path


def main() -> None:
    source_entries: List[Dict[str, Any]] = []

    def register_source(path: Path, row_count: int, group: str) -> str:
        rp = rel_path(path)
        source_entries.append({
            "path": rp,
            "group": group,
            "rows": int(row_count),
            "sha256": sha256_file(path),
        })
        return rp

    # 1. Raw GPU timing CSVs (expected: 60 files, 7,200 rows)
    timing_files = sorted(RAW_DIR.glob("gpu_timings_*.csv"))
    if len(timing_files) != 60:
        raise ValueError(f"Expected 60 gpu_timings_*.csv files, found {len(timing_files)}")
    timing_dfs = []
    timing_sources = []
    for f in timing_files:
        df = read_checked_csv(f, expected_cols=EXPECTED_TIMING_COLS)
        timing_sources.append(register_source(f, len(df), "raw_gpu_timings"))
        timing_dfs.append(df)
    timings_all = pd.concat(timing_dfs, ignore_index=True)
    if len(timings_all) != 7200:
        raise ValueError(f"Expected 7,200 total gpu_timings rows, got {len(timings_all)}")
    if not bool(timings_all["correct"].all()):
        bad = int((~timings_all["correct"]).sum())
        raise ValueError(f"Found {bad} incorrect histogram rows in gpu_timings")

    timings_all = timings_all.sort_values(
        ["seed", "n_elements", "num_bins", "workload", "chunk_id", "arm"]
    ).reset_index(drop=True)

    # 2. Raw GPU repeat CSVs (expected: 60 files, 144,000 rows)
    repeat_files = sorted(RAW_DIR.glob("gpu_repeats_*.csv"))
    if len(repeat_files) != 60:
        raise ValueError(f"Expected 60 gpu_repeats_*.csv files, found {len(repeat_files)}")
    repeat_dfs = []
    repeat_sources = []
    for f in repeat_files:
        df = read_checked_csv(f, expected_cols=EXPECTED_REPEAT_COLS)
        # Filename format: gpu_repeats_<workload>_<n_elements>_<num_bins>_seed<seed>.csv
        stem_parts = f.stem.split("_")
        df["n_elements"] = int(stem_parts[-3])
        df["num_bins"] = int(stem_parts[-2])
        repeat_sources.append(register_source(f, len(df), "raw_gpu_repeats"))
        repeat_dfs.append(df)
    repeats_all = pd.concat(repeat_dfs, ignore_index=True)
    if len(repeats_all) != 144000:
        raise ValueError(f"Expected 144,000 total gpu_repeats rows, got {len(repeats_all)}")

    # Verify repeat keys match timing metadata 1-to-1
    meta_keys = timings_all[["workload", "seed", "chunk_id", "arm", "n_elements", "num_bins"]]
    repeats_merged = repeats_all.merge(
        meta_keys, on=["workload", "seed", "chunk_id", "arm", "n_elements", "num_bins"], how="left", validate="many_to_one"
    )
    if int(repeats_merged.isna().sum().sum()) != 0:
        raise ValueError("Repeat rows failed to match timing metadata")

    repeat_summary_df = (
        repeats_merged.groupby(["seed", "n_elements", "num_bins", "workload", "arm"], as_index=False)["kernel_ms"]
        .agg(
            repeat_count="count",
            mean_ms="mean",
            std_ms="std",
            min_ms="min",
            p25_ms=lambda s: float(np.percentile(s, 25)),
            median_ms="median",
            p75_ms=lambda s: float(np.percentile(s, 75)),
            max_ms="max",
        )
    )
    repeat_summary_df["iqr_ms"] = repeat_summary_df["p75_ms"] - repeat_summary_df["p25_ms"]

    # Derived per-(seed, n_elements, num_bins, workload, arm) summary from gpu_timings
    timing_agg_df = (
        timings_all.groupby(["seed", "n_elements", "num_bins", "workload", "arm"], as_index=False)
        .agg(
            chunk_count=("chunk_id", "count"),
            kernel_ms_mean_of_medians=("kernel_ms_median", "mean"),
            kernel_ms_std_of_medians=("kernel_ms_median", "std"),
            e2e_ms_mean_of_medians=("e2e_ms_median", "mean"),
            all_correct=("correct", "all"),
        )
    )

    write_json("raw_timings_summary.json", {
        "schema_version": SCHEMA_VERSION,
        "provenance": "measured_gpu",
        "units": {
            "kernel_ms_median": "ms",
            "kernel_ms_iqr": "ms",
            "e2e_ms_median": "ms",
            "feat_extract_ms_colab": "ms",
        },
        "source_files": timing_sources + repeat_sources,
        "row_counts": {
            "raw_timing_rows": len(timings_all),
            "raw_repeat_rows": len(repeats_all),
            "timing_summary_rows": len(timing_agg_df),
            "repeat_summary_rows": len(repeat_summary_df),
        },
        "hardware_metadata": {
            "gpu_name": sorted(timings_all["gpu_name"].unique().tolist()),
            "driver": sorted(timings_all["driver"].unique().tolist()),
            "cuda_version": [float(x) for x in sorted(timings_all["cuda_version"].unique().tolist())],
            "block_size": [int(x) for x in sorted(timings_all["block_size"].unique().tolist())],
            "dtype": sorted(timings_all["dtype"].unique().tolist()),
            "repeats_per_chunk_arm": [int(x) for x in sorted(timings_all["repeats"].unique().tolist())],
        },
        "summary_by_condition": {
            "provenance": "derived_metric",
            "records": df_to_records(timing_agg_df),
        },
        "repeat_distribution_summary": {
            "provenance": "derived_metric",
            "records": df_to_records(repeat_summary_df),
        },
        "per_chunk_records": {
            "provenance": "measured_gpu",
            "records": df_to_records(timings_all),
        },
    })

    # 3. Colab host overhead (expected: 40 rows)
    oh_path = RAW_DIR / "colab_host_overhead.csv"
    oh_df = read_checked_csv(oh_path, expected_cols=EXPECTED_OVERHEAD_COLS, expected_rows=40)
    oh_src = register_source(oh_path, len(oh_df), "raw_host_overhead")
    oh_steady = oh_df[oh_df["chunk_id"] != 0]

    write_json("host_overhead.json", {
        "schema_version": SCHEMA_VERSION,
        "provenance": "measured_cpu",
        "units": "ms",
        "source_files": [oh_src],
        "row_counts": {"records": len(oh_df), "steady_state_excl_chunk0": len(oh_steady)},
        "steady_state_medians_excl_chunk0_ms": {
            "provenance": "derived_metric",
            "feat_extract_ms_colab": float(oh_steady["feat_extract_ms_colab"].median()),
            "select_ms_colab": float(oh_steady["select_ms_colab"].median()),
            "update_ms_colab": float(oh_steady["update_ms_colab"].median()),
            "total_decision_ms_colab": float(oh_steady["total_decision_ms_colab"].median()),
        },
        "per_chunk_records": df_to_records(oh_df.sort_values("chunk_id")),
    })

    # 4. Replay results (processed/)
    replay_main_path = PROC_DIR / "replay_main_results.csv"
    replay_abl_path = PROC_DIR / "replay_ablations.csv"
    replay_sens_path = PROC_DIR / "replay_sensitivity.csv"
    tuning_path = PROC_DIR / "replay_seed1_tuning_params.csv"

    replay_main_df = read_checked_csv(replay_main_path, expected_rows=132)
    replay_abl_df = read_checked_csv(replay_abl_path, expected_rows=36)
    replay_sens_df = read_checked_csv(replay_sens_path, expected_rows=42)
    tuning_df = read_checked_csv(tuning_path, expected_rows=3)

    tuning_records = []
    for rec in df_to_records(tuning_df):
        rec["jsd_thresholds_by_bins_parsed"] = {
            str(k): float(v) for k, v in ast.literal_eval(str(rec["jsd_thresholds_by_bins"])).items()
        }
        tuning_records.append(rec)

    write_json("replay_results.json", {
        "schema_version": SCHEMA_VERSION,
        "provenance": "replay_derived",
        "units": {"time": "ms", "regret": "ms", "accuracy": "percent"},
        "source_files": [
            register_source(replay_main_path, len(replay_main_df), "processed_replay"),
            register_source(replay_abl_path, len(replay_abl_df), "processed_replay"),
            register_source(replay_sens_path, len(replay_sens_df), "processed_replay"),
            register_source(tuning_path, len(tuning_df), "processed_replay"),
        ],
        "row_counts": {
            "replay_main_results": len(replay_main_df),
            "replay_ablations": len(replay_abl_df),
            "replay_sensitivity": len(replay_sens_df),
            "seed1_tuning_params": len(tuning_df),
        },
        "seed1_tuning_params": tuning_records,
        "main_results": df_to_records(replay_main_df),
        "preliminary_ablations": df_to_records(replay_abl_df),
        "sensitivity": df_to_records(replay_sens_df),
    })

    # 5. F3 ablations (f3_ablation_seed2/)
    f3_seed2_path = F3_DIR / "ablation_seed2.csv"
    f3_summ_path = F3_DIR / "ablation_summary.csv"
    f3_hooks_path = F3_DIR / "ablation_hooks_split.csv"
    f3_ci_path = F3_DIR / "f3_ci_comparisons.csv"
    f3_exp_path = F3_DIR / "exploratory_frozen_seed1_linucb.csv"
    f3_cfg_path = F3_DIR / "ablation_configuration.json"
    f3_val_md_path = F3_DIR / "F3_FINAL_VALIDATION_REPORT.md"

    f3_seed2_df = read_checked_csv(f3_seed2_path, expected_rows=570)
    f3_summ_df = read_checked_csv(f3_summ_path, expected_rows=24)
    f3_hooks_df = read_checked_csv(f3_hooks_path, expected_rows=24)
    f3_ci_df = read_checked_csv(f3_ci_path, expected_rows=36)
    f3_exp_df = read_checked_csv(f3_exp_path, expected_rows=6)
    with f3_cfg_path.open("r", encoding="utf-8") as fh:
        f3_cfg = json.load(fh)
    source_entries.append({
        "path": rel_path(f3_cfg_path),
        "group": "f3_ablation_config",
        "rows": 1,
        "sha256": sha256_file(f3_cfg_path),
    })

    if not f3_val_md_path.exists():
        raise FileNotFoundError(f"Missing required report: {rel_path(f3_val_md_path)}")
    paired_ci_rows: List[Dict[str, Any]] = []
    paired_pat = re.compile(
        r"^\|\s*`([^`]+)`\s*\|\s*`([^`]+)`\s*\|\s*`([^`]+)`\s*\|\s*([-+]?\d+\.\d+)\s*\|\s*`\[([-+]?\d+\.\d+),\s*([-+]?\d+\.\d+)\]`\s*\|\s*(True|False)\s*\|$"
    )
    with f3_val_md_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            m = paired_pat.match(line.strip())
            if m:
                paired_ci_rows.append({
                    "setting": m.group(1),
                    "eval_scope": m.group(2),
                    "comparison": m.group(3),
                    "mean_diff_ms": float(m.group(4)),
                    "ci95_low_ms": float(m.group(5)),
                    "ci95_high_ms": float(m.group(6)),
                    "excludes_zero": m.group(7) == "True",
                })
    if len(paired_ci_rows) != 24:
        raise ValueError(f"Expected 24 paired CI rows in {rel_path(f3_val_md_path)}, got {len(paired_ci_rows)}")
    source_entries.append({
        "path": rel_path(f3_val_md_path),
        "group": "f3_validation_report",
        "rows": len(paired_ci_rows),
        "sha256": sha256_file(f3_val_md_path),
    })

    write_json("f3_ablations.json", {
        "schema_version": SCHEMA_VERSION,
        "provenance": "replay_derived",
        "statistical_caveat": (
            "All 30 LinUCB runs evaluate on the single seed=2 workload stream "
            "(5 replay seeds x 6 tie-break permutations), not 30 independent workload seeds."
        ),
        "units": {"time": "ms", "regret": "ms", "accuracy": "percent", "switches": "count", "drift_events": "count"},
        "source_files": [
            register_source(f3_seed2_path, len(f3_seed2_df), "f3_ablation"),
            register_source(f3_summ_path, len(f3_summ_df), "f3_ablation"),
            register_source(f3_hooks_path, len(f3_hooks_df), "f3_ablation"),
            register_source(f3_ci_path, len(f3_ci_df), "f3_ablation"),
            register_source(f3_exp_path, len(f3_exp_df), "f3_ablation"),
            rel_path(f3_cfg_path),
            rel_path(f3_val_md_path),
        ],
        "row_counts": {
            "ablation_seed2": len(f3_seed2_df),
            "ablation_summary": len(f3_summ_df),
            "ablation_hooks_split": len(f3_hooks_df),
            "f3_ci_comparisons": len(f3_ci_df),
            "exploratory_frozen_seed1_linucb": len(f3_exp_df),
            "paired_ci_comparisons": len(paired_ci_rows),
        },
        "configuration": f3_cfg,
        "summary": df_to_records(f3_summ_df),
        "hooks_split": df_to_records(f3_hooks_df),
        "marginal_ci_comparisons": df_to_records(f3_ci_df),
        "paired_ci_comparisons": paired_ci_rows,
        "exploratory_frozen_seed1": df_to_records(f3_exp_df),
        "per_run_records": df_to_records(f3_seed2_df),
    })

    # 6. Phase-2 validation + binned histograms (datasets/ & processed/)
    ds_val_path = PROC_DIR / "dataset_validation.csv"
    ch_val_path = PROC_DIR / "chunk_validation.csv"
    ds_val_df = read_checked_csv(ds_val_path, expected_rows=4)
    ch_val_df = read_checked_csv(ch_val_path, expected_rows=40)

    hist_sources = [
        register_source(ds_val_path, len(ds_val_df), "processed_phase2_validation"),
        register_source(ch_val_path, len(ch_val_df), "processed_phase2_validation"),
    ]
    binned_patterns: Dict[str, Any] = {}
    for pattern in ["uniform", "moderate_skew", "extreme_skew", "dynamic_skew"]:
        p_csv = DATASETS_DIR / pattern / f"{pattern}.csv"
        p_df = read_checked_csv(p_csv, expected_cols=["chunk_id", "value"], expected_rows=100000)
        hist_sources.append(register_source(p_csv, len(p_df), "phase2_datasets"))

        chunks_out = []
        for cid, grp in p_df.groupby("chunk_id", sort=True):
            vals = grp["value"].to_numpy(dtype=np.int64)
            counts_256 = np.bincount(vals, minlength=256)[:256]
            counts_64 = counts_256.reshape(64, 4).sum(axis=1)
            chunks_out.append({
                "chunk_id": int(cid),
                "n_rows": int(len(vals)),
                "counts_256": [int(x) for x in counts_256.tolist()],
                "counts_64": [int(x) for x in counts_64.tolist()],
            })
        binned_patterns[pattern] = {
            "total_rows": int(len(p_df)),
            "num_bins_native": 256,
            "chunks": chunks_out,
        }

    write_json("histograms_phase2.json", {
        "schema_version": SCHEMA_VERSION,
        "provenance": "derived_metric",
        "source_files": hist_sources,
        "row_counts": {
            "dataset_validation": len(ds_val_df),
            "chunk_validation": len(ch_val_df),
            "dataset_rows_per_pattern": 100000,
        },
        "dataset_validation": df_to_records(ds_val_df),
        "chunk_validation": df_to_records(ch_val_df),
        "histograms": binned_patterns,
    })

    # 7. Deterministic reconstructed per-chunk strategy timeline (scheduled_dynamic, 12288 bins, seed=2, median_only)
    tuning_by_setting = {str(r["setting"]): r for r in tuning_records}
    row_12288 = tuning_by_setting["bins_12288_at_2p20"]
    jsd_map_12288 = {int(k): float(v) for k, v in row_12288["jsd_thresholds_by_bins_parsed"].items()}
    tuned_12288 = TunedSeed1Params(
        jsd_threshold=float(row_12288["jsd_threshold"]),
        jsd_thresholds_by_bins=jsd_map_12288,
        sample_once_k=int(row_12288["sample_once_k"]),
        rule_bins_cutoff=int(row_12288["rule_bins_cutoff"]),
        rule_coll_cutoff=float(row_12288["rule_coll_cutoff"]),
        rule_high_bins_low_coll_arm=int(row_12288["rule_high_bins_low_coll_arm"]),
        rule_default_arm=int(row_12288["rule_default_arm"]),
        linucb_alpha=float(row_12288["linucb_alpha"]),
        alpha_boost_factor=float(row_12288["alpha_boost_factor"]),
        alpha_boost_chunks=int(row_12288["alpha_boost_chunks"]),
        decay_gamma=float(row_12288["decay_gamma"]),
        decay_cooldown_chunks=int(row_12288["decay_cooldown_chunks"]),
    )

    sched_df = timings_all[
        (timings_all["workload"] == "scheduled_dynamic")
        & (timings_all["seed"] == 2)
        & (timings_all["num_bins"] == 12288)
        & (timings_all["n_elements"] == 1048576)
    ].copy()
    sched_records = build_chunk_records(sched_df, ("scheduled_dynamic",), (12288,), seed=2)
    if len(sched_records) != 40:
        raise ValueError(f"Expected 40 scheduled_dynamic records at 12288 bins, got {len(sched_records)}")

    bandit_rec = DisjointLinUCB(
        num_arms=3,
        context_dim=CONTEXT_DIM_6D,
        alpha=tuned_12288.linucb_alpha,
        reg_lambda=1.0,
        standardize=True,
        enable_alpha_boost=True,
        alpha_boost_factor=tuned_12288.alpha_boost_factor,
        alpha_boost_chunks=tuned_12288.alpha_boost_chunks,
        enable_decay=True,
        decay_gamma=tuned_12288.decay_gamma,
        decay_cooldown_chunks=tuned_12288.decay_cooldown_chunks,
        tie_break_order=(0, 1, 2),
    )
    reward_norm_rec = RewardNormalizer(use_running_bounds=True)

    arm_names = {0: "global_atomic", 1: "shared_histogram", 2: "privatized_histogram"}
    phase_labels = {0: "Phase 1: uniform", 1: "Phase 2: moderate_skew", 2: "Phase 3: extreme_skew", 3: "Phase 4: moderate_skew"}
    timeline_chunks: List[Dict[str, Any]] = []
    prev_da_arm: int | None = None
    prev_rb_arm: int | None = None
    da_switches = 0
    rb_switches = 0

    for rec in sched_records:
        cid = int(rec["chunk_id"])
        ctx_vec = build_replay_context_6d(rec)
        thresh_val = jsd_map_12288[12288]
        drift_flag = float(rec["jsd_prev"]) > thresh_val

        da_arm, sel_info = bandit_rec.select_arm(ctx_vec, drift_flag=drift_flag)
        obs_k_ms = float(rec["kernel_medians"][da_arm])
        reward = reward_norm_rec.compute_reward(kernel_ms=obs_k_ms, decision_overhead_ms=0.0)
        bandit_rec.update(da_arm, reward, context=ctx_vec)

        rb_arm = (
            tuned_12288.rule_high_bins_low_coll_arm
            if (int(rec["num_bins"]) >= tuned_12288.rule_bins_cutoff and float(rec["collision_prob"]) < tuned_12288.rule_coll_cutoff)
            else tuned_12288.rule_default_arm
        )
        oracle_arm = int(rec["oracle_arm"])

        da_switched = prev_da_arm is not None and da_arm != prev_da_arm
        rb_switched = prev_rb_arm is not None and rb_arm != prev_rb_arm
        if da_switched:
            da_switches += 1
        if rb_switched:
            rb_switches += 1
        prev_da_arm = da_arm
        prev_rb_arm = rb_arm

        timeline_chunks.append({
            "chunk_id": cid,
            "phase": phase_labels[min(cid // 10, 3)],
            "phase_boundary": cid in (10, 20, 30),
            "collision_prob": float(rec["collision_prob"]),
            "norm_entropy": float(rec["norm_entropy"]),
            "max_bin_share": float(rec["max_bin_share"]),
            "jsd_prev": float(rec["jsd_prev"]),
            "jsd_threshold": float(thresh_val),
            "drift_detected": bool(drift_flag),
            "oracle_arm": oracle_arm,
            "oracle_strategy": arm_names[oracle_arm],
            "rule_based_arm": rb_arm,
            "rule_based_strategy": arm_names[rb_arm],
            "rule_based_switched": bool(rb_switched),
            "driftaware_arm": da_arm,
            "driftaware_strategy": arm_names[da_arm],
            "driftaware_switched": bool(da_switched),
            "driftaware_effective_alpha": float(sel_info.effective_alpha),
            "driftaware_decay_applied": bool(sel_info.decay_applied),
            "driftaware_reward": float(reward),
            "kernel_ms_arm0": float(rec["kernel_medians"][0]),
            "kernel_ms_arm1": float(rec["kernel_medians"][1]),
            "kernel_ms_arm2": float(rec["kernel_medians"][2]),
        })

    da_acc = 100.0 * float(np.mean([c["driftaware_arm"] == c["oracle_arm"] for c in timeline_chunks]))
    rb_acc = 100.0 * float(np.mean([c["rule_based_arm"] == c["oracle_arm"] for c in timeline_chunks]))

    write_json("reconstructed_timelines.json", {
        "schema_version": SCHEMA_VERSION,
        "provenance": "reconstructed_replay",
        "provenance_banner": "RECONSTRUCTED DETERMINISTIC REPLAY — NOT A RECORDED LIVE EXECUTION TRACE",
        "configuration": {
            "workload": "scheduled_dynamic",
            "num_bins": 12288,
            "n_elements": 1048576,
            "seed": 2,
            "timing_mode": "median_only",
            "controller_state": "Fresh 40-Chunk Slice",
            "tie_break_order": [0, 1, 2],
            "tuned_params_setting": "bins_12288_at_2p20",
            "tuned_on_seed": 1,
            "phase_boundaries": [10, 20, 30],
        },
        "source_files": [
            "experiments/results/raw/gpu_timings_scheduled_dynamic_1048576_12288_seed2.csv",
            "experiments/results/processed/replay_seed1_tuning_params.csv",
        ],
        "summary": {
            "total_chunks": len(timeline_chunks),
            "drift_events": int(sum(1 for c in timeline_chunks if c["drift_detected"])),
            "driftaware_accuracy_pct": da_acc,
            "driftaware_switches": da_switches,
            "rule_based_accuracy_pct": rb_acc,
            "rule_based_switches": rb_switches,
            "oracle_switches": 1,
        },
        "chunks": timeline_chunks,
    })

    # 8. Manifest
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "project": "DriftAware GPU",
        "subtitle": "Runtime Feedback-Driven Adaptive Parallel Aggregation under Dynamic Data Skew",
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_source_files": len(source_entries),
        "validated_counts": {
            "raw_timing_files": len(timing_files),
            "raw_timing_rows": len(timings_all),
            "raw_repeat_files": len(repeat_files),
            "raw_repeat_rows": len(repeats_all),
            "host_overhead_rows": len(oh_df),
            "replay_main_results_rows": len(replay_main_df),
            "replay_ablations_rows": len(replay_abl_df),
            "replay_sensitivity_rows": len(replay_sens_df),
            "seed1_tuning_params_rows": len(tuning_df),
            "f3_ablation_seed2_rows": len(f3_seed2_df),
            "f3_summary_rows": len(f3_summ_df),
            "f3_hooks_split_rows": len(f3_hooks_df),
            "phase2_dataset_validation_rows": len(ds_val_df),
            "phase2_chunk_validation_rows": len(ch_val_df),
        },
        "hardware_metadata": {
            "gpu_name": "Tesla T4",
            "driver": "580.82.07",
            "cuda_version": 13.0,
            "block_size": 256,
            "dtype": "int32",
            "host_cpu_note": "Google Colab Intel Xeon 2.00 GHz",
        },
        "experiments_metadata": {
            "workloads": sorted(timings_all["workload"].unique().tolist()),
            "seeds": [int(s) for s in sorted(timings_all["seed"].unique().tolist())],
            "arms": {
                "0": "global_atomic",
                "1": "shared_histogram",
                "2": "privatized_histogram",
            },
            "num_bins": [int(b) for b in sorted(timings_all["num_bins"].unique().tolist())],
            "n_elements": [int(n) for n in sorted(timings_all["n_elements"].unique().tolist())],
            "all_raw_histograms_correct": True,
        },
        "bundles": [
            "raw_timings_summary.json",
            "host_overhead.json",
            "replay_results.json",
            "f3_ablations.json",
            "histograms_phase2.json",
            "reconstructed_timelines.json",
        ],
        "sources": source_entries,
    }
    write_json("manifest.json", manifest)
    print(f"Exported 7 JSON bundles to {rel_path(OUT_DIR)} from {len(source_entries)} verified source files.")


if __name__ == "__main__":
    main()
