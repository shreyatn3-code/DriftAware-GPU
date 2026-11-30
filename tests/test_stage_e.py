"""Tests for Stage E: schema validator, GO/NO-GO logic (SYNTHETIC fixtures), resume, and notebook structure."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.check_go_nogo import analyze_go_nogo
from src.build_colab_notebook import build_colab_notebook
from src.cuda_harness import (
    RAW_REPEAT_COLUMNS,
    RAW_TIMING_COLUMNS,
    build_raw_output_paths,
    is_combination_completed,
    validate_raw_repeat_df,
    validate_raw_timing_df,
)


def _make_synthetic_timing_df(
    workload: str = "uniform",
    seed: int = 1,
    n_chunks: int = 4,
    winner_per_chunk: list[int] | None = None,
) -> pd.DataFrame:
    """Create a small SYNTHETIC timing DataFrame matching RAW_TIMING_COLUMNS."""
    rows = []
    for c in range(n_chunks):
        win = winner_per_chunk[c] if winner_per_chunk is not None else 0
        for arm in (0, 1, 2):
            med = 0.50 if arm == win else (1.10 + 0.1 * arm)
            rows.append(
                {
                    "workload": workload,
                    "seed": seed,
                    "chunk_id": c,
                    "arm": arm,
                    "kernel_ms_median": med,
                    "kernel_ms_iqr": 0.05,
                    "e2e_ms_median": med + 0.30,
                    "correct": True,
                    "n_elements": 262144,
                    "num_bins": 256,
                    "dtype": "int32",
                    "gpu_name": "SYNTHETIC_FIXTURE",
                    "driver": "000.00",
                    "cuda_version": "12.0",
                    "block_size": 256,
                    "grid_size": 256,
                    "repeats": 5,
                    "collision_prob": 0.01,
                    "norm_entropy": 0.99,
                    "max_bin_share": 0.02,
                    "jsd_prev": 0.001,
                    "feat_extract_ms_colab": 0.45,
                }
            )
    return pd.DataFrame(rows, columns=list(RAW_TIMING_COLUMNS))


def _make_synthetic_repeat_df(
    workload: str = "uniform",
    seed: int = 1,
    n_chunks: int = 4,
    repeats: int = 5,
) -> pd.DataFrame:
    rows = []
    for c in range(n_chunks):
        for arm in (0, 1, 2):
            for r in range(repeats):
                rows.append(
                    {
                        "workload": workload,
                        "seed": seed,
                        "chunk_id": c,
                        "arm": arm,
                        "repeat_idx": r,
                        "kernel_ms": 0.5 + 0.1 * arm + 0.01 * r,
                    }
                )
    return pd.DataFrame(rows, columns=list(RAW_REPEAT_COLUMNS))


def test_schema_validator_accepts_valid_and_rejects_bad() -> None:
    df = _make_synthetic_timing_df()
    ok, errs = validate_raw_timing_df(df)
    assert ok is True and errs == []

    # Missing column
    ok_m, errs_m = validate_raw_timing_df(df.drop(columns=["jsd_prev"]))
    assert ok_m is False and any("Missing" in e for e in errs_m)

    # NaN value
    df_nan = df.copy()
    df_nan.loc[0, "kernel_ms_median"] = np.nan
    ok_n, errs_n = validate_raw_timing_df(df_nan)
    assert ok_n is False and any("NaN" in e for e in errs_n)

    # correct=False
    df_bad = df.copy()
    df_bad.loc[2, "correct"] = False
    ok_c, errs_c = validate_raw_timing_df(df_bad)
    assert ok_c is False and any("correct=False" in e for e in errs_c)

    # Repeat validator
    rdf = _make_synthetic_repeat_df()
    ok_r, errs_r = validate_raw_repeat_df(rdf)
    assert ok_r is True and errs_r == []
    ok_rm, _ = validate_raw_repeat_df(rdf.drop(columns=["repeat_idx"]))
    assert ok_rm is False


def test_check_go_nogo_on_synthetic_fixtures(tmp_path: Path) -> None:
    # 1. Single winner everywhere -> NO-GO + proposes num_bins sweep
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    _make_synthetic_timing_df("uniform", seed=1, n_chunks=4, winner_per_chunk=[1, 1, 1, 1]).to_csv(
        single_dir / "gpu_timings_uniform_262144_256_seed1.csv", index=False
    )
    _make_synthetic_timing_df("extreme_skew", seed=1, n_chunks=4, winner_per_chunk=[1, 1, 1, 1]).to_csv(
        single_dir / "gpu_timings_extreme_skew_262144_256_seed1.csv", index=False
    )
    res_nogo = analyze_go_nogo(raw_dir=single_dir)
    assert res_nogo["verdict"] == "NO-GO"
    assert res_nogo["best_arm_varies"] is False
    assert "num_bins" in res_nogo["proposal"]

    # 2. Different winners across workloads/phases -> GO
    multi_dir = tmp_path / "multi"
    multi_dir.mkdir()
    _make_synthetic_timing_df("uniform", seed=1, n_chunks=4, winner_per_chunk=[0, 0, 0, 0]).to_csv(
        multi_dir / "gpu_timings_uniform_262144_256_seed1.csv", index=False
    )
    _make_synthetic_timing_df("scheduled_dynamic", seed=1, n_chunks=4, winner_per_chunk=[0, 1, 2, 1]).to_csv(
        multi_dir / "gpu_timings_scheduled_dynamic_262144_256_seed1.csv", index=False
    )
    res_go = analyze_go_nogo(raw_dir=multi_dir)
    assert res_go["verdict"] == "GO"
    assert res_go["best_arm_varies"] is True
    assert res_go["observed_winning_arms"] == [0, 1, 2]
    assert res_go["proposal"] is None

    # 3. Refuses on correct=False
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    bad_df = _make_synthetic_timing_df()
    bad_df.loc[0, "correct"] = False
    bad_df.to_csv(bad_dir / "gpu_timings_uniform_262144_256_seed1.csv", index=False)
    with pytest.raises(ValueError, match="Schema/correctness"):
        analyze_go_nogo(raw_dir=bad_dir)


def test_resume_logic(tmp_path: Path) -> None:
    assert (
        is_combination_completed("uniform", 262144, 256, 1, expected_chunks=4, expected_repeats=5, raw_dir=tmp_path)
        is False
    )

    tp, rp = build_raw_output_paths("uniform", 262144, 256, 1, raw_dir=tmp_path)
    _make_synthetic_timing_df("uniform", seed=1, n_chunks=4).to_csv(tp, index=False)
    _make_synthetic_repeat_df("uniform", seed=1, n_chunks=4, repeats=5).to_csv(rp, index=False)
    assert (
        is_combination_completed("uniform", 262144, 256, 1, expected_chunks=4, expected_repeats=5, raw_dir=tmp_path)
        is True
    )

    # Wrong chunk count -> incomplete
    assert (
        is_combination_completed("uniform", 262144, 256, 1, expected_chunks=10, expected_repeats=5, raw_dir=tmp_path)
        is False
    )


def test_colab_notebook_structure(tmp_path: Path) -> None:
    nb_path = build_colab_notebook(out_path=tmp_path / "colab_gpu_benchmark.ipynb")
    assert nb_path.exists()
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb_data["cells"]
    code_cells = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]

    assert len(code_cells) == 9
    assert "nvidia-smi" in code_cells[0] and "nvcc" in code_cells[0]
    assert "assert REPO_URL.strip()" in code_cells[1]
    assert "Smoke PASS" in code_cells[3]
    assert "quick_dir" in code_cells[4]
    assert "MAIN_WORKLOADS" in code_cells[5]
    assert "RUN_4096_SWEEP = False" in code_cells[6]
    assert "colab_host_overhead.csv" in code_cells[7]
    assert "files.download" in code_cells[8]

    full_text = "\n".join(code_cells).lower()
    assert "simulated" not in full_text or "never" in full_text


def test_colab_notebook_no_enumerate_generate_chunks(tmp_path: Path) -> None:
    """Ensure generated notebook never wraps generate_chunks() in enumerate()."""
    nb_path = build_colab_notebook(out_path=tmp_path / "colab_gpu_benchmark.ipynb")
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    all_source = "\n".join("".join(c["source"]) for c in nb_data["cells"])
    assert "enumerate(generate_chunks" not in all_source


def test_colab_notebook_code_cells_are_valid_python(tmp_path: Path) -> None:
    """Every generated code cell must parse (shell and magic lines are skipped)."""
    import ast

    nb_path = build_colab_notebook(out_path=tmp_path / "colab_gpu_benchmark.ipynb")
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb_data["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        lines = ["pass" if ln.lstrip().startswith(("!", "%")) else ln for ln in src.split("\n")]
        ast.parse("\n".join(lines), filename=f"cell_{idx}")

