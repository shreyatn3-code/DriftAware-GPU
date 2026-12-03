export type ProvenanceKind =
  | 'measured_gpu'
  | 'measured_cpu'
  | 'replay_derived'
  | 'derived_metric'
  | 'reconstructed_replay'
  | 'conceptual_illustration';

export type PageId =
  | 'overview'
  | 'workload-monitor'
  | 'drift-detection'
  | 'adaptive-controller'
  | 'gpu-execution'
  | 'performance-lab'
  | 'experiment-comparison'
  | 'research-insights';

export interface NavDestination {
  id: PageId;
  label: string;
  shortLabel: string;
  description: string;
  implemented: boolean;
}

export interface ManifestSourceEntry {
  path: string;
  group: string;
  rows: number;
  sha256: string;
}

export interface DataManifest {
  schema_version: string;
  project: string;
  subtitle: string;
  exported_at_utc: string;
  total_source_files: number;
  validated_counts: {
    raw_timing_files: number;
    raw_timing_rows: number;
    raw_repeat_files: number;
    raw_repeat_rows: number;
    host_overhead_rows: number;
    replay_main_results_rows: number;
    replay_ablations_rows: number;
    replay_sensitivity_rows: number;
    seed1_tuning_params_rows: number;
    f3_ablation_seed2_rows: number;
    f3_summary_rows: number;
    f3_hooks_split_rows: number;
    phase2_dataset_validation_rows: number;
    phase2_chunk_validation_rows: number;
  };
  hardware_metadata: {
    gpu_name: string;
    driver: string;
    cuda_version: number;
    block_size: number;
    dtype: string;
    host_cpu_note: string;
  };
  experiments_metadata: {
    workloads: string[];
    seeds: number[];
    arms: Record<string, string>;
    num_bins: number[];
    n_elements: number[];
    all_raw_histograms_correct: boolean;
  };
  bundles: string[];
  sources: ManifestSourceEntry[];
}

export interface HostOverheadBundle {
  schema_version: string;
  provenance: ProvenanceKind;
  units: string;
  source_files: string[];
  row_counts: {
    records: number;
    steady_state_excl_chunk0: number;
  };
  steady_state_medians_excl_chunk0_ms: {
    provenance: ProvenanceKind;
    feat_extract_ms_colab: number;
    select_ms_colab: number;
    update_ms_colab: number;
    total_decision_ms_colab: number;
  };
  per_chunk_records: Array<{
    chunk_id: number;
    feat_extract_ms_colab: number;
    select_ms_colab: number;
    update_ms_colab: number;
    total_decision_ms_colab: number;
  }>;
}

export interface ReplayResultsBundle {
  schema_version: string;
  provenance: ProvenanceKind;
  units: Record<string, string>;
  source_files: string[];
  row_counts: Record<string, number>;
  seed1_tuning_params: Array<Record<string, unknown>>;
  main_results: Array<Record<string, unknown>>;
  preliminary_ablations: Array<Record<string, unknown>>;
  sensitivity: Array<Record<string, unknown>>;
}

export interface F3PairedComparison {
  setting: string;
  eval_scope: string;
  comparison: string;
  mean_diff_ms: number;
  ci95_low_ms: number;
  ci95_high_ms: number;
  excludes_zero: boolean;
}

export interface F3AblationsBundle {
  schema_version: string;
  provenance: ProvenanceKind;
  statistical_caveat: string;
  units: Record<string, string>;
  source_files: string[];
  row_counts: Record<string, number>;
  configuration: Record<string, unknown>;
  summary: Array<Record<string, unknown>>;
  hooks_split: Array<Record<string, unknown>>;
  marginal_ci_comparisons: Array<Record<string, unknown>>;
  paired_ci_comparisons: F3PairedComparison[];
  exploratory_frozen_seed1: Array<Record<string, unknown>>;
  per_run_records: Array<Record<string, unknown>>;
}

export interface DataLoadState<T> {
  status: 'loading' | 'ready' | 'error';
  data: T | null;
  error: string | null;
}
