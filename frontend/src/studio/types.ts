// Types of the V5 product API (v5-qc decision, batch-first). The image payload keeps the shared
// fields of src/v5/types.ts; only what the studio reads is declared here.
import type { Analysis as BaseAnalysis, BoxEstimate, Candidate, Region, Xyxy } from '../v5/types'

export type { BoxEstimate, Candidate, Region, Xyxy }
export type Decision = 'quick_review' | 'correction' | 'manual_annotation'
export type Family = 'uniform_review' | 'region_guided_review' | 'manual'
export type Target = '0.1' | '0.05' | '0.02'
export const TARGETS: Target[] = ['0.1', '0.05', '0.02']

export type QcOption = {
  family: Family; search_seconds: number; box_check_seconds: number
  regions_checked: number; seconds_per_region: number
}
export type QcTarget = {
  target_weighted_error_rate: number; is_primary: boolean; decision: Decision; option: QcOption
  predicted_workload: number; predicted_weighted_residual_errors: number
  predicted_weighted_error_rate: number; region_keys_to_check: number[]
  manual_option_predicted_workload: number; manual_option_predicted_weighted_residual_errors: number
  fixed_predicted_workload: number | null; manual_only_predicted_workload: number | null
  multiplier?: number; alternatives?: { assisted?: QcPoint; manual?: QcPoint }
}
export type QcPoint = {
  option: number; decision: Decision; family: Family; search_seconds: number; box_check_seconds: number
  regions_checked: number; seconds_per_region: number
  predicted_workload: number; predicted_weighted_residual_errors: number; predicted_weighted_error_rate: number
}
export type QcBlock = {
  protocol: string; primary_target_weighted_error_rate: number; cost_label: string
  predicted_weighted_objects: number; predicted_unreviewed_weighted_errors: number | null
  targets: QcTarget[]; note: string
  frontier?: { assisted: QcPoint[]; manual: QcPoint[] } | null
}
export type QcEvaluation = {
  source: string; realized_weighted_objects: number
  targets: {
    target_weighted_error_rate: number; decision: Decision; realized_workload: number
    realized_weighted_residual_errors: number; realized_weighted_error_rate: number
    predicted_weighted_error_rate: number; oracle_decision: Decision; oracle_family: Family
  }[]
}
export type Analysis = BaseAnalysis & {
  quality_constrained: QcBlock | null
  evaluation?: BaseAnalysis['evaluation'] & { quality_constrained?: QcEvaluation }
}

export type Health = {
  status: 'ok'; device: string; detector_version: string; verified_files: number
  manifest_git_commit: string; final_protocol_sha256: string
  decision_protocol: { version: string; primary_target: number; targets: string[]; multiplier_mode: string } | null
}

export type Batch = { batch_id: string; name: string; created_at: number; image_ids: string[]; source: string }
export type PlanSummary = { total_workload: number; mean_workload: number; weighted_error_rate: number } | null
export type BatchImage = {
  image_id: string; source: string | null; width: number; height: number; size_warning?: string | null
  prelabels: number; expected_missing: number; expected_wrong_boxes: number
  decision: Decision; option: QcOption; option_text: string; regions_to_check: number[]
  predicted_workload: number; predicted_weighted_error_rate: number
}
export type BatchView = {
  batch: Batch; targets: string[]
  plan: {
    protocol: string; target_weighted_error_rate: number; images: number
    predicted_weighted_objects: number; unreviewed_weighted_error_rate: number
    proposed: PlanSummary; decision_counts: Partial<Record<Decision, number>>
    fixed_option: { option: Record<string, string | number> | null; predicted: PlanSummary }
    manual_only: { option: Record<string, string | number> | null; predicted: PlanSummary }
    note: string
  }
  images: BatchImage[]
}
export type GroupTask = {
  task_name: string; decision: Decision; target_weighted_error_rate: number; empty_prelabels: boolean
  images: { image_id: string; frame_name: string; guidance: Record<string, string>; prelabels: number; regions_to_check: number }[]
  status: { exists: boolean; task_id?: number; url?: string; status?: string; frames?: number; shapes?: number; jobs?: { job_id: number; stage: string; state: string }[] }
}
export type CvatPlan = { writes_enabled: boolean; tasks: GroupTask[] }
export type CvatCreated = { tasks: { task_name: string; task_id: number; decision: Decision; created: boolean; frames: number; shapes_imported: number; guidance_tags_imported: number; url: string }[] }
export type CvatExported = { tasks: { task_name: string; decision: Decision; final_file: string; boxes: number; alce_metadata_removed: boolean; plan_matches_export_before_edits: boolean }[] }
export type CvatJob = { job_id: number; stage: string; state: string; assignee: string | null; updated_date: string | null }
export type CvatGroupTask = { task_id: number; task_name: string; url: string; batch_key: string; batch_id: string | null; batch_name: string | null; decision: Decision; target: number; protocol_version: string; status: string; frames: number; jobs: CvatJob[]; jobs_completed: number; assignee: string | null; created_date: string | null; updated_date: string | null }
export type CvatGroupTasks = { sandbox_project: string; sandbox_id: number; writes_enabled: boolean; synced_at: string; items: CvatGroupTask[] }
export type CvatStatus = { connected: boolean; writes_enabled: boolean; error?: string; server_version?: string; sandbox_project?: string; sandbox_id?: number; schema_ready?: boolean }

export type Cases = {
  representative: { image_id: string; decision: Decision; rule: string; predicted_workload: number; group_images: number }[]
  mispredicted?: { image_id: string; decision: Decision; oracle_decision: Decision; predicted_weighted_error_rate: number; realized_weighted_error_rate: number; rule: string }[]
  ground_truth_derived: boolean
}

export type Comparison = { value: number; reference: number; difference: number; ci95: [number, number] }
export type QualityPoint = {
  mean_workload: number; weighted_error_rate: number; critical_missed_per_image: number
  meets_target: boolean; decision_shares: Partial<Record<Decision, number>> | null
}
export type QualitySection = {
  split: string; images: number; version: string; final_test_status: string; quality_measure: string
  unreviewed_prelabels_weighted_error_rate: number
  targets: Record<string, {
    is_primary: boolean
    points: Record<'proposed' | 'fixed_option' | 'manual_only' | 'oracle' | 'p5_policy', QualityPoint>
    fixed_option: Record<string, string | number> | null; manual_only_option: Record<string, string | number> | null
    paired_workload_differences: Record<string, Comparison>
    share_of_oracle_saving_captured: number
    manual_detection_vs_oracle: { oracle_manual_images: number; predicted_manual_images: number; precision: number | null; recall: number | null }
    estimator_val_proposed: { mean_workload: number; weighted_error_rate: number } | null
  }>
}
// The evidence sections are versioned and read defensively.
export type Research = Record<string, any> & { quality_constrained: QualitySection | null } // eslint-disable-line @typescript-eslint/no-explicit-any
