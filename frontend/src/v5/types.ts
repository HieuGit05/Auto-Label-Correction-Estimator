// Types of the V5 serving API (schema v5-serving-1, src/alce/object_errors/inference_engine.py).
export type Xyxy = [number, number, number, number]
export type Decision = 'quick_review' | 'correction' | 'manual_annotation'
export type Workflow = 'quick_review' | 'targeted_model' | 'full_review' | 'manual'
export type SuggestedAction = 'keep' | 'check_delete' | 'check_resize' | 'check_relabel' | 'delete_duplicate'
export type Level = 'low' | 'medium' | 'high'

export type V5Health = {
  status: 'ok'; schema_version: string; device: string; detector_version: string
  manifest_git_commit: string; final_protocol_sha256: string; verified_files: number
  region_grid: [number, number]; selected_heads: Record<string, string>
  cost_profile: string; penalty_factor_lambda: number
}

export type BoxEstimate = {
  pred_id: number; class_id: number; class_name: string; confidence: number | null; xyxy: Xyxy
  size_bucket: string; p_delete: number | null; p_duplicate_given_delete: number | null
  p_resize_given_keep: number | null; p_severe_resize_given_keep: number | null
  p_relabel_given_keep: number | null; predicted_iou: number | null
  expected_events: { delete: number | null; duplicate: number | null; resize: number | null; relabel: number | null }
  duplicate_rule_flag: boolean; is_critical_class: boolean
  severity_object_weight: number | null; expected_severity: number | null
  targeted_flag: boolean; suggested_action: SuggestedAction
}
export type Candidate = {
  pred_id: number; class_id: number; class_name: string; confidence: number | null; xyxy: Xyxy
  size_bucket: string; p_missing: number | null; merged_region_expected_objects: number | null; targeted_flag: boolean
}
export type Region = {
  region_key: number; priority: number; xyxy: Xyxy; peak_xy: [number, number]
  expected_objects: number | null; area_fraction: number | null; targeted_flag: boolean
}
export type WorkflowRow = {
  workflow: Workflow; display_name: string; decision: Decision; is_recommended: boolean
  search_seconds: number | null; verification_seconds: number | null; correction_seconds: number | null
  annotation_workload: number | null; residual_errors: number | null; residual_cost: number | null
  decision_objective: number | null; residual_critical_errors: number | null
}
export type EvaluationBlock = {
  ground_truth_derived: true; source: string; challenge_groups: string[]
  operations: Record<string, number | null>
  effort: { effort_score: number | null; level: Level | null; correction_ratio: number | null }
  correction_cost: number | null; prediction_quality_score: number | null
  workflows: { workflow: string; annotation_workload: number | null; residual_errors: number | null; residual_critical_errors: number | null; decision_objective: number | null }[]
  decision: { recommended_workflow: string; oracle_workflow: string; oracle_decision: Decision | null; realized_objective_recommended: number | null; realized_objective_oracle: number | null; regret: number | null; realized_residual_critical_errors_recommended: number | null }
  boxes: { pred_id: number; true_kind: string; is_matched: boolean; iou: number | null; ground_truth_class: string | null }[]
  ground_truth_boxes: { box_index: number; class_name: string; xyxy: Xyxy; missed_by_prelabels: boolean }[]
}
export type Analysis = {
  schema_version: string; mode: 'inference' | 'evaluation'; image_id: string; uses_ground_truth: false
  cost_label: string; disclaimers: { cost: string; saving: string }
  image: { width: number; height: number }; input_note?: string
  source?: { kind: 'upload' | 'final_test'; detector_version: string | null; detector_run: string }
  decision: {
    decision: Decision; correction_sub_mode: 'targeted' | 'full_review' | null; internal_workflow: Workflow
    workflow_display_name: string; policy: string
    reason: { rule: string; chosen_objective: number | null; runner_up_workflow: Workflow; runner_up_objective: number | null; margin_to_runner_up: number | null; expected_add: number | null; expected_prelabel_errors: number | null; prelabel_count: number }
  }
  effort: { effort_score: number | null; level: Level; level_cut_points: string; correction_ratio: number | null
    level_details: Record<string, { level: Level; medium_from: number; high_from: number; objective?: string; cal_b_macro_f1?: number }> }
  quality: { prediction_quality_score: number | null; predicted_normalized_error: number | null; severity_quality_score: number | null }
  costs: { label: string; estimated_correction_cost: number | null; estimated_recommended_workload: number | null
    recommended_workload_is_ai_assisted: boolean; estimated_manual_workload: number | null
    estimated_saving: number | null; estimated_saving_rate: number | null; expected_decision_benefit_vs_quick_review: number | null }
  risk: { residual_errors: number | null; residual_critical_errors: number | null; residual_critical_errors_note: string }
  expected_operations: { add: number | null; delete: number | null; resize: number | null; relabel: number | null; duplicate: number | null; ground_truth_objects: number | null; prelabel_count: number }
  missing: { expected_add_b1: number | null; expected_add_b2_region_share: number | null; b2_region_count: number | null; count_source: string
    candidates: Candidate[]; regions: Region[]; heatmap: { rows: number; columns: number; values: number[][]; quantity: string } }
  workflows: WorkflowRow[]
  boxes: BoxEstimate[]
  visualization?: { suggested_action_threshold: number; note: string }
  evaluation?: EvaluationBlock
}

export type DemoCase = {
  image_id: string; observed_effort_score: number; predicted_effort_score: number; decision: Decision
  route__cost_sensitive: string; route__oracle: string; observed__ground_truth_count: number
  prelabel_count: number; 'realized__correction_cost': number; predicted_correction_cost: number; regret_seconds?: number
}
export type DemoCases = {
  rules: Record<string, unknown>; note: string
  groups: Record<string, { success: DemoCase[]; failure: DemoCase[] }>
  largest_route_regret: DemoCase[]
  added_in_p6: { groups: Record<string, number>; note: string }
}
export type CatalogItem = { image_id: string; prelabel_count: number; decision: Decision; correction_sub_mode: string | null; route__cost_sensitive: string; predicted_effort_score: number; predicted_effort_level_original: Level; predicted_correction_cost: number }
export type Catalog = { total: number; offset: number; items: CatalogItem[]; note: string }

export type CvatStatus = {
  connected: boolean; error?: string; writes_enabled: boolean
  server_version?: string; sdk_version?: string; versions_compatible?: boolean; authenticated?: boolean
  user_is_admin?: boolean; sandbox_project?: string; sandbox_exists?: boolean; sandbox_id?: number
  can_write_sandbox?: boolean; sandbox_labels?: string[]; sandbox_tasks?: string[]
  schema_ready?: boolean; schema_changes?: Record<string, unknown>
  export_format_available?: boolean; import_format_available?: boolean
}
export type CvatTaskStatus = { task_name: string; exists: boolean; task_id?: number; url?: string; status?: string; shapes?: number; jobs?: { job_id: number; stage: string; state: string }[] }
export type CvatPreview = {
  task_name: string; image_id: string; workflow: Workflow; decision: Decision; correction_sub_mode: string | null
  prelabel_count: number; flagged_objects: number; flag_counts: Record<string, number>; missing_regions: number
  empty_task: boolean; task: CvatTaskStatus
  boxes: { pred_id: number; class_name: string; xyxy: Xyxy; flag: string; error_probability: number }[]
  regions: { source: string; key: number; xyxy: Xyxy; expected_objects: number }[]
}
export type CvatCreated = { task_name: string; task_id: number; created: boolean; shapes_imported: number; url: string }
export type CvatExport = { task_name: string; final_file: string; boxes: number; classes: string[]; alce_metadata_removed: boolean }

// The P5 report is large and versioned; pages read it defensively.
export type Report = Record<string, any> // eslint-disable-line @typescript-eslint/no-explicit-any
export type Research = Record<string, any> // eslint-disable-line @typescript-eslint/no-explicit-any
