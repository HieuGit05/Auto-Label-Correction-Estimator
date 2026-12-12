import type { Decision, Level, SuggestedAction, Workflow } from './types'

export const SIMULATED = 'simulated annotation cost estimate'

export function seconds(value: number | null | undefined, digits = 1) {
  return value == null ? '—' : `${value.toFixed(digits)} s`
}
export function number(value: number | null | undefined, digits = 2) {
  return value == null ? '—' : value.toFixed(digits)
}
export function percent(value: number | null | undefined, digits = 0) {
  return value == null ? '—' : `${(value * 100).toFixed(digits)}%`
}
export function signedSeconds(value: number | null | undefined) {
  if (value == null) return '—'
  return `${value > 0 ? '+' : ''}${value.toFixed(1)} s`
}

export const decisionLabel: Record<Decision, string> = {
  quick_review: 'Quick Review',
  correction: 'Correction',
  manual_annotation: 'Manual Annotation',
}
export const subModeLabel: Record<string, string> = { targeted: 'Targeted', full_review: 'Full Review' }
export const workflowLabel: Record<string, string> = {
  quick_review: 'Quick Review',
  targeted_model: 'Targeted Correction',
  full_review: 'Full Review',
  manual: 'Manual Annotation',
  targeted_oracle: 'Targeted (oracle flags)',
  targeted_confidence: 'Targeted (confidence flags)',
}
export const levelLabel: Record<Level, string> = { low: 'Low', medium: 'Medium', high: 'High' }
export const levelTone: Record<Level, string> = { low: 'green', medium: 'amber', high: 'red' }
export const decisionTone: Record<Decision, string> = { quick_review: 'green', correction: 'amber', manual_annotation: 'red' }

// Annotation colours of the approved design: estimated (not confirmed) errors.
export const actionColour: Record<SuggestedAction | 'missing', string> = {
  keep: 'var(--green)',
  check_resize: 'var(--amber)',
  check_delete: 'var(--red)',
  delete_duplicate: 'var(--red)',
  check_relabel: 'var(--blue)',
  missing: 'var(--purple)',
}
export const actionLabel: Record<SuggestedAction, string> = {
  keep: 'Keep / low risk',
  check_resize: 'Resize',
  check_delete: 'Delete',
  delete_duplicate: 'Duplicate (rule)',
  check_relabel: 'Relabel',
}
export const groupLabel: Record<string, string> = {
  natural_good: 'Natural Good', natural_bad: 'Natural Bad', dense_good: 'Dense Good', sparse_good: 'Sparse Good',
  dense_bad: 'Dense Bad', sparse_bad: 'Sparse Bad', empty_predictions: 'Empty Predictions',
  confident_but_wrong: 'Confident but Wrong', small_object_localization: 'Small Object Localization',
  critical_missing_objects: 'Critical Missing Objects', overall: 'Toàn bộ',
}
export function workflowName(value: string) { return workflowLabel[value] ?? value }
export function readCss(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888'
}
