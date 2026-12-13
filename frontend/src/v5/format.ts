import type { Decision, Level, SuggestedAction } from './types'

// Every number in seconds is a simulated annotation cost estimate (workflow model, profile base_v1).
export const SIMULATED = 'ước lượng mô phỏng'
export const SIMULATED_NOTE = 'Thời gian là ước lượng mô phỏng theo mô hình chi phí, không phải thời gian đo thật.'

const comma = (text: string) => text.replace('.', ',')
export function seconds(value: number | null | undefined, digits = 1) {
  return value == null ? '—' : `${comma(value.toFixed(digits))} s`
}
export function number(value: number | null | undefined, digits = 2) {
  return value == null ? '—' : comma(value.toFixed(digits))
}
export function percent(value: number | null | undefined, digits = 0) {
  return value == null ? '—' : `${comma((value * 100).toFixed(digits))}%`
}
export function signedSeconds(value: number | null | undefined) {
  if (value == null) return '—'
  return `${value > 0 ? '+' : ''}${comma(value.toFixed(1))} s`
}
export function signed(value: number | null | undefined, digits = 3) {
  if (value == null) return '—'
  return `${value > 0 ? '+' : ''}${comma(value.toFixed(digits))}`
}
export function interval(value: unknown, digits = 3) {
  return Array.isArray(value) && typeof value[0] === 'number' && typeof value[1] === 'number'
    ? `[${comma(value[0].toFixed(digits))}; ${comma(value[1].toFixed(digits))}]` : '—'
}

export const decisionLabel: Record<Decision, string> = {
  quick_review: 'Duyệt nhanh',
  correction: 'Chỉnh sửa',
  manual_annotation: 'Gán nhãn từ đầu',
}
export const subModeLabel: Record<string, string> = { targeted: 'Chỉnh sửa có trọng tâm', full_review: 'Kiểm tra toàn bộ' }
export const workflowLabel: Record<string, string> = {
  quick_review: 'Duyệt nhanh',
  targeted_model: 'Chỉnh sửa có trọng tâm',
  full_review: 'Kiểm tra toàn bộ',
  manual: 'Gán nhãn từ đầu',
  targeted_oracle: 'Chỉnh sửa có trọng tâm (cờ lý tưởng)',
  targeted_confidence: 'Chỉnh sửa có trọng tâm (cờ theo confidence)',
}
export const policyLabel: Record<string, string> = {
  always_quick_review: 'Luôn duyệt nhanh',
  always_targeted_model: 'Luôn chỉnh sửa có trọng tâm',
  always_targeted_confidence: 'Luôn chỉnh sửa có trọng tâm (confidence)',
  always_full_review: 'Luôn kiểm tra toàn bộ',
  always_manual: 'Luôn gán nhãn từ đầu',
  cost_sensitive: 'ALCE (chọn theo chi phí)',
  oracle: 'Oracle (biết trước đáp án)',
  quality_constrained_main: 'Ràng buộc chất lượng',
}
export const levelLabel: Record<Level, string> = { low: 'Thấp', medium: 'Trung bình', high: 'Cao' }
export const levelTone: Record<Level, string> = { low: 'green', medium: 'amber', high: 'red' }
export const decisionTone: Record<Decision, string> = { quick_review: 'green', correction: 'amber', manual_annotation: 'red' }

// Annotation colours of the approved design: estimated (not confirmed) errors.
export const actionColour: Record<SuggestedAction | 'region' | 'candidate', string> = {
  keep: 'var(--green)',
  check_resize: 'var(--amber)',
  check_delete: 'var(--red)',
  delete_duplicate: 'var(--red)',
  check_relabel: 'var(--blue)',
  region: 'var(--purple)',
  candidate: 'var(--teal)',
}
export const actionLabel: Record<SuggestedAction, string> = {
  keep: 'Ít rủi ro',
  check_resize: 'Cần chỉnh khung',
  check_delete: 'Có thể thừa',
  delete_duplicate: 'Box trùng',
  check_relabel: 'Có thể sai lớp',
}
export const sizeLabel: Record<string, string> = { small: 'nhỏ', medium: 'vừa', large: 'lớn' }
export const groupLabel: Record<string, string> = {
  natural_good: 'Ảnh tốt tự nhiên', natural_bad: 'Ảnh tệ tự nhiên', dense_good: 'Ảnh đông, nhãn tốt', sparse_good: 'Ảnh thưa, nhãn tốt',
  dense_bad: 'Ảnh đông, nhãn tệ', sparse_bad: 'Ảnh thưa, nhãn tệ', empty_predictions: 'Không có pre-label',
  confident_but_wrong: 'Tự tin nhưng sai', small_object_localization: 'Vật nhỏ lệch khung',
  critical_missing_objects: 'Sót vật quan trọng', overall: 'Toàn bộ',
}
export const errorEventLabel: Record<string, string> = {
  delete: 'Box thừa', relabel: 'Sai lớp', severe_resize_iou_below_050: 'Lệch khung nặng', duplicate: 'Box trùng',
  resize_tolerance: 'Lệch khung', any_error: 'Bất kỳ lỗi nào',
}
export function workflowName(value: string) { return workflowLabel[value] ?? value }
export function readCss(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888'
}
