import type { Decision, Family, QcOption } from './types'

// Vietnamese number style; every second shown is a simulated cost of the V5 workflow model.
const comma = (text: string) => text.replace('.', ',')
export const fixed = (value: number | null | undefined, digits = 1) => value == null || !Number.isFinite(value) ? '—' : comma(value.toFixed(digits))
export const percent = (value: number | null | undefined, digits = 1) => value == null || !Number.isFinite(value) ? '—' : `${comma((value * 100).toFixed(digits))}%`
export const targetPercent = (target: string | number) => `${comma(String(Math.round(Number(target) * 1000) / 10))}%`

export function duration(seconds: number | null | undefined) {
  if (seconds == null || !Number.isFinite(seconds)) return '—'
  if (seconds < 90) return `${Math.round(seconds)} s`
  const minutes = seconds / 60
  if (minutes < 90) return `${comma(minutes.toFixed(minutes < 10 ? 1 : 0))} phút`
  return `${comma((minutes / 60).toFixed(1))} giờ`
}

export const decisionName: Record<Decision, string> = {
  quick_review: 'Duyệt nhanh',
  correction: 'Chỉnh sửa',
  manual_annotation: 'Gán từ đầu',
}
export const decisionHint: Record<Decision, string> = {
  quick_review: 'Nhãn AI gần đúng: lướt qua và xác nhận.',
  correction: 'Giữ nhãn AI, kiểm từng box và tìm vật còn thiếu.',
  manual_annotation: 'Nhãn AI không đáng giữ: vẽ lại từ đầu sẽ đạt chất lượng rẻ hơn.',
}
export const familyName: Record<Family, string> = {
  uniform_review: 'Kiểm đều',
  region_guided_review: 'Kiểm có dẫn hướng vùng',
  manual: 'Vẽ lại toàn bộ',
}

/** The processing configuration of an option in a few plain words. */
export function optionSteps(option: QcOption): string[] {
  if (option.family === 'manual') return [`Quét ảnh khoảng ${fixed(option.search_seconds, 0)} s`, 'Vẽ mọi vật']
  const steps = [`Kiểm ${fixed(option.box_check_seconds, option.box_check_seconds < 1 ? 1 : 0)} s mỗi box`, `Tìm vật thiếu ~${fixed(option.search_seconds, 0)} s`]
  if (option.regions_checked) steps.push(`Xem ${option.regions_checked} vùng ưu tiên`)
  return steps
}

export const SIMULATED_TIP = 'Thời gian mô phỏng theo mô hình chi phí của đề tài; chưa đo với người gán nhãn thật.'
export const DATASET_TIP = 'Mục tiêu chất lượng được bảo đảm trung bình cho cả lô ảnh, không phải cho từng ảnh.'
