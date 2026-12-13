import type { Decision, Family, QcOption } from './types'

// Vietnamese number style. Every second shown is a simulated cost of the V5 workflow model.
const number = new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 1 })
const integer = new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 0 })
const valid = (value: number | null | undefined): value is number => value != null && Number.isFinite(value)

export const fixed = (value: number | null | undefined, digits = 1) =>
  valid(value) ? new Intl.NumberFormat('vi-VN', { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value) : '—'
export const percent = (value: number | null | undefined, digits = 1) => valid(value) ? `${fixed(value * 100, digits)}%` : '—'
export const targetPercent = (target: string | number) => `${number.format(Math.round(Number(target) * 1000) / 10)}%`

/** The number part of simulated seconds (integers from 100 s up). */
export const secondsValue = (value: number | null | undefined) => valid(value) ? (Math.abs(value) >= 100 ? integer.format(value) : number.format(value)) : '—'
/** Simulated seconds, always in seconds: the unit of the cost model and of the research tables. */
export const seconds = (value: number | null | undefined) => valid(value) ? `${secondsValue(value)} s` : '—'
/** A plain-language equivalent for large totals (tooltips only). */
export function roughDuration(value: number | null | undefined) {
  if (!valid(value) || value < 120) return ''
  const minutes = value / 60
  return minutes < 120 ? `≈ ${integer.format(minutes)} phút` : `≈ ${number.format(minutes / 60)} giờ`
}
export const signedSeconds = (value: number) => `${value > 0 ? '+' : value < 0 ? '−' : ''}${secondsValue(Math.abs(value))} s`
export const signedPercent = (value: number, digits = 0) => `${value > 0 ? '+' : value < 0 ? '−' : ''}${fixed(Math.abs(value) * 100, digits)}%`

export const decisionName: Record<Decision, string> = {
  quick_review: 'Duyệt nhanh',
  correction: 'Chỉnh sửa',
  manual_annotation: 'Gán từ đầu',
}
export const decisionHint: Record<Decision, string> = {
  quick_review: 'Nhãn AI gần đúng: lướt qua và xác nhận.',
  correction: 'Giữ nhãn AI, kiểm từng box và tìm vật còn thiếu.',
  manual_annotation: 'Bỏ nhãn AI, vẽ lại toàn bộ.',
}
export const familyName: Record<Family, string> = {
  uniform_review: 'Kiểm đều',
  region_guided_review: 'Kiểm theo vùng gợi ý',
  manual: 'Vẽ lại toàn bộ',
}

type OptionLike = Pick<QcOption, 'family' | 'search_seconds' | 'box_check_seconds' | 'regions_checked'>
/** The processing configuration of an option in a few plain words. */
export function optionSteps(option: OptionLike): string[] {
  if (option.family === 'manual') return [`Quét ảnh ${fixed(option.search_seconds, 0)} s`, 'Vẽ mọi vật']
  const steps = [`Kiểm ${fixed(option.box_check_seconds, option.box_check_seconds < 1 ? 1 : 0)} s mỗi box`, `Tìm vật thiếu ${fixed(option.search_seconds, 0)} s`]
  if (option.regions_checked) steps.push(`Xem ${option.regions_checked} vùng gợi ý`)
  return steps
}

export const SIMULATED_TIP = 'Giây mô phỏng theo mô hình chi phí của đề tài, chưa đo với người gán nhãn thật.'
export const DATASET_TIP = 'Mục tiêu được bảo đảm trung bình cho cả lô ảnh, không cho từng ảnh.'
export const ERROR_RATE_TIP = 'Lỗi còn lại có trọng số theo mức nghiêm trọng, chia cho tổng vật kỳ vọng.'
export const EFFORT_SCORE_TIP = 'Mức hỏng của nhãn AI: chi phí kỳ vọng để sửa mọi lỗi chia cho chi phí vẽ lại số vật kỳ vọng (mô hình P4). Không phải thời gian của phương án được chọn.'
