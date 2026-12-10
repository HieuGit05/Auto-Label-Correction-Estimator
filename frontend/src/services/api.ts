import type { Box, Browse, DatasetPage, ImageResult, Level, MetricRow, Operations, Report, Route, Summary } from '../types/domain'
import { routeLabel } from '../utils/labels'

const base = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')
const apiErrors: Record<string, string> = {
  'image larger than 25 MB': 'Ảnh vượt quá giới hạn 25 MB.',
  'not a readable image': 'Không đọc được tệp ảnh.',
  'invalid image_id': 'Mã ảnh không hợp lệ.',
  'Image not found.': 'Không tìm thấy ảnh.',
  'Image file is unavailable. Check the configured BDD100K paths.': 'Không tìm thấy tệp ảnh. Hãy kiểm tra đường dẫn BDD100K.',
  'Offline manifest or decisions missing. Upload an image or build the artifacts.': 'Thiếu danh mục ảnh hoặc kết quả phân luồng. Hãy tải ảnh lên hoặc tạo dữ liệu đánh giá.',
  'CVAT handoff is disabled or missing SDK credentials.': 'Tính năng gửi sang CVAT đang tắt hoặc thiếu thông tin xác thực.',
  'CVAT did not confirm handoff. Check connectivity and retry the same selection.': 'CVAT chưa xác nhận đã nhận ảnh. Hãy kiểm tra kết nối và thử lại với cùng nhóm ảnh.',
  'Retry the original CVAT selection before merging batches.': 'Hãy gửi lại đúng nhóm ảnh ban đầu trước khi gộp lô.',
  'Retry the complete original CVAT selection.': 'Hãy thử lại với toàn bộ ảnh đã chọn ban đầu.',
  'Jev review is disabled.': 'Máy chủ chưa bật đánh giá bằng Jev.',
  'TypeSafe API key is missing.': 'Máy chủ chưa có khóa API TypeSafe.',
  'Image or YOLO predictions are unavailable.': 'Không tìm thấy ảnh hoặc nhãn YOLO để gửi Jev.',
  'Another Jev review is in progress.': 'Jev đang đánh giá một ảnh khác. Hãy đợi rồi thử lại.',
  'Jev authentication failed.': 'TypeSafe không xác thực được khóa API.',
  'Jev access was denied.': 'TypeSafe từ chối quyền truy cập. Hãy kiểm tra quyền dùng Jev và gửi ảnh.',
  'The configured Jev model or endpoint is unavailable.': 'Không tìm thấy mô hình hoặc địa chỉ API Jev đã cấu hình.',
  'Jev rate limit reached.': 'Đã hết lượt gọi Jev trong lúc này. Hãy thử lại sau.',
  'The daily Jev budget of this demo is used up.': 'Bản demo đã dùng hết lượt gọi Jev của hôm nay.',
  'Upload limit reached.': 'Bạn đã tải lên quá nhiều ảnh trong một giờ. Hãy thử lại sau.',
  'Jev review timed out.': 'Jev phản hồi quá chậm. Hãy thử lại sau.',
  'Jev did not return a usable review.': 'Chưa nhận được kết quả đánh giá từ Jev. Hãy thử lại.',
  'Review this image with Jev again before applying its route.': 'Hãy đánh giá lại ảnh bằng Jev trước khi áp dụng đề xuất.',
  'Jev did not select a definitive route.': 'Jev chưa chọn được một quyết định rõ ràng.',
  'CVAT handoff has already started for this image.': 'Ảnh này đã bắt đầu được gửi sang CVAT nên không thể đổi cách phân luồng tại đây.',
}

function apiError(status: number, detail?: unknown) {
  const message = typeof detail === 'string' ? detail : ''
  const label = apiErrors[message]
    ?? (message.startsWith('no evaluation for ') ? 'Chưa có báo cáo cho tập đánh giá này.'
      : message.startsWith('unknown cost profile ') ? 'Cấu hình chi phí không hợp lệ.'
      : status === 415 ? 'Chỉ hỗ trợ ảnh JPEG hoặc PNG.'
      : 'Yêu cầu thất bại (HTTP ' + status + ').')
  return new Error(label, { cause: detail })
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(base + path, { ...init, signal: init?.signal ?? AbortSignal.timeout(120_000) })
  } catch (cause) {
    const timedOut = cause instanceof DOMException && cause.name === 'TimeoutError'
    throw new Error(timedOut ? 'Máy chủ phản hồi quá chậm. Hãy thử lại.' : 'Không kết nối được API. Hãy kiểm tra máy chủ.', { cause })
  }
  if (!response.headers.get('content-type')?.includes('application/json')) {
    if (!response.ok) throw new Error('Không kết nối được FastAPI (HTTP ' + response.status + '). Kiểm tra kết nối máy chủ.')
    throw new Error('Phản hồi API không đúng định dạng. Hãy kiểm tra địa chỉ API.')
  }
  const body = await response.json()
  if (!response.ok) throw apiError(response.status, body.detail)
  return body as T
}
type Prediction = {
  image_id: string; quality_score: number | null; expected_errors: Operations
  proxy_correction_seconds: number | null; proxy_manual_seconds: number | null
  proxy_delta_interval_90: [number | null, number | null]; p_bad: number | null
  route: Route; reason: string; jev_called: boolean; jev_status: string
  model_version: string; prelabels: { class_name: string; confidence: number; box_xyxy: Box['xyxy'] }[]
  timings_ms: Record<string, number>; uses_dinov3?: boolean; web_id?: string
  jev_recommended?: boolean; jev_recommendation_reason?: string | null
  difficulty?: number | null; level?: Level | null
  n_predictions: number; estimated_object_count?: number | null; estimated_gt_count?: number | null
  experiment_version?: string; cost_profile?: string; effort_ratio?: number | null
}
export type Health = {
  status: string; model_version: string; uses_dinov3: boolean; web_extensions?: boolean; cvat?: string
  jev?: 'Disabled' | 'Configured' | 'Unavailable'; jev_sends_image?: boolean
  experiment_version?: string
}
const reasons: Record<string, string> = {
  ASSISTED_LOWER_COST: 'Kiểm tra toàn ảnh với nhãn AI có chi phí dự kiến thấp hơn.',
  MANUAL_LOWER_COST: 'Gán từ đầu có chi phí dự kiến thấp hơn.',
  EQUAL_COST_MANUAL: 'Hai cách có chi phí dự kiến như nhau. Hệ thống chọn gán từ đầu.',
  LOW_PREDICTED_RISK: 'Nhãn AI đạt ngưỡng chất lượng và rủi ro của hệ thống.',
  POSITIVE_EXPECTED_SAVING: 'Giữ và sửa nhãn AI có chi phí ước tính thấp hơn gán lại từ đầu.',
  MANUAL_NOT_MORE_EXPENSIVE: 'Khoản tiết kiệm khi sửa nhãn thấp hơn ngưỡng phân luồng. Hệ thống chọn gán nhãn lại từ đầu.',
}
const explain = (code: string, route: Route) => reasons[code] ?? 'Hệ thống chọn «' + routeLabel[route] + '» theo chính sách phân luồng.'
const uncertaintyLabels: Record<string, string> = {
  Unavailable: 'Chưa có dữ liệu',
  'Cost comparison crosses zero': 'Chênh lệch chi phí có thể đổi dấu',
  'Cost comparison excludes zero': 'Chênh lệch chi phí không đổi dấu',
}
const jevStatusLabels: Record<string, string> = {
  'not called': 'Không gọi Jev.',
  called: 'Đã gọi Jev.',
  failed: 'Jev xử lý thất bại.',
  skipped: 'Bỏ qua Jev.',
  'research only': 'Có thể dùng Jev để tham khảo trong nghiên cứu.',
}
const jevStatusLabel = (value: string) => jevStatusLabels[value.replaceAll('_', ' ')] ?? value

export async function decodeImage(file: File) {
  if (!['image/jpeg', 'image/png'].includes(file.type) || file.size > 25 * 1024 * 1024) throw new Error('Chọn ảnh JPEG hoặc PNG dung lượng tối đa 25 MB.')
  const bitmap = await createImageBitmap(file).catch(cause => {
    throw new Error('Không đọc được tệp ảnh. Hãy chọn ảnh JPEG hoặc PNG hợp lệ.', { cause })
  })
  const { width, height } = bitmap
  bitmap.close()
  return { width, height }
}
async function predict(file: File, health?: Health): Promise<ImageResult> {
  const { width, height } = await decodeImage(file)
  const form = new FormData()
  form.append('image', file)
  const p = await request<Prediction>(health?.web_extensions ? '/web/predict' : '/predict', { method: 'POST', body: form })
  const correction = p.proxy_correction_seconds, manual = p.proxy_manual_seconds
  const [low, high] = p.proxy_delta_interval_90
  return {
    id: p.web_id ?? p.image_id, url: URL.createObjectURL(file), width, height, model: p.model_version,
    weather: 'Unknown', scene: 'Unknown', time: 'Unknown', latency: Object.values(p.timings_ms).reduce((a, b) => a + b, 0),
    predictedBoxCount: p.n_predictions, estimatedObjectCount: p.estimated_object_count ?? p.estimated_gt_count ?? null,
    source: 'upload', experimentVersion: p.experiment_version, costProfile: p.cost_profile, effortRatio: p.effort_ratio,
    difficulty: p.difficulty ?? null, level: p.level ?? null, effort: manual && correction != null ? Math.min(1, correction / manual) : null,
    estimate: { quality: p.quality_score, correction, manual, risk: p.p_bad, route: p.route },
    operations: p.expected_errors, interval: low == null || high == null ? undefined : [low, high], intervalKind: 'delta',
    predictions: p.prelabels.map(b => ({ label: b.class_name, confidence: b.confidence, xyxy: b.box_xyxy })),
    reasonCodes: [p.reason], explanation: explain(p.reason, p.route),
    uncertainty: uncertaintyLabels[low == null || high == null ? 'Unavailable' : low <= 0 && high >= 0 ? 'Cost comparison crosses zero' : 'Cost comparison excludes zero'],
    jev: { triggered: p.jev_called, reason: p.jev_called ? jevStatusLabel(p.jev_status) : 'Quy trình phân tích trực tiếp hiện chưa bật Jev.',
      recommended: p.jev_recommended, recommendationReason: p.jev_recommendation_reason ?? null },
    trace: [{ step: 'Image', state: 'Completed' }, { step: health?.uses_dinov3 ? 'YOLO26s + DINOv3' : 'YOLO26s', state: 'Completed' },
      { step: 'LightGBM', state: 'Completed' }, { step: 'Uncertainty Gate', state: 'Skipped', detail: 'Bước đánh giá bổ sung chỉ dùng trong đánh giá ngoại tuyến.' },
      { step: 'Jev', state: p.jev_called ? 'Completed' : 'Skipped' }, { step: 'Fusion Model', state: 'Skipped' }, { step: 'Decision Engine', state: 'Completed' }],
    cvat: { status: 'NOT_SYNCED' },
  }
}
type RawRow = Record<string, unknown>
type Metrics = { policy_results: RawRow[]; locked_variant?: string; disclaimer?: string; estimator_metrics?: Record<string, RawRow>; compute?: RawRow; sensitivity?: Record<string, unknown> }
const num = (value: unknown) => typeof value === 'number' && Number.isFinite(value) ? value : null
const list = (value: unknown): number[][] | undefined => {
  try { return typeof value === 'string' ? JSON.parse(value) : Array.isArray(value) ? value : undefined } catch { return undefined }
}
const labels: Record<string, string> = {
  B0_always_manual: 'Gán thủ công toàn bộ', B1_always_correction: 'Sửa toàn bộ nhãn AI',
  B2_confidence_threshold: 'Theo độ tin cậy', B5_operation: 'YOLO26s + LightGBM',
  B6_dinov3_global: 'LightGBM + DINOv3 (toàn ảnh)', B7_dinov3_dense: 'LightGBM + DINOv3', B11_oracle: 'GT Oracle',
  B1a_always_accept: 'Giữ nguyên toàn bộ nhãn AI',
  B1b_binary_correction_manual: 'Chọn sửa nhãn hoặc gán lại',
  B2b_class_calibrated_confidence: 'Hiệu chỉnh độ tin cậy theo loại đối tượng',
  B3_count_confidence_regression: 'Hồi quy theo số đối tượng và độ tin cậy',
  B4_direct: 'Ước tính trực tiếp',
}
function adaptSummary(metrics: Metrics): Summary {
  const methods: MetricRow[] = metrics.policy_results.map(row => {
    const method = String(row.method)
    const estimator = metrics.estimator_metrics?.[method] as Record<string, RawRow> | undefined
    const matrix = list(row.routing_confusion_oracle_rows)
    const count = num(row.image_count) ?? 0
    return {
      method, label: labels[method] ?? method.replaceAll('_', ' '), count,
      cost: num(row.cost_per_image) ?? 0, saved: (num(row.saving_vs_manual_percent) ?? 0) / 100,
      accuracy: num(row.routing_accuracy), risk: num(row.false_acceptance_rate), coverage: num(row.acceptance_coverage),
      jev: num(row.call_rate), regret: num(row.regret), qualityMae: num(estimator?.quality?.mae),
      costMae: num(estimator?.proxy_corr?.mae), opMae: num(estimator?.operations?.mae),
      latency: num(row.inference_latency_ms),
      matrix, shares: matrix && count ? [0, 1, 2].map(index => matrix.reduce((sum, values) => sum + values[index], 0) / count) : undefined,
    }
  })
  return { methods, active: metrics.locked_variant ?? methods[0]?.method ?? '', baseline: 'B2_confidence_threshold', disclaimer: 'Chi phí gán nhãn được mô phỏng từ các thao tác đối chiếu nhãn chuẩn (GT).', difficulty: [], scatter: [] }
}
const ablationLabels: Record<string, string> = {
  'Operations · handcrafted features': 'Thao tác sửa · đặc trưng thủ công',
  'Add DINOv3 global embeddings': 'Thêm đặc trưng DINOv3 toàn ảnh',
  'Add DINOv3 dense embeddings': 'Thêm đặc trưng DINOv3 mật độ cao',
}
async function report(): Promise<Report> {
  const raw = await request<Metrics>('/metrics?split=final_test')
  const summary = adaptSummary(raw)
  const supplemental = await request<Partial<Report>>('/web/evaluation').catch(() => ({} as Partial<Report>))
  return {
    summary, ablation: [], proxy: [], fit: { mae: null, rmse: null, spearman: null }, segments: [], domains: [], riskCoverage: [], profiles: [],
    ...supplemental,
    ...(supplemental.ablation && { ablation: supplemental.ablation.map(row => ({ ...row, name: ablationLabels[row.name] ?? row.name })) }),
  }
}
export const liveApi = {
  health: () => request<Health>('/health', { signal: AbortSignal.timeout(5000) }),
  summary: async () => {
    const summary = adaptSummary(await request<Metrics>('/metrics?split=final_test'))
    const evidence = await request<Pick<Summary, 'difficulty' | 'scatter'>>('/web/overview', { signal: AbortSignal.timeout(5000) }).catch(() => null)
    return evidence ? { ...summary, ...evidence } : summary
  },
  report, predict,
  image: (id: string) => request<ImageResult>('/web/images/' + encodeURIComponent(id)).then(resolveImage),
  browse: (browse: Browse) => request<DatasetPage>('/web/images?' + new URLSearchParams({
    ...browse.filters, page: String(browse.page), size: String(browse.size), sort: browse.sort, desc: String(browse.desc),
  })).then(result => ({ ...result, items: result.items.map(resolveImage) })),
}
function resolveImage(image: ImageResult) {
  return {
    ...image, url: base + image.url, thumbnail: image.thumbnail ? base + image.thumbnail : undefined,
    explanation: image.routingSource === 'jev'
      ? 'Bạn đã chọn đề xuất phân luồng của Jev cho ảnh này.'
      : explain(image.reasonCodes[0], image.estimate.route),
    uncertainty: uncertaintyLabels[image.uncertainty] ?? image.uncertainty,
    jev: { ...image.jev, reason: jevStatusLabel(image.jev.reason) },
    trace: image.trace.map(stage => stage.step === 'Jev' && stage.detail ? { ...stage, detail: jevStatusLabel(stage.detail) } : stage),
  }
}
