import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { CircleAlert, Info as InfoIcon, LoaderCircle, RotateCw, Sparkles } from 'lucide-react'
import { useWorkspace } from '../../hooks/workspace'
import { chooseJevRoute, reviewWithJev, type JevOperation, type JevReview, type JevSignal, type LegacyJevReview, type V3JevReview } from '../../services/jev'
import { number, percent } from '../../utils/format'
import { routeLabel } from '../../utils/labels'
import { routes, type ImageResult } from '../../types/domain'
import { Badge, Button } from '../ui'

// How the screen may reach Jev for one image.
// - available: the user can request a review (live API, or simulated demo data).
// - unavailable: live API mode, but the server has no usable Jev configuration.
// - off: demo mode without demo Jev data; nothing is shown.
export type JevAccess = {
  status: 'available' | 'unavailable' | 'off'
  scope: 'live' | 'demo'
  sendsImage: boolean
  review: (imageId: string) => Promise<JevReview>
  unavailableReason?: string
}

export function useJevAccess(): JevAccess {
  const { mode, health, healthState } = useWorkspace()
  if (mode === 'demo') return { status: 'off', scope: 'demo', sendsImage: false, review: reviewWithJev }
  const available = healthState === 'connected' && health?.jev === 'Configured'
  return {
    status: available ? 'available' : 'unavailable', scope: 'live', review: reviewWithJev,
    sendsImage: Boolean(health?.jev_sends_image),
    unavailableReason: health?.jev === 'Unavailable' ? 'Máy chủ chưa có khóa API TypeSafe.'
      : health?.jev === 'Disabled' ? 'Máy chủ chưa bật đánh giá bằng Jev.' : 'Chưa kết nối được máy chủ.',
  }
}

const signalLabels: [JevSignal, (review: LegacyJevReview) => string][] = [
  ['p_missing', () => 'Nhãn thiếu: có đối tượng chưa được đóng khung'],
  ['p_many_missing', review => 'Thiếu nhiều: từ ' + review.manyMissingThreshold + ' đối tượng trở lên chưa có khung'],
  ['p_delete', () => 'Khung thừa hoặc trùng'],
  ['p_resize', () => 'Khung lệch vị trí hoặc sai kích thước'],
  ['p_relabel', () => 'Khung bị gán sai loại đối tượng'],
  ['p_bad', () => 'Tổng thể: ảnh cần sửa nhãn'],
]

export const jevReviewKey = (scope: JevAccess['scope'], imageId: string) => [scope, 'manual-jev', imageId]

// The only place on the screen that calls Jev for an image. Requests are sent only on click;
// results are cached per image for the session.
export function JevReviewPanel({ image, access }: { image: ImageResult; access: JevAccess }) {
  const imageId = image.id
  const { healthState, sync } = useWorkspace()
  const cache = useQueryClient()
  const review = useQuery({
    queryKey: jevReviewKey(access.scope, imageId),
    queryFn: () => access.review(imageId),
    enabled: false, retry: false, staleTime: Infinity, gcTime: Infinity,
  })
  const result = review.data
  const running = review.isFetching
  const researchOnly = image.experimentVersion === 'v3'
  const applied = image.routingSource === 'jev'
  const synced = (sync[imageId] ?? image.cvat).status === 'SYNCED'
  const routeMutation = useMutation({
    mutationFn: (reviewId: string | null) => chooseJevRoute(imageId, reviewId),
    onSuccess: async () => {
      await Promise.all([
        cache.invalidateQueries({ queryKey: ['live', 'image', imageId] }),
        cache.invalidateQueries({ queryKey: ['live', 'dataset'] }),
        cache.invalidateQueries({ queryKey: ['live', 'analysis-picker'] }),
      ])
    },
  })
  const failed = review.isError && !running
  return <section className="jev-review" aria-label="Đánh giá bằng Jev">
    {!result && <>
      <p className="jev-review-intro">{researchOnly
        ? 'Jev đếm số khung cần thêm, xóa, chỉnh và đổi loại, rồi tính lại chi phí theo cùng công thức với mô hình.'
        : 'Jev đánh giá khả năng nhãn AI bị thiếu, thừa hoặc sai.'}</p>
      {researchOnly && <p className={'jev-review-hint' + (image.jev.recommended ? ' is-recommended' : '')}>{image.jev.recommended
        ? <><Badge tone="purple">Nên hỏi Jev</Badge> Chi phí hai cách của mô hình đang sát nhau, nên ý kiến thứ hai có ích.</>
        : 'Mô hình đã khá chắc ở ảnh này. Bạn vẫn có thể hỏi Jev để đối chiếu.'}</p>}
      <p className="jev-review-data"><InfoIcon size={14} aria-hidden="true" />{access.sendsImage
        ? 'Khi bấm nút, ảnh có khung YOLO và thông tin nhãn sẽ được gửi tới TypeSafe.'
        : 'Khi bấm nút, thông tin nhãn YOLO sẽ được gửi tới TypeSafe dưới dạng văn bản, không kèm ảnh.'}</p>
      {failed && <p role="alert" className="jev-review-error"><CircleAlert size={15} aria-hidden="true" />{review.error.message}</p>}
      <Button className="jev-review-button" onClick={() => { void review.refetch() }} disabled={running} aria-busy={running}>
        {running ? <LoaderCircle size={15} className="spin" aria-hidden="true" /> : failed ? <RotateCw size={15} aria-hidden="true" /> : <Sparkles size={15} aria-hidden="true" />}
        {running ? 'Jev đang đánh giá…' : failed ? 'Thử lại với Jev' : 'Đánh giá thêm bằng Jev'}
      </Button>
      {running && <p className="jev-review-status" role="status">Đang chờ phản hồi từ TypeSafe.</p>}
    </>}
    {result && result.templateVersion === 'v3' && <V3Result result={result} />}
    {result && result.templateVersion !== 'v3' && <div className="jev-review-result">
      <h3>Đánh giá tham khảo từ Jev</h3>
      <div className="manual-jev-meta">
        <Badge tone="purple">{result.model}</Badge>
        <span>{result.sentImage ? 'Có ảnh và khung YOLO' : 'Chỉ văn bản'}</span>
        {result.fromCache ? <span>Kết quả đã lưu</span> : result.latencyMs != null && <span>{number(result.latencyMs / 1000, 1)} giây</span>}
      </div>
      <p className="jev-review-caption">Phần trăm là mức Jev nghiêng về “có” cho từng câu hỏi, tính trên cả ảnh.</p>
      <dl className="jev-signals">
        {signalLabels.map(([signal, label]) => {
          const value = result.scores[signal]
          return <div key={signal}>
            <dt>{label(result)}</dt>
            <dd><span className="jev-signal-track" aria-hidden="true"><i style={{ width: (value ?? 0) * 100 + '%' }} /></span><strong>{value == null ? 'Chưa có' : percent(value, 0)}</strong></dd>
          </div>
        })}
      </dl>
      {researchOnly
        ? <p className="jev-review-note">Kết quả chỉ để tham khảo. Đề xuất xử lý và trạng thái CVAT của ảnh không thay đổi.</p>
        : <>
          <p className="jev-review-note"><strong>Đề xuất phân luồng của Jev · {result.proposedRoute ? routeLabel[result.proposedRoute] : 'Chưa có lựa chọn rõ ràng'}</strong></p>
          <dl className="jev-signals" aria-label="Điểm phân luồng Jev">
            {routes.map(route => <div key={route}><dt>{routeLabel[route]}</dt><dd><strong>{percent(result.routeScores?.[route])}</strong></dd></div>)}
          </dl>
          {routeMutation.isError && <p role="alert" className="jev-review-error">{routeMutation.error.message}</p>}
          {result.proposedRoute && !applied && <Button disabled={synced || access.status !== 'available' || routeMutation.isPending} onClick={() => routeMutation.mutate(result.reviewId)}>
            Dùng quyết định Jev
          </Button>}
        </>}
    </div>}
    {applied && <div className="jev-review-applied">
      <Badge tone="purple">Đang dùng quyết định Jev</Badge>
      <Button disabled={synced || healthState !== 'connected' || routeMutation.isPending} onClick={() => routeMutation.mutate(null)}>Dùng lại quyết định của mô hình</Button>
    </div>}
    {synced && !researchOnly && <p className="jev-review-note">Ảnh đã gửi sang CVAT. Quyết định dùng cho task này đã được lưu.</p>}
  </section>
}

const operationLabels: Record<JevOperation, string> = {
  add: 'Đối tượng chưa có khung (cần thêm)',
  delete: 'Khung thừa hoặc trùng (cần xóa)',
  resize: 'Khung lệch hoặc sai kích thước (cần chỉnh)',
  relabel: 'Khung sai loại đối tượng (cần đổi nhãn)',
}

function V3Result({ result }: { result: V3JevReview }) {
  const rows = [
    { label: 'Mô hình (LightGBM)', cost: result.modelCost },
    { label: 'Theo số đếm của Jev', cost: result.jevCost },
  ]
  const tokens = result.tokenUsage?.input_tokens
  return <div className="jev-review-result">
    <h3>Ý kiến thứ hai từ Jev</h3>
    <div className="manual-jev-meta">
      <Badge tone="purple">{result.model}</Badge>
      <span>{result.sentImage ? 'Có ảnh và khung YOLO' : 'Chỉ văn bản'}</span>
      {result.fromCache ? <span>Kết quả đã lưu</span> : result.latencyMs != null && <span>{number(result.latencyMs / 1000, 1)} giây</span>}
      {tokens != null && <span>{number(tokens, 0)} token</span>}
      {result.remainingToday != null && <span>Còn {result.remainingToday} lượt hôm nay</span>}
    </div>
    <p className="jev-review-caption">Số thao tác Jev ước tính (trung bình theo xác suất Jev chọn từng khoảng 0, 1–2, 3–5, 6+).</p>
    <dl className="jev-signals">
      {(Object.keys(operationLabels) as JevOperation[]).map(operation => <div key={operation}>
        <dt>{operationLabels[operation]}</dt><dd><strong>{number(result.expectedOperations[operation], 1)}</strong></dd>
      </div>)}
    </dl>
    <table className="jev-cost-table">
      <thead><tr><th></th><th>AI hỗ trợ</th><th>Gán từ đầu</th><th>Rẻ hơn</th></tr></thead>
      <tbody>{rows.map(({ label, cost }) => <tr key={label}>
        <th scope="row">{label}</th>
        <td>{cost.assisted == null ? '–' : number(cost.assisted, 0) + ' s'}</td>
        <td>{cost.manual == null ? '–' : number(cost.manual, 0) + ' s'}</td>
        <td><Badge tone={cost.route}>{routeLabel[cost.route]}</Badge></td>
      </tr>)}</tbody>
    </table>
    <p className="jev-review-note"><strong>{result.agreesWithModel ? 'Jev đồng ý với mô hình.' : 'Jev nghiêng về cách khác với mô hình.'}</strong>{' '}
      {result.routeScores.MANUAL != null && <>Khi hỏi trực tiếp, Jev chọn gán từ đầu với xác suất {percent(result.routeScores.MANUAL, 0)}. </>}
      Đề xuất của hệ thống không đổi: Jev chỉ để người gán nhãn tham khảo.</p>
  </div>
}
