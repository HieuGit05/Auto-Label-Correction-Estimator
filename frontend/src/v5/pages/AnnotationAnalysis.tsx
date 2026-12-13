import { ChevronLeft, ChevronRight, FlaskConical, Upload } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { Badge, Button, Loading, State } from '../../components/ui'
import { AnalysisPanel, EvaluationComparison } from '../AnalysisPanel'
import { AnnotationViewer, type Selection } from '../AnnotationViewer'
import { Inspector, tabOf, type InspectorTab } from '../Inspector'
import { v5Api } from '../api'
import { decisionLabel, number } from '../format'
import { useV5 } from '../workspace'

const UPLOAD_PREFIX = 'upload-'

function CatalogPicker({ current }: { current?: string }) {
  const navigate = useNavigate()
  const [decision, setDecision] = useState('')
  const [offset, setOffset] = useState(0)
  const catalog = useQuery({ queryKey: ['v5', 'catalog', decision, offset], queryFn: () => v5Api.catalog(offset, 50, decision || undefined) })
  return <details className="v5-card v5-catalog">
    <summary><b>Chọn ảnh khác</b><small>ảnh final_test</small></summary>
    <div className="v5-card-head">
      <select value={decision} onChange={event => { setDecision(event.target.value); setOffset(0) }} aria-label="Lọc theo quyết định">
        <option value="">Mọi phương án</option>{Object.entries(decisionLabel).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select>
    </div>
    {catalog.isPending ? <Loading /> : catalog.isError ? <State title="Không tải được danh mục" description={catalog.error.message} retry={() => void catalog.refetch()} /> :
      <>
        <ul>{catalog.data.items.map(item => <li key={item.image_id}><button type="button" aria-current={item.image_id === current} onClick={() => navigate('/analysis/' + item.image_id)}>
          <span className="mono">{item.image_id}</span>
          <span className="muted tabular">{item.prelabel_count} box · công sửa {number(item.predicted_effort_score)}</span>
          <Badge tone={item.decision === 'quick_review' ? 'green' : item.decision === 'correction' ? 'amber' : 'red'}>{decisionLabel[item.decision]}</Badge>
        </button></li>)}</ul>
        {!catalog.data.items.length && <p className="v5-footnote">Không có ảnh nào có phương án này trên final_test.</p>}
        <div className="v5-pager">
          <Button size="sm" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 50))}><ChevronLeft size={14} /> Trước</Button>
          <span className="muted tabular">{offset + 1}–{Math.min(offset + 50, catalog.data.total)} / {catalog.data.total}</span>
          <Button size="sm" disabled={offset + 50 >= catalog.data.total} onClick={() => setOffset(offset + 50)}>Sau <ChevronRight size={14} /></Button>
        </div>
      </>}
  </details>
}

export default function AnnotationAnalysis() {
  const { id } = useParams()
  const navigate = useNavigate()
  const [params, setParams] = useSearchParams()
  const { health } = useV5()
  const cache = useQueryClient()
  const fileInput = useRef<HTMLInputElement>(null)
  const [selection, setSelectionState] = useState<Selection>(null)
  const [focusRequest, setFocusRequest] = useState(0)
  const [tab, setTab] = useState<InspectorTab>('boxes')
  const setSelection = (next: Selection, focus = false) => {
    setSelectionState(next)
    const nextTab = tabOf(next)
    if (nextTab) setTab(nextTab)
    if (focus) setFocusRequest(value => value + 1)
  }
  const isUpload = id?.startsWith(UPLOAD_PREFIX) ?? false
  const evaluation = params.get('mode') === 'evaluation' && !isUpload
  const firstImage = useQuery({ queryKey: ['v5', 'catalog', '', 0], queryFn: () => v5Api.catalog(0, 50), enabled: !id })
  useEffect(() => { if (!id && firstImage.data?.items[0]) navigate('/analysis/' + firstImage.data.items[0].image_id, { replace: true }) }, [id, firstImage.data, navigate])
  useEffect(() => { setSelectionState(null); setTab('boxes') }, [id])
  const analysis = useQuery({ queryKey: ['v5', 'image', id, evaluation], queryFn: () => v5Api.image(id!, evaluation), enabled: !!id })
  const upload = useMutation({
    mutationFn: v5Api.predict,
    onSuccess: result => { cache.setQueryData(['v5', 'image', result.image_id, false], result); navigate('/analysis/' + result.image_id) },
  })
  const setEvaluation = (on: boolean) => { const next = new URLSearchParams(params); if (on) next.set('mode', 'evaluation'); else next.delete('mode'); setParams(next, { replace: true }) }
  const data = analysis.data
  const status = upload.isPending ? 'Đang chạy YOLO26s và ALCE…' : analysis.isFetching ? 'Đang phân tích…' : analysis.isError ? 'Lỗi' : data ? 'Đã phân tích' : 'Đang chờ'
  return <div className="v5-page">
    <header className="v5-image-header">
      <div>
        <h1 className="mono">{id ?? '—'}</h1>
        <div className="v5-header-meta">
          <Badge tone="neutral">{data?.source?.kind === 'upload' ? 'Ảnh tải lên' : 'Ảnh kiểm thử BDD100K'}</Badge>
          <span className="muted">YOLO26s + ALCE (đã khóa) · chạy trên {health?.device === 'cpu' ? 'CPU' : 'GPU'}</span>
          <span className="connection"><i className={analysis.isError ? 'offline' : data && !analysis.isFetching ? 'connected' : ''} />{status}</span>
          {data?.input_note && <span title={data.input_note}><Badge tone="amber">Kích thước ảnh khác 1280×720: kết quả kém tin cậy hơn</Badge></span>}
        </div>
      </div>
      <div className="v5-header-actions">
        <div className="theme-switch" role="group" aria-label="Chế độ xem">
          <button type="button" aria-pressed={!evaluation} onClick={() => setEvaluation(false)}>Dự đoán</button>
          <button type="button" aria-pressed={evaluation} disabled={isUpload} title={isUpload ? 'Ảnh tải lên không có nhãn thật' : 'Gắn nhãn thật sau khi đã dự đoán để so sánh'} onClick={() => setEvaluation(true)}><FlaskConical size={14} /> So với nhãn thật</button>
        </div>
        <input ref={fileInput} type="file" accept="image/jpeg,image/png" hidden onChange={event => { const file = event.target.files?.[0]; if (file) upload.mutate(file); event.target.value = '' }} />
        <Button variant="default" onClick={() => fileInput.current?.click()} disabled={upload.isPending}><Upload size={15} /> {upload.isPending ? 'Đang xử lý…' : 'Tải ảnh lên'}</Button>
      </div>
    </header>
    {upload.isError && <State title="Tải ảnh lên thất bại" description={upload.error.message} />}
    {evaluation && <div className="v5-banner"><FlaskConical size={16} /><p><b>So với nhãn thật:</b> nhãn thật chỉ được gắn vào <i>sau</i> khi ALCE đã dự đoán xong, để so sánh. Nó không ảnh hưởng tới ước lượng hay phương án đề xuất.</p></div>}
    <div className="v5-workspace v5-analysis-layout">
      <div className="v5-viewer-area">
        {!id || analysis.isPending ? <Loading /> : analysis.isError ? <State title="Không phân tích được ảnh" description={analysis.error.message} retry={() => void analysis.refetch()} /> : data &&
          <AnnotationViewer analysis={data} imageUrl={v5Api.imageUrl(data.image_id)} selection={selection} onSelect={next => setSelection(next)} evaluation={evaluation} focusRequest={focusRequest} />}
      </div>
      <div className="v5-inspector-area">
        {data && <Inspector analysis={data} imageUrl={v5Api.imageUrl(data.image_id)} selection={selection} onSelect={setSelection} tab={tab} setTab={setTab} />}
      </div>
      <aside className="v5-right">
        {data && <>
          <AnalysisPanel analysis={data} />
          {evaluation && <EvaluationComparison analysis={data} />}
        </>}
        <CatalogPicker current={id} />
      </aside>
    </div>
  </div>
}
