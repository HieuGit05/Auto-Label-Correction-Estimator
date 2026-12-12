import { ChevronLeft, ChevronRight, FlaskConical, Upload } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { Badge, Button, Loading, State } from '../../components/ui'
import { AnalysisPanel, EvaluationComparison, WorkflowComparison } from '../AnalysisPanel'
import { AnnotationViewer, type Selection } from '../AnnotationViewer'
import { ObjectInspector, RegionInspector } from '../Inspector'
import { v5Api } from '../api'
import { decisionLabel, number } from '../format'
import { useV5 } from '../workspace'

const UPLOAD_PREFIX = 'upload-'

function CatalogPicker({ current }: { current?: string }) {
  const navigate = useNavigate()
  const [decision, setDecision] = useState('')
  const [offset, setOffset] = useState(0)
  const catalog = useQuery({ queryKey: ['v5', 'catalog', decision, offset], queryFn: () => v5Api.catalog(offset, 50, decision || undefined) })
  return <section className="v5-card v5-catalog">
    <div className="v5-card-head"><h3>Ảnh final_test</h3>
      <select value={decision} onChange={event => { setDecision(event.target.value); setOffset(0) }} aria-label="Lọc theo quyết định">
        <option value="">Mọi quyết định</option>{Object.entries(decisionLabel).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select>
    </div>
    {catalog.isPending ? <Loading /> : catalog.isError ? <State title="Không tải được danh mục" description={catalog.error.message} retry={() => void catalog.refetch()} /> :
      <>
        <ul>{catalog.data.items.map(item => <li key={item.image_id}><button type="button" aria-current={item.image_id === current} onClick={() => navigate('/analysis/' + item.image_id)}>
          <span className="mono">{item.image_id}</span>
          <span className="muted tabular">{item.prelabel_count} box · E {number(item.predicted_effort_score)}</span>
          <Badge tone={item.decision === 'quick_review' ? 'green' : item.decision === 'correction' ? 'amber' : 'red'}>{decisionLabel[item.decision]}</Badge>
        </button></li>)}</ul>
        {!catalog.data.items.length && <p className="v5-footnote">Không có ảnh nào với quyết định này trên final_test.</p>}
        <div className="v5-pager">
          <Button size="sm" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 50))}><ChevronLeft size={14} /> Trước</Button>
          <span className="muted tabular">{offset + 1}–{Math.min(offset + 50, catalog.data.total)} / {catalog.data.total}</span>
          <Button size="sm" disabled={offset + 50 >= catalog.data.total} onClick={() => setOffset(offset + 50)}>Sau <ChevronRight size={14} /></Button>
        </div>
        <p className="v5-footnote">{catalog.data.note}</p>
      </>}
  </section>
}

export default function AnnotationAnalysis() {
  const { id } = useParams()
  const navigate = useNavigate()
  const [params, setParams] = useSearchParams()
  const { health } = useV5()
  const cache = useQueryClient()
  const fileInput = useRef<HTMLInputElement>(null)
  const [selection, setSelection] = useState<Selection>(null)
  const isUpload = id?.startsWith(UPLOAD_PREFIX) ?? false
  const evaluation = params.get('mode') === 'evaluation' && !isUpload
  const firstImage = useQuery({ queryKey: ['v5', 'catalog', '', 0], queryFn: () => v5Api.catalog(0, 50), enabled: !id })
  useEffect(() => { if (!id && firstImage.data?.items[0]) navigate('/analysis/' + firstImage.data.items[0].image_id, { replace: true }) }, [id, firstImage.data, navigate])
  useEffect(() => setSelection(null), [id])
  const analysis = useQuery({ queryKey: ['v5', 'image', id, evaluation], queryFn: () => v5Api.image(id!, evaluation), enabled: !!id })
  const upload = useMutation({
    mutationFn: v5Api.predict,
    onSuccess: result => { cache.setQueryData(['v5', 'image', result.image_id, false], result); navigate('/analysis/' + result.image_id) },
  })
  const setEvaluation = (on: boolean) => { const next = new URLSearchParams(params); if (on) next.set('mode', 'evaluation'); else next.delete('mode'); setParams(next, { replace: true }) }
  const data = analysis.data
  const status = upload.isPending ? 'Đang chạy detector + pipeline…' : analysis.isFetching ? 'Đang inference…' : analysis.isError ? 'Lỗi' : data ? 'Hoàn tất' : 'Chờ'
  return <div className="v5-page">
    <header className="v5-image-header">
      <div>
        <h1 className="mono">{id ?? '—'}</h1>
        <div className="v5-header-meta">
          <Badge tone="neutral">{data?.source?.kind === 'upload' ? 'Ảnh tải lên' : 'final_test'}</Badge>
          <span className="muted">Model: locked P5 · detector {health?.detector_version.slice(0, 8)} · {health?.device}</span>
          <span className="connection"><i className={analysis.isError ? 'offline' : data && !analysis.isFetching ? 'connected' : ''} />{status}</span>
          {data?.input_note && <Badge tone="amber">{data.input_note}</Badge>}
        </div>
      </div>
      <div className="v5-header-actions">
        <div className="theme-switch" role="group" aria-label="Chế độ">
          <button type="button" aria-pressed={!evaluation} onClick={() => setEvaluation(false)}>Inference</button>
          <button type="button" aria-pressed={evaluation} disabled={isUpload} title={isUpload ? 'Ảnh tải lên không có GT' : 'Gắn GT sau inference'} onClick={() => setEvaluation(true)}><FlaskConical size={14} /> Evaluation</button>
        </div>
        <input ref={fileInput} type="file" accept="image/jpeg,image/png" hidden onChange={event => { const file = event.target.files?.[0]; if (file) upload.mutate(file); event.target.value = '' }} />
        <Button variant="default" onClick={() => fileInput.current?.click()} disabled={upload.isPending}><Upload size={15} /> {upload.isPending ? 'Đang xử lý…' : 'Upload ảnh'}</Button>
      </div>
    </header>
    {upload.isError && <State title="Upload thất bại" description={upload.error.message} />}
    {evaluation && <div className="v5-banner"><FlaskConical size={16} /><p><b>Evaluation Mode:</b> GT chỉ được gắn vào <i>sau</i> inference để so sánh; nó không đi vào estimator, routing hay quyết định.</p></div>}
    <div className="v5-workspace v5-analysis-layout">
      <div className="v5-viewer-area">
        {!id || analysis.isPending ? <Loading /> : analysis.isError ? <State title="Không phân tích được ảnh" description={analysis.error.message} retry={() => void analysis.refetch()} /> : data &&
          <AnnotationViewer analysis={data} imageUrl={v5Api.imageUrl(data.image_id)} selection={selection} onSelect={setSelection} evaluation={evaluation} />}
      </div>
      <div className="v5-inspector-area">
        {data && <>
          <ObjectInspector analysis={data} imageUrl={v5Api.imageUrl(data.image_id)} selection={selection} onSelect={setSelection} />
          <RegionInspector analysis={data} selection={selection} onSelect={setSelection} />
        </>}
      </div>
      <aside className="v5-right">
        {data && <>
          <AnalysisPanel analysis={data} />
          <WorkflowComparison analysis={data} />
          {evaluation && <EvaluationComparison analysis={data} />}
        </>}
        <CatalogPicker current={id} />
      </aside>
    </div>
  </div>
}
