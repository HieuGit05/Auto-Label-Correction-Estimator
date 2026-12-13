import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, ArrowLeft, ChevronLeft, ChevronRight, Loader2 } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { api } from '../api'
import { useStudio } from '../context'
import { decisionName, duration, fixed, optionSteps, percent, targetPercent } from '../format'
import { ImageViewer, boxTone, boxToneLabel, defaultOverlays, type Overlays, type Selection } from '../ImageViewer'
import type { Analysis, BoxEstimate, QcTarget } from '../types'
import { CountUp, DecisionChip, Dropzone, Problem, Simulated, Skeleton, TargetPicker, Tip } from '../ui'

/** Probability that a pre-label needs any change (delete, resize or relabel), from the model's expected events. */
function boxRisk(box: BoxEstimate) {
  const { delete: remove, resize, relabel } = box.expected_events
  return 1 - (1 - (remove ?? 0)) * (1 - (resize ?? 0)) * (1 - (relabel ?? 0))
}
const sameTarget = (value: number, target: string) => Math.abs(value - Number(target)) < 1e-9

function Upload() {
  const navigate = useNavigate()
  const cache = useQueryClient()
  const predict = useMutation({
    mutationFn: api.predict,
    onSuccess: result => { cache.setQueryData(['image', result.image_id, false], result); navigate(`/image/${result.image_id}`) },
  })
  return <>
    <div className="st-page-head"><div><h1>Phân tích một ảnh</h1></div></div>
    {predict.isPending
      ? <div className="st-drop" style={{ cursor: 'default' }}><Loader2 size={32} className="st-spin" /><strong>Đang phân tích ảnh…</strong></div>
      : <Dropzone multiple={false} onFiles={([file]) => predict.mutate(file)} title="Thả một ảnh vào đây" hint="JPG hoặc PNG, ảnh đường phố như BDD100K" />}
    {predict.error && <div style={{ marginTop: 16 }}><Problem title="Không phân tích được ảnh" message={predict.error.message} /></div>}
    <p className="st-muted" style={{ marginTop: 18 }}>Hoặc mở một ảnh từ <Link className="st-link" to="/">lô ảnh</Link>.</p>
  </>
}

function BatchNavigation({ batchId, imageId }: { batchId: string; imageId: string }) {
  const { target } = useStudio()
  const view = useQuery({ queryKey: ['batch', batchId, target], queryFn: () => api.batch(batchId, target) })
  const ids = view.data?.images.map(image => image.image_id) ?? []
  const index = ids.indexOf(imageId)
  const link = (offset: number) => ids[index + offset] ? `/image/${ids[index + offset]}?batch=${batchId}` : undefined
  const previous = link(-1), next = link(1)
  return <div className="st-row">
    <Link to={`/batch/${batchId}`} className="st-link" style={{ fontSize: 14 }}><ArrowLeft size={15} /> {view.data?.batch.name ?? 'Lô ảnh'}</Link>
    <span className="st-spacer" />
    {index >= 0 && <div className="st-pager">
      <Link to={previous ?? '#'} aria-disabled={!previous} className="st-icon-button" style={{ opacity: previous ? 1 : .35, pointerEvents: previous ? 'auto' : 'none' }} aria-label="Ảnh trước"><ChevronLeft size={18} /></Link>
      <span className="st-muted st-tabular" style={{ fontSize: 14 }}>{index + 1} / {ids.length}</span>
      <Link to={next ?? '#'} aria-disabled={!next} className="st-icon-button" style={{ opacity: next ? 1 : .35, pointerEvents: next ? 'auto' : 'none' }} aria-label="Ảnh sau"><ChevronRight size={18} /></Link>
    </div>}
  </div>
}

function DecisionSummary({ analysis, choice }: { analysis: Analysis; choice: QcTarget }) {
  const block = analysis.quality_constrained!
  const before = (block.predicted_unreviewed_weighted_errors ?? NaN) / block.predicted_weighted_objects
  return <section data-decision={choice.decision}>
    <DecisionChip decision={choice.decision} size="lg" />
    <ol className="st-steps">{optionSteps(choice.option).map(step => <li key={step}>{step}</li>)}</ol>
    <dl className="st-kv">
      <div><dt>Thời gian <Simulated /></dt><dd><CountUp value={choice.predicted_workload} format={duration} /></dd></div>
      <div><dt>Lỗi còn lại <Tip text="Tỉ lệ lỗi có trọng số mức nghiêm trọng, dự đoán không dùng nhãn thật. Mục tiêu tính cho cả lô, một ảnh có thể cao hơn." /></dt>
        <dd><CountUp value={choice.predicted_weighted_error_rate * 100} format={value => `${fixed(value)}%`} /> <small>từ {percent(before, 0)}</small></dd></div>
    </dl>
    {choice.decision !== 'manual_annotation' && <p className="st-muted" style={{ fontSize: 14, marginTop: 12 }}>
      Nếu {decisionName.manual_annotation.toLowerCase()}: {duration(choice.manual_option_predicted_workload)}, còn {percent(choice.manual_option_predicted_weighted_residual_errors / block.predicted_weighted_objects)} lỗi.
    </p>}
  </section>
}

function SelectionDetail({ analysis, selection }: { analysis: Analysis; selection: Selection }) {
  if (!selection) return <p className="st-dim" style={{ fontSize: 14 }}>Chọn một box hoặc vùng trên ảnh để xem chi tiết.</p>
  if (selection.kind === 'box') {
    const box = analysis.boxes.find(item => item.pred_id === selection.id)
    if (!box) return null
    const truth = analysis.evaluation?.boxes.find(item => item.pred_id === box.pred_id)
    return <div className="st-row" style={{ gap: '6px 18px', fontSize: 14.5 }}>
      <strong>{box.class_name}</strong>
      <span className="st-muted">độ tin cậy {percent(box.confidence, 0)}</span>
      <span style={{ color: boxTone[box.suggested_action] }}>{boxToneLabel[box.suggested_action]}</span>
      <span className="st-muted">khả năng cần sửa {percent(boxRisk(box), 0)}</span>
      {truth && <span className="st-pill">nhãn thật: {truth.true_kind}{truth.ground_truth_class ? ` · ${truth.ground_truth_class}` : ''}</span>}
    </div>
  }
  if (selection.kind === 'region') {
    const region = analysis.missing.regions.find(item => item.region_key === selection.id)
    return region ? <p style={{ fontSize: 14.5 }}><strong>Vùng có thể sót vật</strong> <span className="st-muted">· kỳ vọng {fixed(region.expected_objects)} vật · {percent(region.area_fraction)} diện tích ảnh</span></p> : null
  }
  if (selection.kind === 'candidate') {
    const candidate = analysis.missing.candidates.find(item => item.pred_id === selection.id)
    return candidate ? <p style={{ fontSize: 14.5 }}><strong>{candidate.class_name}</strong> <span className="st-muted">· phát hiện yếu, khả năng là vật bị sót {percent(candidate.p_missing, 0)}</span></p> : null
  }
  const truth = analysis.evaluation?.ground_truth_boxes.find(item => item.box_index === selection.id)
  return truth ? <p style={{ fontSize: 14.5 }}><strong>{truth.class_name}</strong> <span className="st-muted">· nhãn thật{truth.missed_by_prelabels ? ', AI bỏ sót' : ''}</span></p> : null
}

function Studio({ imageId }: { imageId: string }) {
  const { target, setTarget } = useStudio()
  const [search, setSearch] = useSearchParams()
  const batchId = search.get('batch')
  const evaluation = search.get('evaluation') === '1'
  const query = useQuery({ queryKey: ['image', imageId, evaluation], queryFn: () => api.image(imageId, evaluation), placeholderData: previous => previous?.image_id === imageId ? previous : undefined })
  const [overlays, setOverlays] = useState<Overlays>(defaultOverlays)
  const [selection, setSelection] = useState<Selection>(null)
  const [hovered, setHovered] = useState<Selection>(null)
  const [focus, setFocus] = useState(0)
  const analysis = query.data
  const choice = analysis?.quality_constrained?.targets.find(item => sameTarget(item.target_weighted_error_rate, target))
  const regions = useMemo(() => {
    if (!analysis || !choice) return []
    return choice.region_keys_to_check.map(key => analysis.missing.regions.find(region => region.region_key === key)).filter(region => region !== undefined)
  }, [analysis, choice])
  const suspicious = useMemo(() => analysis ? [...analysis.boxes].map(box => ({ box, risk: boxRisk(box) })).sort((a, b) => b.risk - a.risk).slice(0, 8) : [], [analysis])

  if (query.isPending) return <div className="st-grid st-two"><Skeleton height={560} /><Skeleton height={560} /></div>
  if (query.error || !analysis) return <Problem title="Không tải được ảnh" message={query.error?.message} retry={() => void query.refetch()} />
  const canEvaluate = analysis.source?.kind === 'final_test'
  const pick = (item: Selection) => { setSelection(item); setFocus(value => value + 1) }
  const layer = (key: keyof Overlays, label: string, swatch: string, on: boolean, toggle: () => void) =>
    <button key={key + label} type="button" className="st-layer" aria-pressed={on} onClick={toggle}><i style={{ ['--swatch' as string]: swatch }} />{label}</button>
  const qcEvaluation = analysis.evaluation?.quality_constrained?.targets.find(item => sameTarget(item.target_weighted_error_rate, target))

  return <>
    {batchId ? <BatchNavigation batchId={batchId} imageId={imageId} /> : <Link to="/image" className="st-link" style={{ fontSize: 14 }}><ArrowLeft size={15} /> Ảnh khác</Link>}
    <div className="st-page-head" style={{ marginTop: 10, marginBottom: 18 }}>
      <div><h1 style={{ fontSize: 26, letterSpacing: '-.02em' }}>{analysis.image_id}</h1>
        <p style={{ fontSize: 15 }}>{analysis.boxes.length} nhãn AI · {analysis.image.width}×{analysis.image.height}</p></div>
      <TargetPicker value={target} onChange={setTarget} />
    </div>
    {analysis.input_note && <p className="st-note warn" style={{ marginBottom: 16 }}><AlertTriangle size={16} />{analysis.input_note}</p>}

    <div className="st-grid st-two" style={{ alignItems: 'start' }}>
      <div className="st-stack" style={{ gap: 12 }}>
        <ImageViewer analysis={analysis} imageUrl={api.imageUrl(analysis.image_id)} overlays={overlays} planRegions={choice?.region_keys_to_check ?? []}
          selection={selection} onSelect={setSelection} hovered={hovered} onHover={setHovered} focusRequest={focus}
          toolbar={<>
            {layer('boxes', 'Nhãn AI', 'var(--st-box-ok)', overlays.boxes, () => setOverlays(o => ({ ...o, boxes: !o.boxes })))}
            {layer('regions', 'Vùng cần xem', 'var(--st-region)', overlays.regions === 'plan', () => setOverlays(o => ({ ...o, regions: o.regions === 'plan' ? 'none' : 'plan' })))}
            {layer('regions', 'Mọi vùng', 'var(--st-region)', overlays.regions === 'all', () => setOverlays(o => ({ ...o, regions: o.regions === 'all' ? 'plan' : 'all' })))}
            {layer('heatmap', 'Bản đồ vật sót', '#28c8e6', overlays.heatmap, () => setOverlays(o => ({ ...o, heatmap: !o.heatmap })))}
            {layer('labels', 'Tên lớp', '#fff', overlays.labels, () => setOverlays(o => ({ ...o, labels: !o.labels })))}
            {analysis.evaluation && layer('truth', 'Nhãn thật', '#ff4fd8', overlays.truth, () => setOverlays(o => ({ ...o, truth: !o.truth })))}
          </>} />
        <div style={{ minHeight: 28 }}><SelectionDetail analysis={analysis} selection={selection} /></div>
        <div className="st-legend">
          {(['keep', 'check_resize', 'check_delete', 'check_relabel'] as const).map(action => <span key={action}><i style={{ ['--swatch' as string]: boxTone[action] }} />{boxToneLabel[action]}</span>)}
          <span><i style={{ ['--swatch' as string]: 'var(--st-region)' }} />Vùng có thể sót vật</span>
          {analysis.evaluation && <span><i className="dashed" style={{ ['--swatch' as string]: '#ff4fd8' }} />Vật AI bỏ sót (nhãn thật)</span>}
        </div>
      </div>

      <aside className="st-side" aria-label="Kết quả">
        {choice ? <DecisionSummary analysis={analysis} choice={choice} /> : <section><Problem title="Ảnh này chưa có quyết định v5-qc" /></section>}

        {regions.length > 0 && <section>
          <h3>Vùng cần xem <span className="st-tabular">{regions.length}</span></h3>
          <ul className="st-items">{regions.map((region, index) => <li key={region.region_key}>
            <button type="button" className={(selection?.kind === 'region' && selection.id === region.region_key ? 'is-active' : '') + (hovered?.kind === 'region' && hovered.id === region.region_key ? ' is-hovered' : '')}
              onClick={() => pick({ kind: 'region', id: region.region_key })}
              onPointerEnter={() => setHovered({ kind: 'region', id: region.region_key })} onPointerLeave={() => setHovered(null)}>
              <span className="order">{index + 1}</span><span className="grow">Có thể sót vật</span><span className="num">~{fixed(region.expected_objects)} vật</span>
            </button></li>)}</ul>
        </section>}

        <section>
          <h3>Nhãn AI đáng ngờ nhất</h3>
          <ul className="st-items">{suspicious.map(({ box, risk }) => <li key={box.pred_id}>
            <button type="button" className={(selection?.kind === 'box' && selection.id === box.pred_id ? 'is-active' : '') + (hovered?.kind === 'box' && hovered.id === box.pred_id ? ' is-hovered' : '')}
              style={{ ['--tone' as string]: boxTone[box.suggested_action] }}
              onClick={() => pick({ kind: 'box', id: box.pred_id })}
              onPointerEnter={() => setHovered({ kind: 'box', id: box.pred_id })} onPointerLeave={() => setHovered(null)}>
              <span className="swatch" /><span className="grow">{box.class_name}</span>
              <span className="st-meter"><i style={{ width: `${risk * 100}%` }} /></span><span className="num" style={{ width: 40, textAlign: 'right' }}>{percent(risk, 0)}</span>
            </button></li>)}</ul>
        </section>

        <section>
          <details className="st-details" style={{ borderTop: 0 }}>
            <summary style={{ paddingTop: 0 }}><ChevronRight size={17} /> Lỗi dự kiến trong nhãn AI</summary>
            <div className="st-breakdown">
              {[['Thiếu vật', analysis.expected_operations.add, 'var(--st-region)'], ['Box thừa', analysis.expected_operations.delete, 'var(--st-box-delete)'],
                ['Lệch khung', analysis.expected_operations.resize, 'var(--st-box-resize)'], ['Sai lớp', analysis.expected_operations.relabel, 'var(--st-box-relabel)']].map(([label, value, swatch]) =>
                <div key={label as string}><b>{fixed(value as number | null)}</b><span><i style={{ ['--swatch' as string]: swatch as string }} />{label as string}</span></div>)}
            </div>
          </details>
        </section>

        {canEvaluate && <section>
          <label className="st-row" style={{ cursor: 'pointer', fontSize: 15, fontWeight: 600 }}>
            <input type="checkbox" checked={evaluation} onChange={event => { const next = new URLSearchParams(search); if (event.target.checked) next.set('evaluation', '1'); else next.delete('evaluation'); setSearch(next, { replace: true }) }} />
            So với nhãn thật
            <Tip text="Dùng nhãn thật của BDD100K chỉ để đánh giá; quyết định không dùng nhãn thật." />
          </label>
          {evaluation && qcEvaluation && analysis.evaluation?.quality_constrained && <dl className="st-kv">
            <div><dt>Lỗi còn lại thực tế</dt><dd>{percent(qcEvaluation.realized_weighted_error_rate)} <small>dự đoán {percent(qcEvaluation.predicted_weighted_error_rate)}</small></dd></div>
            <div><dt>Thời gian thực hiện <Simulated /></dt><dd>{duration(qcEvaluation.realized_workload)}</dd></div>
            <div style={{ gridColumn: '1 / -1' }}><dt>Lựa chọn tốt nhất nếu biết trước nhãn thật</dt>
              <dd style={{ fontSize: 18 }}><DecisionChip decision={qcEvaluation.oracle_decision} size="sm" />{qcEvaluation.oracle_decision === qcEvaluation.decision ? ' trùng với ALCE' : ' khác với ALCE'}</dd></div>
          </dl>}
          {evaluation && query.isFetching && <p className="st-dim" style={{ fontSize: 14, marginTop: 8 }}>Đang tải nhãn thật…</p>}
        </section>}
        <p className="st-dim" style={{ fontSize: 13, paddingTop: 16, borderTop: '1px solid var(--st-line)' }}>Mục tiêu ≤ {targetPercent(target)} tính trên cả lô; một ảnh riêng lẻ có thể cao hơn.</p>
      </aside>
    </div>
  </>
}

export default function ImageStudio() {
  const { id } = useParams()
  return id ? <Studio key={id} imageId={id} /> : <Upload />
}
