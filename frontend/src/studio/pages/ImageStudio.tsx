import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, ArrowLeft, ChevronLeft, ChevronRight, Loader2 } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { api } from '../api'
import { useStudio } from '../context'
import { EFFORT_SCORE_TIP, ERROR_RATE_TIP, decisionName, fixed, optionSteps, percent, seconds, secondsValue, signedPercent, targetPercent } from '../format'
import { ImageViewer, boxStrength, defaultOverlays, dominantError, errorName, errorTone, type ErrorKind, type Overlays, type Selection } from '../ImageViewer'
import { TradeOffPlot, type TradePoint } from '../TradeOffPlot'
import type { Analysis, Decision, QcPoint, QcTarget, Target } from '../types'
import { CountUp, DecisionChip, Dropzone, Problem, Simulated, Skeleton, TargetPicker, Tip, decisionIcon } from '../ui'

const sameTarget = (value: number, target: string) => Math.abs(value - Number(target)) < 1e-9
const levelName: Record<string, string> = { low: 'thấp', medium: 'trung bình', high: 'cao' }

/* ---------- upload (no image yet) ---------- */
function Upload() {
  const navigate = useNavigate()
  const cache = useQueryClient()
  const predict = useMutation({
    mutationFn: api.predict,
    onSuccess: result => { cache.setQueryData(['image', result.image_id, false], result); navigate(`/image/${result.image_id}`) },
  })
  return <div className="st-page" style={{ maxWidth: 880 }}>
    <h1 className="st-title" style={{ marginBottom: 20 }}>Phân tích một ảnh</h1>
    {predict.isPending
      ? <div className="st-drop" style={{ cursor: 'default' }}><Loader2 size={28} className="st-spin" /><strong>Đang phân tích…</strong></div>
      : <Dropzone multiple={false} onFiles={([file]) => predict.mutate(file)} title="Thả một ảnh vào đây" hint="JPG hoặc PNG, ảnh đường phố như BDD100K" />}
    {predict.error && <div style={{ marginTop: 16 }}><Problem title="Không phân tích được ảnh" message={predict.error.message} /></div>}
    <p className="st-muted" style={{ marginTop: 16 }}>Hoặc mở một ảnh trong <Link className="st-link" to="/">lô ảnh</Link>.</p>
  </div>
}

/* ---------- left rail: how good are the AI labels, and where are they wrong ---------- */
function Diagnosis({ analysis, focus, setFocus }: { analysis: Analysis; focus: ErrorKind | null; setFocus: (kind: ErrorKind | null) => void }) {
  const block = analysis.quality_constrained
  const unreviewed = block && block.predicted_unreviewed_weighted_errors != null ? block.predicted_unreviewed_weighted_errors / block.predicted_weighted_objects : NaN
  const operations = analysis.expected_operations
  const kinds: { kind: ErrorKind; value: number | null }[] = [
    { kind: 'missing', value: operations.add }, { kind: 'resize', value: operations.resize },
    { kind: 'delete', value: operations.delete }, { kind: 'relabel', value: operations.relabel },
  ]
  const largest = Math.max(1, ...kinds.map(item => item.value ?? 0))
  return <>
    <div className="st-rail-block">
      <div className="st-rail-title">Nhãn AI hiện tại <Tip text={ERROR_RATE_TIP} /></div>
      <div className="st-display" style={{ fontSize: 48 }}><CountUp value={unreviewed * 100} format={value => `${fixed(value, 0)}%`} /><small>lỗi</small></div>
      <p className="st-muted" style={{ marginTop: 8, fontSize: 14 }}>{analysis.boxes.length} box AI, ước tính ≈ {fixed(operations.ground_truth_objects, 0)} vật thật</p>
      <p style={{ marginTop: 10, fontSize: 14, display: 'flex', alignItems: 'center', gap: 6 }}>
        <span className="st-muted">Mức hỏng</span><b className="st-tabular">{fixed(analysis.effort.effort_score, 2)}</b>
        <span className="st-pill">{levelName[analysis.effort.level] ?? analysis.effort.level}</span><Tip text={EFFORT_SCORE_TIP} />
      </p>
    </div>
    <div className="st-rail-block">
      <div className="st-rail-title">Sai ở đâu {focus && <button type="button" className="st-link" style={{ border: 0, background: 'none', cursor: 'pointer', fontSize: 13 }} onClick={() => setFocus(null)}>Hiện tất cả</button>}</div>
      <div className="st-errors" role="group" aria-label="Lọc theo loại lỗi">
        {kinds.map(({ kind, value }) => <button key={kind} type="button" className={'st-error' + (focus && focus !== kind ? ' is-muted' : '')} aria-pressed={focus === kind}
          style={{ ['--tone' as string]: errorTone[kind] }} onClick={() => setFocus(focus === kind ? null : kind)}>
          <i /><span>{errorName[kind]}</span><b>≈ {fixed(value, 1)}</b>
          <span className="st-error-bar"><u style={{ width: `${((value ?? 0) / largest) * 100}%` }} /></span>
        </button>)}
      </div>
      <p className="st-dim" style={{ fontSize: 12.5, marginTop: 10 }}>Số lỗi kỳ vọng do mô hình dự đoán. Bấm để lọc trên ảnh.</p>
    </div>
  </>
}

function ItemLists({ analysis, choice, focus, selection, hovered, pick, setHovered }: {
  analysis: Analysis; choice?: QcTarget; focus: ErrorKind | null; selection: Selection; hovered: Selection
  pick: (item: Selection) => void; setHovered: (item: Selection) => void
}) {
  const [tab, setTab] = useState<'regions' | 'boxes'>(focus && focus !== 'missing' ? 'boxes' : 'regions')
  const shownTab = focus === 'missing' ? 'regions' : focus ? 'boxes' : tab
  const plan = choice?.region_keys_to_check ?? []
  const regions = useMemo(() => [...analysis.missing.regions].sort((a, b) => {
    const pa = plan.indexOf(a.region_key), pb = plan.indexOf(b.region_key)
    if (pa >= 0 || pb >= 0) return (pa < 0 ? 99 : pa) - (pb < 0 ? 99 : pb)
    return (b.expected_objects ?? 0) - (a.expected_objects ?? 0)
  }), [analysis, plan])
  const boxes = useMemo(() => [...analysis.boxes].filter(box => !focus || focus === 'missing' || dominantError(box) === focus)
    .sort((a, b) => (b.expected_severity ?? 0) - (a.expected_severity ?? 0)), [analysis, focus])
  const state = (kind: 'box' | 'region', id: number) => (selection?.kind === kind && selection.id === id ? 'is-active' : '') + (hovered?.kind === kind && hovered.id === id ? ' is-hovered' : '')
  return <div style={{ display: 'flex', flexDirection: 'column', minHeight: 0, flex: 1 }}>
    <div className="st-tabs" role="tablist">
      <button type="button" role="tab" aria-selected={shownTab === 'regions'} onClick={() => setTab('regions')}>Vùng nghi sót <span>{regions.length}</span></button>
      <button type="button" role="tab" aria-selected={shownTab === 'boxes'} onClick={() => setTab('boxes')}>Box <span>{boxes.length}</span></button>
    </div>
    <div style={{ padding: '10px 18px 18px', overflow: 'auto' }}>
      {shownTab === 'regions' ? <ul className="st-items">{regions.map(region => {
        const order = plan.indexOf(region.region_key)
        return <li key={region.region_key}><button type="button" className={state('region', region.region_key)} onClick={() => pick({ kind: 'region', id: region.region_key })}
          onPointerEnter={() => setHovered({ kind: 'region', id: region.region_key })} onPointerLeave={() => setHovered(null)}>
          {order >= 0 ? <span className="order">{order + 1}</span> : <span className="swatch" style={{ opacity: .45 }} />}
          <span className="grow">{order >= 0 ? 'Xem trong phương án' : 'Ngoài phương án'}</span><span className="num">≈ {fixed(region.expected_objects)} vật</span>
        </button></li>
      })}</ul>
        : <ul className="st-items">{boxes.map(box => {
          const kind = dominantError(box), strength = boxStrength(box)
          return <li key={box.pred_id}><button type="button" className={state('box', box.pred_id)} style={{ ['--tone' as string]: strength < 0.12 ? 'var(--err-ok)' : errorTone[kind] }}
            onClick={() => pick({ kind: 'box', id: box.pred_id })} onPointerEnter={() => setHovered({ kind: 'box', id: box.pred_id })} onPointerLeave={() => setHovered(null)}>
            <span className="swatch" /><span className="grow">{box.class_name}<span className="st-dim"> · {errorName[kind].toLowerCase()}</span></span>
            <span className="st-meter"><i style={{ width: `${strength * 100}%` }} /></span>
          </button></li>
        })}</ul>}
    </div>
  </div>
}

/* ---------- right inspector: the decision and AI vs redraw ---------- */
type Side = { label: string; decision: Decision; workload: number; rate: number; chosen: boolean; steps: string[] }

function Verdict({ analysis, choice, target }: { analysis: Analysis; choice: QcTarget; target: string }) {
  const block = analysis.quality_constrained!
  const objects = block.predicted_weighted_objects
  const chosen: Side = { label: '', decision: choice.decision, workload: choice.predicted_workload, rate: choice.predicted_weighted_error_rate, chosen: true, steps: optionSteps(choice.option) }
  const fromPoint = (point: QcPoint): Side => ({ label: '', decision: point.decision, workload: point.predicted_workload, rate: point.predicted_weighted_error_rate, chosen: false, steps: optionSteps(point) })
  const manualSide: Side | null = choice.decision === 'manual_annotation' ? chosen
    : choice.alternatives?.manual ? fromPoint(choice.alternatives.manual)
    : { label: '', decision: 'manual_annotation', workload: choice.manual_option_predicted_workload, rate: choice.manual_option_predicted_weighted_residual_errors / objects, chosen: false, steps: [] }
  const assistedSide: Side | null = choice.decision !== 'manual_annotation' ? chosen : choice.alternatives?.assisted ? fromPoint(choice.alternatives.assisted) : null
  const frontier = block.frontier
  const cheapest = (points: QcPoint[] | undefined) => points?.filter(point => point.predicted_weighted_error_rate <= Number(target) + 1e-12).sort((a, b) => a.predicted_workload - b.predicted_workload)[0]
  const equalAssisted = cheapest(frontier?.assisted), equalManual = cheapest(frontier?.manual)

  const column = (side: Side | null, title: string, family: 'ai' | 'manual') => {
    if (!side) return <div><span className="who">{title}</span><p className="st-muted" style={{ marginTop: 8 }}>Phân tích lại ảnh để xem.</p></div>
    const Icon = decisionIcon[side.decision]
    return <div className={side.chosen ? 'is-chosen' : ''} data-decision={side.decision}>
      <span className="who"><Icon size={14} aria-hidden="true" />{title}</span>
      <span className="secs"><CountUp value={side.workload} format={secondsValue} /><small>s</small></span>
      <span className="rate">còn <b>{percent(side.rate)}</b> lỗi</span>
      {family === 'ai' && !side.chosen && <span className="st-dim" style={{ fontSize: 12.5 }}>{decisionName[side.decision]}</span>}
      {side.chosen && <span className="chosen-tag">ALCE chọn</span>}
    </div>
  }
  const difference = assistedSide && manualSide ? manualSide.workload - assistedSide.workload : NaN
  const relative = assistedSide && manualSide ? difference / assistedSide.workload : NaN
  const qualityGap = assistedSide && manualSide ? manualSide.rate - assistedSide.rate : 0
  return <>
    <div className="st-rail-title" style={{ marginBottom: 12 }}>Dùng nhãn AI hay gán từ đầu?</div>
    <div className="st-verdict">
      {column(assistedSide, 'Dùng nhãn AI', 'ai')}
      {column(manualSide, 'Gán từ đầu', 'manual')}
    </div>
    {Number.isFinite(difference) && <div className="st-delta">
      <b>{difference >= 0 ? `Gán từ đầu tốn thêm ${seconds(difference)}` : `Gán từ đầu ít hơn ${seconds(-difference)}`}</b>
      <span>({signedPercent(relative)})</span>
      {Math.abs(qualityGap) >= 0.005 && <span>{qualityGap < 0 ? `và ít lỗi hơn ${fixed(-qualityGap * 100)} điểm %` : `và nhiều lỗi hơn ${fixed(qualityGap * 100)} điểm %`}</span>}
    </div>}
    {frontier && <div style={{ marginTop: 18 }}>
      <div className="st-label" style={{ marginBottom: 8 }}>Phương án rẻ nhất đạt ≤ {targetPercent(target)} ở ảnh này</div>
      <table className="st-table" style={{ fontSize: 14 }}>
        <tbody>
          <tr><td>Dùng nhãn AI</td><td className="num">{equalAssisted ? seconds(equalAssisted.predicted_workload) : 'không đạt'}</td><td className="num st-muted">{equalAssisted ? percent(equalAssisted.predicted_weighted_error_rate) : ''}</td></tr>
          <tr><td>Gán từ đầu</td><td className="num">{equalManual ? seconds(equalManual.predicted_workload) : 'không đạt'}</td><td className="num st-muted">{equalManual ? percent(equalManual.predicted_weighted_error_rate) : ''}</td></tr>
        </tbody>
      </table>
    </div>}
  </>
}

function OptionsPlot({ analysis, choice, target }: { analysis: Analysis; choice: QcTarget; target: string }) {
  const frontier = analysis.quality_constrained?.frontier
  if (!frontier) return null
  const limit = Math.max(Number(target) * 4, choice.predicted_weighted_error_rate * 1.5)
  const all: TradePoint[] = [
    ...frontier.assisted.map(point => ({ key: 'a' + point.option, label: decisionName[point.decision], rate: point.predicted_weighted_error_rate, workload: point.predicted_workload, role: 'assisted' as const, detail: optionSteps(point).join(', ') })),
    ...frontier.manual.map(point => ({ key: 'm' + point.option, label: 'Gán từ đầu', rate: point.predicted_weighted_error_rate, workload: point.predicted_workload, role: 'manual' as const, detail: optionSteps(point).join(', ') })),
    { key: 'chosen', label: 'ALCE chọn', rate: choice.predicted_weighted_error_rate, workload: choice.predicted_workload, role: 'chosen', detail: optionSteps(choice.option).join(', ') },
  ]
  const points = all.filter(point => point.rate <= limit)
  return <details className="st-details" data-decision={choice.decision}>
    <summary><ChevronRight size={16} /> Mọi phương án của ảnh này</summary>
    <TradeOffPlot points={points} target={Number(target)} height={240} maximumRate={limit} labelRoom={16} />
    <div className="st-legend" style={{ marginTop: 4 }}>
      <span><i style={{ ['--swatch' as string]: 'var(--text)' }} />dùng nhãn AI</span>
      <span><i style={{ ['--swatch' as string]: 'var(--manual)' }} />gán từ đầu</span>
      <span><i style={{ ['--swatch' as string]: 'var(--decision)' }} />ALCE chọn</span>
    </div>
    <p className="st-dim" style={{ fontSize: 12.5, marginTop: 6 }}>Mỗi điểm là một phương án đã tính; chỉ hiện phương án không bị phương án khác vượt cả hai mặt, lỗi ≤ {percent(limit, 0)}.</p>
  </details>
}

function Evaluation({ analysis, target, on, toggle, loading }: { analysis: Analysis; target: string; on: boolean; toggle: (value: boolean) => void; loading: boolean }) {
  const evaluation = analysis.evaluation
  const realized = evaluation?.quality_constrained?.targets.find(item => sameTarget(item.target_weighted_error_rate, target))
  return <div className="st-insp-block">
    <label className="st-row" style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer', fontWeight: 600 }}>
      <input type="checkbox" checked={on} onChange={event => toggle(event.target.checked)} /> So với nhãn chuẩn
      <span className="st-pill truth">chỉ để đánh giá</span>
    </label>
    {loading && <p className="st-dim" style={{ marginTop: 8, fontSize: 14 }}>Đang tải nhãn chuẩn…</p>}
    {on && evaluation && <>
      <div className="st-label" style={{ marginTop: 16 }}>Lỗi của nhãn AI theo nhãn chuẩn</div>
      <div className="st-errors" style={{ marginTop: 6 }}>
        {([['missing', evaluation.operations.add], ['resize', evaluation.operations.resize], ['delete', evaluation.operations.delete], ['relabel', evaluation.operations.relabel]] as [ErrorKind, number | null][])
          .map(([kind, value]) => <div key={kind} className="st-error" style={{ ['--tone' as string]: errorTone[kind], cursor: 'default' }}>
            <i /><span>{errorName[kind]}</span><b>{fixed(value, 0)}</b></div>)}
      </div>
      {realized && <>
        <div className="st-label" style={{ marginTop: 16 }}>Phương án đã chọn, mô phỏng trên nhãn chuẩn <Simulated /></div>
        <div className="st-pair" style={{ marginTop: 6 }}>
          <div><div className="st-medium">{seconds(realized.realized_workload)}</div></div>
          <div><div className="st-medium">{percent(realized.realized_weighted_error_rate)}</div><span className="st-dim" style={{ fontSize: 13 }}>dự đoán {percent(realized.predicted_weighted_error_rate)}</span></div>
        </div>
        <p style={{ marginTop: 12, fontSize: 14, display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <span className="st-muted">Nếu biết trước nhãn chuẩn:</span><DecisionChip decision={realized.oracle_decision} size="sm" />
          <span className="st-muted">{realized.oracle_decision === realized.decision ? 'trùng với ALCE' : 'khác ALCE'}</span>
        </p>
      </>}
    </>}
  </div>
}

function Studio({ imageId }: { imageId: string }) {
  const { target, setTarget } = useStudio()
  const [search, setSearch] = useSearchParams()
  const batchId = search.get('batch')
  const evaluation = search.get('evaluation') === '1'
  const query = useQuery({ queryKey: ['image', imageId, evaluation], queryFn: () => api.image(imageId, evaluation), placeholderData: previous => previous?.image_id === imageId ? previous : undefined })
  const batch = useQuery({ queryKey: ['batch', batchId, target], queryFn: () => api.batch(batchId!, target), enabled: !!batchId })
  const [overlays, setOverlays] = useState<Overlays>(defaultOverlays)
  const [selection, setSelection] = useState<Selection>(null)
  const [hovered, setHovered] = useState<Selection>(null)
  const [focusRequest, setFocusRequest] = useState(0)
  const analysis = query.data
  const choice = analysis?.quality_constrained?.targets.find(item => sameTarget(item.target_weighted_error_rate, target))

  if (query.isPending) return <div className="st-workspace"><div className="st-rail" /><div className="st-stagebox"><div className="st-scan" /></div><div className="st-inspector" /></div>
  if (query.error || !analysis) return <div className="st-page"><Problem title="Không tải được ảnh" message={query.error?.message} retry={() => void query.refetch()} /></div>
  const pick = (item: Selection) => { setSelection(item); setFocusRequest(value => value + 1) }
  const ids = batch.data?.images.map(image => image.image_id) ?? []
  const index = ids.indexOf(imageId)
  const neighbour = (offset: number) => ids[index + offset] ? `/image/${ids[index + offset]}?batch=${batchId}` : undefined
  const setEvaluation = (value: boolean) => { const next = new URLSearchParams(search); if (value) next.set('evaluation', '1'); else next.delete('evaluation'); setSearch(next, { replace: true }) }
  const layer = (label: string, swatch: string, on: boolean, toggle: () => void) =>
    <button key={label} type="button" className="st-layer" aria-pressed={on} onClick={toggle}><i style={{ ['--swatch' as string]: swatch }} />{label}</button>
  const before = analysis.quality_constrained?.predicted_unreviewed_weighted_errors != null ? analysis.quality_constrained.predicted_unreviewed_weighted_errors / analysis.quality_constrained.predicted_weighted_objects : NaN

  return <div className="st-workspace">
    <aside className="st-rail" aria-label="Nhãn AI">
      <Diagnosis analysis={analysis} focus={overlays.focus} setFocus={focus => setOverlays(o => ({ ...o, focus }))} />
      <ItemLists analysis={analysis} choice={choice} focus={overlays.focus} selection={selection} hovered={hovered} pick={pick} setHovered={setHovered} />
    </aside>

    <section className="st-stagebox" aria-label="Ảnh">
      <div className="st-stagebar">
        {batchId ? <>
          <Link to={`/batch/${batchId}`} className="st-icon-button" aria-label="Về lô ảnh"><ArrowLeft size={17} /></Link>
          <Link to={neighbour(-1) ?? '#'} className="st-icon-button" aria-label="Ảnh trước" style={{ pointerEvents: neighbour(-1) ? 'auto' : 'none', opacity: neighbour(-1) ? 1 : .3 }}><ChevronLeft size={18} /></Link>
          <span className="st-tabular" style={{ fontSize: 13, color: '#a9abb1' }}>{index >= 0 ? `${index + 1}/${ids.length}` : ''}</span>
          <Link to={neighbour(1) ?? '#'} className="st-icon-button" aria-label="Ảnh sau" style={{ pointerEvents: neighbour(1) ? 'auto' : 'none', opacity: neighbour(1) ? 1 : .3 }}><ChevronRight size={18} /></Link>
        </> : <Link to="/image" className="st-icon-button" aria-label="Ảnh khác"><ArrowLeft size={17} /></Link>}
        <span className="title">{analysis.image_id}</span>
        <span style={{ flex: 1 }} />
        <div className="st-layers">
          {layer('Nhãn AI', 'var(--err-resize)', overlays.boxes, () => setOverlays(o => ({ ...o, boxes: !o.boxes })))}
          {layer('Vùng gợi ý', 'var(--signal)', overlays.regions !== 'none', () => setOverlays(o => ({ ...o, regions: o.regions === 'none' ? 'plan' : 'none' })))}
          {layer('Bản đồ vật sót', '#28c8e6', overlays.heatmap, () => setOverlays(o => ({ ...o, heatmap: !o.heatmap })))}
          {layer('Tên lớp', '#fff', overlays.labels, () => setOverlays(o => ({ ...o, labels: !o.labels })))}
          {analysis.evaluation && layer('Nhãn chuẩn', 'var(--truth)', overlays.truth, () => setOverlays(o => ({ ...o, truth: !o.truth })))}
        </div>
      </div>
      {analysis.input_note && <div className="st-note warn" style={{ borderRadius: 0, background: '#2a2413', color: '#e8d9b0' }}><AlertTriangle size={15} />{analysis.input_note}</div>}
      <ImageViewer analysis={analysis} imageUrl={api.imageUrl(analysis.image_id)} overlays={overlays} planRegions={choice?.region_keys_to_check ?? []}
        selection={selection} onSelect={setSelection} hovered={hovered} onHover={setHovered} focusRequest={focusRequest} />
    </section>

    <aside className="st-inspector" aria-label="Kết quả">
      <div className="st-insp-block" data-decision={choice?.decision}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 16 }}>
          <span className="st-rail-title" style={{ margin: 0 }}>Đề xuất</span>
          <TargetPicker value={target as Target} onChange={setTarget} compact />
        </div>
        {choice ? <>
          <DecisionChip decision={choice.decision} size="lg" />
          <ul className="st-steps">{optionSteps(choice.option).map(step => <li key={step}>{step}</li>)}</ul>
          <div className="st-pair">
            <div><div className="st-label">Thời gian <Simulated /></div><div className="st-big"><CountUp value={choice.predicted_workload} format={secondsValue} /><small>s</small></div></div>
            <div><div className="st-label">Lỗi còn lại <Tip text={`${ERROR_RATE_TIP} Mục tiêu ≤ ${targetPercent(target)} tính cho cả lô; một ảnh có thể cao hơn.`} /></div>
              <div className="st-big"><CountUp value={choice.predicted_weighted_error_rate * 100} format={value => `${fixed(value)}%`} /></div>
              <span className="st-dim" style={{ fontSize: 13 }}>từ {percent(before, 0)}</span></div>
          </div>
        </> : <Problem title="Ảnh chưa có đề xuất" />}
      </div>
      {choice && <div className="st-insp-block" data-decision={choice.decision}><Verdict analysis={analysis} choice={choice} target={target} /><OptionsPlot analysis={analysis} choice={choice} target={target} /></div>}
      {analysis.source?.kind === 'final_test' && <Evaluation analysis={analysis} target={target} on={evaluation} toggle={setEvaluation} loading={evaluation && query.isFetching} />}
      <div className="st-insp-block">
        <details className="st-details">
          <summary style={{ padding: 0 }}><ChevronRight size={16} /> Chi tiết kỹ thuật</summary>
          <table className="st-table" style={{ marginTop: 10, fontSize: 13.5 }}><tbody>
            <tr><td>Chi phí sửa mọi lỗi (mô hình P4)</td><td className="num">{seconds(analysis.costs.estimated_correction_cost)}</td></tr>
            <tr><td>Số vật kỳ vọng</td><td className="num">{fixed(analysis.expected_operations.ground_truth_objects)}</td></tr>
            <tr><td>Mức hỏng (Effort Score)</td><td className="num">{fixed(analysis.effort.effort_score, 3)}</td></tr>
            <tr><td>Vật sót: ứng viên / vùng</td><td className="num">{fixed(analysis.missing.expected_add_b1)} / {fixed(analysis.missing.expected_add_b2_region_share)}</td></tr>
            <tr><td>Giá một lỗi còn lại</td><td className="num">{choice?.multiplier ? seconds(choice.multiplier) : '—'}</td></tr>
          </tbody></table>
        </details>
      </div>
    </aside>
  </div>
}

export default function ImageStudio() {
  const { id } = useParams()
  return id ? <Studio key={id} imageId={id} /> : <Upload />
}
