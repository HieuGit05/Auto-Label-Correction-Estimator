import { useQuery } from '@tanstack/react-query'
import { useMemo, useRef, useState, type ReactNode } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { api } from '../api'
import { useStudio } from '../context'
import { decisionName, fixed } from '../format'
import { DECISION_COLOR, Problem, Skeleton, TargetSeg, sameTarget } from '../kit'
import type { Analysis, BoxEstimate, QcTarget } from '../types'
import { WorkspaceViewer, type ViewerHandle } from '../WorkspaceViewer'

// Encodings of the approved workspace design. Error kinds: model expectations, never ground truth.
type Kind = 'add' | 'resize' | 'delete' | 'relabel'
type BoxKind = Exclude<Kind, 'add'>
type Item = `b${number}` | `r${number}`
const KIND_COLOR: Record<Kind, string> = { add: '#49d3f2', delete: '#ff6b7a', resize: '#f4d35e', relabel: '#ff8ad8' }
const KIND_NAME: Record<Kind, string> = { add: 'Thiếu đối tượng', resize: 'Lệch khung', delete: 'Box thừa', relabel: 'Sai lớp' }
const KINDS: Kind[] = ['add', 'resize', 'delete', 'relabel']
const LEVEL_NAME: Record<string, string> = { low: 'thấp', medium: 'trung bình', high: 'cao' }
// Ground-truth comparison (evaluation mode only): colour and name of the true error of each AI box.
const TRUTH_COLOR: Record<string, string> = { correct: 'var(--ok)', delete: '#ff6b7a', duplicate: '#ff6b7a', resize: '#f4d35e', relabel: '#ff8ad8', resize_and_relabel: '#ff8ad8' }
const TRUTH_NAME: Record<string, string> = { correct: 'đúng', delete: 'box thừa', duplicate: 'box trùng', resize: 'lệch khung', relabel: 'sai lớp', resize_and_relabel: 'lệch khung, sai lớp' }
const number = new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 4 })

const events = (box: BoxEstimate): Record<BoxKind, number> =>
  ({ delete: box.expected_events.delete ?? 0, resize: box.expected_events.resize ?? 0, relabel: box.expected_events.relabel ?? 0 })
/** The most likely error of a box (first of delete, resize, relabel on ties). */
const dominant = (box: BoxEstimate): BoxKind => {
  const value = events(box)
  return (['delete', 'resize', 'relabel'] as BoxKind[]).reduce((best, kind) => value[kind] > value[best] ? kind : best, 'delete')
}
const percentOf = (value: number) => Math.round(value * 100)

function Chevron({ open }: { open?: boolean }) {
  return <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true" style={open === undefined ? undefined : { transform: open ? 'rotate(90deg)' : undefined }}><path d="m9 18 6-6-6-6" /></svg>
}

function Accordion({ id, label, meta, open, toggle, children }: { id: string; label: string; meta: string; open: boolean; toggle: (id: string) => void; children: ReactNode }) {
  return <>
    <button type="button" className="acc" onClick={() => toggle(id)} aria-expanded={open} aria-controls={`acc-${id}`}><Chevron /><span className="nw">{label}</span><span className="t-c nw" style={{ marginLeft: 'auto' }}>{meta}</span></button>
    {open && <div id={`acc-${id}`}>{children}</div>}
  </>
}

/** Every evaluated option of the image: seconds against residual error, chosen option ringed. */
function OptionsPlot({ analysis, choice, target }: { analysis: Analysis; choice: QcTarget; target: string }) {
  const frontier = analysis.quality_constrained?.frontier
  const assisted = frontier?.assisted ?? [], manual = frontier?.manual ?? []
  const xMax = Math.max(20, Math.ceil(choice.predicted_weighted_error_rate * 100 / 5) * 5)
  const yMax = Math.max(600, Math.ceil(choice.predicted_workload * 1.1 / 200) * 200)
  const position = (seconds: number, rate: number) => ({ left: `${rate * 100 / xMax * 100}%`, top: `${100 - seconds / yMax * 100}%` })
  const inside = (seconds: number, rate: number) => seconds <= yMax && rate * 100 <= xMax
  const yTicks = [0, 1, 2, 3].map(step => step * yMax / 3)
  const xTicks = [0, 1, 2, 3, 4].map(step => step * xMax / 4)
  return <div style={{ padding: '4px 20px 18px', display: 'flex', flexDirection: 'column', gap: 10 }}>
    <div style={{ position: 'relative', height: 180, margin: '6px 4px 22px 38px' }} role="img" aria-label="Các phương án theo giây và lỗi còn lại">
      {yTicks.map(value => <div key={value}><div style={{ position: 'absolute', left: 0, right: 0, height: 1, background: 'var(--line)', top: `${100 - value / yMax * 100}%` }} />
        <span className="nw" style={{ position: 'absolute', left: -40, width: 34, textAlign: 'right', fontSize: 12, color: 'var(--t2)', transform: 'translateY(-50%)', top: `${100 - value / yMax * 100}%` }}>{fixed(value, 0)} s</span></div>)}
      {xTicks.map(value => <span key={value} className="nw" style={{ position: 'absolute', bottom: -22, fontSize: 12, color: 'var(--t2)', transform: 'translateX(-50%)', left: `${value / xMax * 100}%` }}>{fixed(value, 0)}%</span>)}
      <div style={{ position: 'absolute', top: 0, bottom: 0, width: 1, background: 'var(--muted)', left: `${Number(target) * 100 / xMax * 100}%` }} />
      {assisted.filter(point => inside(point.predicted_workload, point.predicted_weighted_error_rate)).map(point => <span key={'a' + point.option} title={`${fixed(point.predicted_workload, 0)} s, còn ${fixed(point.predicted_weighted_error_rate * 100)}%`}
        style={{ position: 'absolute', borderRadius: '50%', transform: 'translate(-50%,-50%)', width: 6, height: 6, background: 'var(--corr)', opacity: 0.8, ...position(point.predicted_workload, point.predicted_weighted_error_rate) }} />)}
      {manual.filter(point => inside(point.predicted_workload, point.predicted_weighted_error_rate)).map(point => <span key={'m' + point.option} title={`${fixed(point.predicted_workload, 0)} s, còn ${fixed(point.predicted_weighted_error_rate * 100)}%`}
        style={{ position: 'absolute', borderRadius: '50%', transform: 'translate(-50%,-50%)', width: 7, height: 7, background: 'var(--man)', ...position(point.predicted_workload, point.predicted_weighted_error_rate) }} />)}
      <span title="Đề xuất" style={{ position: 'absolute', borderRadius: '50%', transform: 'translate(-50%,-50%)', width: 12, height: 12, border: '2px solid var(--t1)', boxSizing: 'border-box', ...position(choice.predicted_workload, choice.predicted_weighted_error_rate) }} />
    </div>
    <div style={{ display: 'flex', gap: 14 }} className="t-c">
      <span className="nw" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}><span style={{ width: 7, height: 7, borderRadius: '50%', background: 'var(--corr)' }} />Dùng nhãn AI</span>
      <span className="nw" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}><span style={{ width: 7, height: 7, borderRadius: '50%', background: 'var(--man)' }} />Gán từ đầu</span>
      <span className="nw" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}><span style={{ width: 9, height: 9, borderRadius: '50%', border: '2px solid var(--t1)', boxSizing: 'border-box' }} />Đề xuất</span>
    </div>
  </div>
}

function Studio({ imageId }: { imageId: string }) {
  const { target, setTarget } = useStudio()
  const [search, setSearch] = useSearchParams()
  const batchId = search.get('batch')
  const evaluation = search.get('evaluation') === '1'
  const query = useQuery({ queryKey: ['image', imageId, evaluation], queryFn: () => api.image(imageId, evaluation), placeholderData: previous => previous?.image_id === imageId ? previous : undefined })
  const batch = useQuery({ queryKey: ['batch', batchId, target], queryFn: () => api.batch(batchId!, target), enabled: !!batchId, placeholderData: previous => previous })
  const [kind, setKind] = useState<Kind | null>(null)
  const [hover, setHover] = useState<Item | null>(null)
  const [selected, setSelected] = useState<Item | null>(null)
  const [open, setOpen] = useState<string | null>(null)
  const [layers, setLayers] = useState({ boxes: true, regions: true })
  const [focus, setFocus] = useState(false)
  const [scale, setScale] = useState(1)
  const viewer = useRef<ViewerHandle>(null)
  const analysis = query.data
  const maxSeverity = useMemo(() => Math.max(1e-9, ...(analysis?.boxes ?? []).map(box => box.expected_severity ?? 0)), [analysis])

  if (query.isPending) return <div style={{ height: '100vh', minHeight: 640, display: 'flex' }}><div style={{ flex: 1, background: 'var(--stage)', position: 'relative' }}><div className="scan" /></div><div style={{ flex: '0 0 380px', borderLeft: '1px solid var(--line)', padding: 20 }}><Skeleton height={240} /></div></div>
  if (query.error || !analysis) return <main style={{ padding: '40px 48px' }}><Problem title="Không tải được ảnh" message={query.error?.message} retry={() => void query.refetch()} /></main>
  const block = analysis.quality_constrained
  const choice = block?.targets.find(item => sameTarget(item.target_weighted_error_rate, target))
  if (!block || !choice) return <main style={{ padding: '40px 48px' }}><Problem title="Ảnh chưa có đề xuất v5-qc" message="Máy chủ không trả về quyết định cho mục tiêu này." /></main>

  const hasTruth = analysis.source?.kind === 'final_test'
  const truth = evaluation ? analysis.evaluation : undefined
  const truthOn = !!truth
  const truthTarget = truth?.quality_constrained?.targets.find(item => sameTarget(item.target_weighted_error_rate, target))
  const truthKind = (box: BoxEstimate) => truth?.boxes.find(item => item.pred_id === box.pred_id)?.true_kind
  const isManual = choice.decision === 'manual_annotation'
  const plan = isManual ? [] : choice.region_keys_to_check
  const operations = analysis.expected_operations
  const unreviewedRate = block.predicted_unreviewed_weighted_errors != null ? block.predicted_unreviewed_weighted_errors / block.predicted_weighted_objects : NaN
  const active = hover ?? selected
  const pick = (item: Item) => setSelected(item)
  const toggleTruth = () => { const next = new URLSearchParams(search); if (evaluation) next.delete('evaluation'); else next.set('evaluation', '1'); setSearch(next, { replace: true }) }

  // ---------- overlays ----------
  const boxStyle = (box: BoxEstimate) => {
    let color = KIND_COLOR[dominant(box)], alpha = 0.3 + 0.7 * Math.sqrt((box.expected_severity ?? 0) / maxSeverity), weight = alpha > 0.7 ? 2 : 1.5
    if (truthOn) { const trueKind = truthKind(box) ?? 'correct'; color = TRUTH_COLOR[trueKind] ?? '#ffffff'; alpha = trueKind === 'correct' ? 0.5 : 1; weight = 2 }
    if (kind === 'add') alpha = 0.1
    else if (kind) { alpha = 0.1 + 0.9 * Math.min(1, percentOf(events(box)[kind]) / 50); color = KIND_COLOR[kind] }
    return { color, alpha, weight }
  }
  const regionsShown = !layers.regions || (kind !== null && kind !== 'add') ? []
    : analysis.missing.regions.filter(region => plan.includes(region.region_key) || kind === 'add')
  const missedTruth = truthOn ? truth.ground_truth_boxes.filter(box => box.missed_by_prelabels) : []
  const overlay = (unit: number) => <>
    {regionsShown.map(region => {
      const [x1, y1, x2, y2] = region.xyxy, index = plan.indexOf(region.region_key), lit = active === `r${region.region_key}`
      return <g key={'r' + region.region_key} className="shape" role="button" aria-label={`Vùng nghi thiếu, khoảng ${fixed(region.expected_objects)} đối tượng`}
        onClick={() => pick(`r${region.region_key}`)} onPointerEnter={() => setHover(`r${region.region_key}`)} onPointerLeave={() => setHover(null)}>
        <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} rx={4 / unit} vectorEffect="non-scaling-stroke" stroke="#49d3f2" strokeWidth={lit ? 2 : 1.5} strokeDasharray="5 4"
          style={{ fill: lit ? 'rgba(73,211,242,0.10)' : 'transparent' }} />
        <g transform={`translate(${x1} ${y1}) scale(${1 / unit})`} style={{ pointerEvents: 'none' }}>
          <circle r="10" fill="#49d3f2" /><text y="4.3" textAnchor="middle" fontSize="12" fontWeight="600" fill="#062027" fontFamily="inherit">{index >= 0 ? index + 1 : '·'}</text>
        </g>
      </g>
    })}
    {missedTruth.map(box => { const [x1, y1, x2, y2] = box.xyxy
      return <rect key={'t' + box.box_index} x={x1} y={y1} width={x2 - x1} height={y2 - y1} rx={2 / unit} vectorEffect="non-scaling-stroke" fill="none" stroke="#ffffff" strokeWidth={2} style={{ pointerEvents: 'none' }} /> })}
    {layers.boxes && [...analysis.boxes].sort((a, b) => (a.expected_severity ?? 0) - (b.expected_severity ?? 0)).map(box => {
      const [x1, y1, x2, y2] = box.xyxy, { color, alpha, weight } = boxStyle(box), lit = active === `b${box.pred_id}`
      return <g key={'b' + box.pred_id} className="shape" role="button" aria-label={`${box.class_name}, tin cậy ${percentOf(box.confidence ?? 0)}%`}
        onClick={() => pick(`b${box.pred_id}`)} onPointerEnter={() => setHover(`b${box.pred_id}`)} onPointerLeave={() => setHover(null)}>
        {lit && <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} rx={2 / unit} vectorEffect="non-scaling-stroke" fill="none" stroke="rgba(0,0,0,0.7)" strokeWidth={6.5} />}
        <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} rx={2 / unit} vectorEffect="non-scaling-stroke" stroke={color} strokeWidth={lit ? 2.5 : weight} strokeOpacity={lit ? 1 : alpha} />
      </g>
    })}
  </>

  // ---------- hover / selection card ----------
  let card: ReactNode = null
  if (active?.startsWith('b')) {
    const box = analysis.boxes.find(item => item.pred_id === Number(active.slice(1)))
    if (box) {
      const value = events(box), trueKind = truthKind(box)
      card = <CardFrame swatch={`2px solid ${KIND_COLOR[dominant(box)]}`} title={box.class_name} meta={`tin cậy ${percentOf(box.confidence ?? 0)}%`} closable={!!selected && hover === null} close={() => setSelected(null)}>
        {(['delete', 'resize', 'relabel'] as BoxKind[]).map(key => <CardRow key={key} name={KIND_NAME[key]} color={KIND_COLOR[key]} value={`${percentOf(value[key])}%`} width={`${percentOf(value[key])}%`} />)}
        {truthOn && <span style={{ fontSize: 13, color: 'var(--t1)' }}>Theo nhãn chuẩn: {TRUTH_NAME[trueKind ?? 'correct'] ?? trueKind}</span>}
      </CardFrame>
    }
  } else if (active?.startsWith('r')) {
    const key = Number(active.slice(1)), region = analysis.missing.regions.find(item => item.region_key === key), index = plan.indexOf(key)
    if (region) card = <CardFrame swatch="1.5px dashed #49d3f2" title="Vùng nghi thiếu" meta={index >= 0 ? `xem thứ ${index + 1}` : 'ngoài kế hoạch'} closable={!!selected && hover === null} close={() => setSelected(null)}>
      <CardRow name="Đối tượng" color="#49d3f2" value={`≈ ${fixed(region.expected_objects)}`} width={`${Math.min(100, (region.expected_objects ?? 0) / 3 * 100)}%`} />
    </CardFrame>
  }

  // ---------- decision and AI vs redraw ----------
  const option = choice.option
  const steps = isManual ? ['Bỏ toàn bộ nhãn AI', `Quét ảnh ${fixed(option.search_seconds, 0)} s và vẽ lại mọi đối tượng`]
    : [`Kiểm từng box, ${fixed(option.box_check_seconds, option.box_check_seconds % 1 ? 1 : 0)} s mỗi box`, `Tìm đối tượng thiếu trong ${fixed(option.search_seconds, 0)} s`,
      ...(option.regions_checked ? [`Xem ${option.regions_checked} vùng đánh số, ${fixed(option.seconds_per_region, 0)} s mỗi vùng`] : [])]
  const objects = block.predicted_weighted_objects
  const alternative = isManual ? choice.alternatives?.assisted : choice.alternatives?.manual
  const fallbackManual = { predicted_workload: choice.manual_option_predicted_workload, predicted_weighted_error_rate: choice.manual_option_predicted_weighted_residual_errors / objects }
  const other = alternative ?? (isManual ? undefined : fallbackManual)
  const ai = isManual ? other : choice, redraw = isManual ? choice : other
  const columns = [
    { title: 'Dùng nhãn AI', point: ai, chosen: !isManual, color: 'var(--corr)' },
    { title: 'Gán từ đầu', point: redraw, chosen: isManual, color: 'var(--man)' },
  ]
  const widest = Math.max(ai?.predicted_workload ?? 0, redraw?.predicted_workload ?? 0) || 1
  let verdict = ''
  if (ai && redraw) {
    const secondsGap = redraw.predicted_workload - ai.predicted_workload, rateGap = (redraw.predicted_weighted_error_rate - ai.predicted_weighted_error_rate) * 100
    verdict = (secondsGap >= 0 ? `Dùng nhãn AI ít hơn ${fixed(secondsGap, 0)} s` : `Gán từ đầu ít hơn ${fixed(-secondsGap, 0)} s`)
      + (Math.abs(rateGap) < 0.05 ? ', lỗi còn lại tương đương.' : rateGap < 0 ? `; gán từ đầu còn ít lỗi hơn ${fixed(-rateGap)} điểm.` : `; dùng nhãn AI còn ít lỗi hơn ${fixed(rateGap)} điểm.`)
  }

  // ---------- lists ----------
  const sortKind = kind && kind !== 'add' ? kind : null
  const boxItems = [...analysis.boxes].sort((a, b) => sortKind ? events(b)[sortKind] - events(a)[sortKind] : (b.expected_severity ?? 0) - (a.expected_severity ?? 0)).slice(0, 8)
  const regionItems = [...analysis.missing.regions].sort((a, b) => (b.expected_objects ?? 0) - (a.expected_objects ?? 0))
  const effort = analysis.effort
  const cuts = effort.level_details?.[effort.level_cut_points]
  const tech: [string, string][] = [
    ['Số box nhãn AI', String(operations.prelabel_count)], ['Số đối tượng dự kiến', fixed(operations.ground_truth_objects)],
    ['Effort Score', fixed(effort.effort_score, 3)], ['Ngưỡng Effort Score', cuts ? `${number.format(cuts.medium_from)} và ${number.format(cuts.high_from)}` : '—'],
    ['Lỗi có trọng số', `${fixed(block.predicted_unreviewed_weighted_errors, 2)} / ${fixed(objects, 2)}`],
  ]
  const optionCount = (block.frontier?.assisted.length ?? 0) + (block.frontier?.manual.length ?? 0)
  const toggle = (id: string) => setOpen(value => value === id ? null : id)

  // ---------- navigation ----------
  const images = batch.data?.images ?? []
  const index = images.findIndex(image => image.image_id === imageId)
  const neighbour = (offset: number) => images[index + offset] ? `/image/${images[index + offset].image_id}?batch=${batchId}${evaluation ? '&evaluation=1' : ''}` : null
  const previous = neighbour(-1), next = neighbour(1)
  const truthKinds = truth?.operations
  const kindMax = KINDS.map(key => operations[key] ?? 0)

  return <div style={{ height: '100vh', minHeight: 640, display: 'flex', flexDirection: 'column' }}>
    <header style={{ flex: '0 0 52px', display: 'flex', alignItems: 'center', gap: 12, padding: '0 16px', borderBottom: '1px solid var(--line)' }}>
      {batchId ? <Link to={`/batch/${batchId}`} className="nw" style={{ fontSize: 14, color: 'var(--t2)' }}>{batch.data?.batch.name ?? 'Lô ảnh'}</Link>
        : <Link to="/image" className="nw" style={{ fontSize: 14, color: 'var(--t2)' }}>Phân tích ảnh</Link>}
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--muted)" strokeWidth="2" aria-hidden="true"><path d="m9 18 6-6-6-6" /></svg>
      <span className="nw" title={analysis.image_id} style={{ fontSize: 14, fontWeight: 500 }}>{batchId && index >= 0 ? `Ảnh ${index + 1}/${images.length}` : `Ảnh ${analysis.image_id}`}</span>
      {batchId && <div style={{ display: 'flex', gap: 2, marginLeft: 4 }}>
        <NavButton to={previous} label="Ảnh trước" path="m15 18-6-6 6-6" />
        <NavButton to={next} label="Ảnh sau" path="m9 18 6-6-6-6" />
      </div>}
      <div style={{ flex: 1 }} />
      <span className="t-c nw">Mục tiêu lỗi</span>
      <TargetSeg value={target} onChange={setTarget} label="Mục tiêu lỗi của lô" />
      <button type="button" onClick={toggleTruth} disabled={!hasTruth} aria-pressed={truthOn} title={hasTruth ? 'So với nhãn chuẩn, chỉ để đánh giá' : 'Ảnh này không có nhãn chuẩn'} className="nw"
        style={{ display: 'inline-flex', alignItems: 'center', gap: 8, height: 32, padding: '0 10px', borderRadius: 8, fontSize: 13, fontWeight: 500, color: hasTruth ? 'var(--t1)' : 'var(--t3)' }}>
        <span style={{ position: 'relative', width: 26, height: 16, borderRadius: 8, background: evaluation ? 'var(--acc)' : 'var(--line2)' }}>
          <span style={{ position: 'absolute', top: 2, width: 12, height: 12, borderRadius: '50%', background: '#ffffff', transition: 'left .15s', left: evaluation ? 12 : 2 }} />
        </span>Nhãn chuẩn
      </button>
    </header>

    <div style={{ flex: 1, minHeight: 0, display: 'flex' }}>
      <section aria-label="Ảnh" style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', background: 'var(--stage)' }}>
        <div style={{ flex: '0 0 44px', display: 'flex', alignItems: 'center', gap: 2, padding: '0 10px', borderBottom: '1px solid var(--stage-line)' }}>
          <LayerButton on={layers.boxes} label="Box nhãn AI" swatch="2px solid #f4d35e" radius={2} toggle={() => setLayers(value => ({ ...value, boxes: !value.boxes }))} />
          <LayerButton on={layers.regions} label="Vùng nghi thiếu" swatch="1.5px dashed #49d3f2" radius={2} toggle={() => setLayers(value => ({ ...value, regions: !value.regions }))} />
          {kind && <button type="button" onClick={() => setKind(null)} className="nw" style={{ display: 'inline-flex', alignItems: 'center', gap: 8, height: 28, marginLeft: 8, padding: '0 8px 0 10px', borderRadius: 14, background: 'var(--raised)', fontSize: 13 }}>
            <span style={{ width: 8, height: 8, borderRadius: '50%', background: KIND_COLOR[kind] }} />{KIND_NAME[kind]}
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-label="Bỏ lọc"><path d="M18 6 6 18M6 6l12 12" /></svg></button>}
          {query.isFetching && <span className="t-c nw" style={{ marginLeft: 12 }}>Đang tải…</span>}
          <div style={{ flex: 1 }} />
          <button type="button" className="ib" onClick={() => viewer.current?.zoomOut()} disabled={scale <= 1} aria-label="Thu nhỏ"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M5 12h14" /></svg></button>
          <span className="nw" style={{ width: 48, textAlign: 'center', fontSize: 13, color: 'var(--t2)' }}>{Math.round(scale * 100)}%</span>
          <button type="button" className="ib" onClick={() => viewer.current?.zoomIn()} disabled={scale >= 8} aria-label="Phóng to"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M12 5v14M5 12h14" /></svg></button>
          <button type="button" className="ib" onClick={() => viewer.current?.fit()} aria-label="Vừa khung" title="Vừa khung"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><rect x="5" y="7" width="14" height="10" rx="1" /><path d="M3 4h4M17 4h4M3 20h4M17 20h4" /></svg></button>
          <button type="button" className="ib" onClick={() => setFocus(value => !value)} aria-pressed={focus} aria-label="Toàn màn hình" title="Toàn màn hình (phím F)"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d={focus ? 'M9 4v5H4M15 4v5h5M15 20v-5h5M9 20v-5H4' : 'M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5'} /></svg></button>
        </div>
        {analysis.input_note && <p className="t-c" style={{ padding: '8px 16px', color: 'var(--warn)', borderBottom: '1px solid var(--stage-line)' }}>{analysis.input_note}</p>}
        <WorkspaceViewer ref={viewer} imageUrl={api.imageUrl(analysis.image_id)} width={analysis.image.width} height={analysis.image.height} label={`Ảnh ${analysis.image_id}`}
          overlay={overlay} onScale={setScale} onBackground={() => setSelected(null)}
          onKey={key => { if (key === 'Escape') { setSelected(null); return true } if (key === 'f' || key === 'F') { setFocus(value => !value); return true } return false }}>
          {card}
        </WorkspaceViewer>
        {!focus && batchId && images.length > 0 && <nav aria-label="Ảnh trong lô" style={{ flex: '0 0 auto', display: 'flex', alignItems: 'center', gap: 6, padding: '8px 12px', borderTop: '1px solid var(--stage-line)', overflowX: 'auto' }}>
          {images.map((image, position) => <Link key={image.image_id} className="film" to={`/image/${image.image_id}?batch=${batchId}${evaluation ? '&evaluation=1' : ''}`} aria-label={`Ảnh ${position + 1}`}
            aria-current={position === index ? 'true' : undefined} style={{ flex: 'none', display: 'flex', flexDirection: 'column', gap: 4 }}>
            <img src={api.imageUrl(image.image_id)} alt="" loading="lazy" style={{ width: 88, height: 50, objectFit: 'cover', borderRadius: 4, display: 'block', ...(position === index ? { outline: '2px solid var(--t1)', outlineOffset: -2 } : { opacity: 0.55 }) }} />
            <span style={{ height: 2, borderRadius: 1, background: DECISION_COLOR[image.decision] }} />
          </Link>)}
        </nav>}
      </section>

      {!focus && <aside className="inspector" aria-label="Kết quả phân tích" style={{ flex: '0 0 380px', boxSizing: 'border-box', borderLeft: '1px solid var(--line)', display: 'flex', flexDirection: 'column', overflowY: 'auto' }}>
        <section aria-label="Quyết định" style={{ padding: '18px 20px', display: 'flex', alignItems: 'center', gap: 12 }}>
          <span style={{ width: 10, height: 10, borderRadius: 3, background: DECISION_COLOR[choice.decision] }} />
          <span className="t-m2">{decisionName[choice.decision]}</span>
          <span className="t-c nw" style={{ marginLeft: 'auto' }}>ALCE đề xuất</span>
        </section>

        <section aria-labelledby="ai" style={{ padding: '18px 20px 16px', borderTop: '1px solid var(--line)', display: 'flex', flexDirection: 'column', gap: 14 }}>
          <h2 id="ai" className="t-h">Nhãn AI hiện tại</h2>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}><span className="t-m2">{fixed(unreviewedRate * 100, 0)}%</span><span className="t-c nw">Lỗi ban đầu</span></div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }} title="Effort Score: công sửa mọi lỗi chia cho công vẽ lại toàn bộ đối tượng (mô hình P4). Không phải tỉ lệ thời gian của phương án.">
              <span className="t-m2">{fixed(effort.effort_score, 2)}</span><span className="t-c nw">Effort Score, {LEVEL_NAME[effort.level] ?? effort.level}</span></div>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
            <div style={{ display: 'flex', gap: 2, height: 6, margin: '2px 0 8px' }} aria-hidden="true">
              {KINDS.map((key, position) => <span key={key} className="bar" style={{ borderRadius: 2, background: KIND_COLOR[key], flex: Math.max(kindMax[position], 0.05), opacity: kind && kind !== key ? 0.3 : 1 }} />)}
            </div>
            {truthOn && <div className="t-c" style={{ display: 'flex', justifyContent: 'flex-end', gap: 10, padding: '0 10px 2px' }}><span style={{ width: 44, textAlign: 'right' }}>AI</span><span style={{ width: 44, textAlign: 'right' }}>Chuẩn</span></div>}
            {KINDS.map(key => <button key={key} type="button" className="er" aria-pressed={kind === key} onClick={() => { setKind(kind === key ? null : key); setSelected(null) }} style={kind && kind !== key ? { opacity: 0.55 } : undefined}>
              <span style={{ width: 10, height: 10, boxSizing: 'border-box', ...(key === 'add' ? { borderRadius: '50%', border: '2px solid #49d3f2' } : { borderRadius: 2, background: KIND_COLOR[key] }) }} />
              <span className="nw">{KIND_NAME[key]}</span>
              <span className="nw" style={{ display: 'flex', gap: 10 }}><span style={{ width: 44, textAlign: 'right', fontWeight: 500 }}>≈ {fixed(operations[key])}</span>
                {truthOn && <span style={{ width: 44, textAlign: 'right', color: 'var(--t2)' }}>{fixed(truthKinds?.[key], 0)}</span>}</span>
            </button>)}
          </div>
        </section>

        <section aria-labelledby="opt" style={{ padding: '18px 20px 20px', borderTop: '1px solid var(--line)', display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between' }}><h2 id="opt" className="t-h">Nhãn AI hay gán từ đầu</h2><span className="t-c nw">giây mô phỏng</span></div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
            {columns.map(column => <div key={column.title} style={{ display: 'flex', flexDirection: 'column', gap: 10, padding: '12px 12px 14px', borderRadius: 10, ...(column.chosen ? { background: 'var(--raised)', boxShadow: 'inset 0 0 0 1px var(--ring)' } : { boxShadow: 'inset 0 0 0 1px var(--line)' }) }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, height: 20 }}><span className="nw" style={{ fontSize: 14, fontWeight: 500 }}>{column.title}</span>
                {column.chosen && <span className="nw" style={{ marginLeft: 'auto', fontSize: 12, lineHeight: '16px', fontWeight: 500, padding: '2px 6px', borderRadius: 5, background: 'var(--acc-soft)', color: 'var(--acc-text)' }}>Đề xuất</span>}</div>
              {column.point ? <>
                <span className="t-m1">{fixed(column.point.predicted_workload, 0)}<span className="unit">s</span></span>
                <span style={{ height: 4, borderRadius: 2, background: 'var(--base)' }}><span className="bar" style={{ display: 'block', height: 4, borderRadius: 2, background: column.color, width: `${column.point.predicted_workload / widest * 100}%` }} /></span>
                <span style={{ display: 'flex', flexDirection: 'column', gap: 2 }}><span className="t-c nw">Lỗi còn lại</span><span className="nw" style={{ fontSize: 16, lineHeight: '22px', fontWeight: 600 }}>{fixed(column.point.predicted_weighted_error_rate * 100)}%</span></span>
              </> : <span className="t-c">Chưa có phương án này. Phân tích lại ảnh để xem.</span>}
            </div>)}
          </div>
          {verdict && <p style={{ fontSize: 14, lineHeight: '20px', color: 'var(--t2)' }}>{verdict}</p>}
          {truthOn && truthTarget && <div style={{ display: 'flex', flexDirection: 'column', gap: 4, padding: '10px 12px', borderRadius: 8, border: '1px solid var(--line2)' }}>
            <span className="nw" style={{ fontSize: 13, fontWeight: 500 }}>Mô phỏng trên nhãn chuẩn</span>
            <span className="nw" style={{ fontSize: 14 }}>{fixed(truthTarget.realized_workload, 0)} s, còn {fixed(truthTarget.realized_weighted_error_rate * 100)}% lỗi</span>
            <span className="t-c">Tốt nhất theo nhãn chuẩn: {decisionName[truthTarget.oracle_decision].toLowerCase()}{truthTarget.oracle_decision === choice.decision ? ', trùng đề xuất.' : ', khác đề xuất.'}</span>
          </div>}
        </section>

        <Accordion id="steps" label="Cách thực hiện" meta={`${steps.length} bước`} open={open === 'steps'} toggle={toggle}>
          <ol style={{ margin: 0, padding: '4px 20px 18px', listStyle: 'none', display: 'flex', flexDirection: 'column', gap: 10 }}>
            {steps.map((text, position) => <li key={text} style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: 14 }}>
              <span style={{ flex: 'none', display: 'inline-flex', alignItems: 'center', justifyContent: 'center', width: 20, height: 20, borderRadius: '50%', border: '1px solid var(--line2)', fontSize: 12, color: 'var(--t2)' }}>{position + 1}</span>{text}</li>)}
          </ol>
        </Accordion>
        <Accordion id="plot" label="Các phương án đã đánh giá" meta={String(optionCount)} open={open === 'plot'} toggle={toggle}>
          <OptionsPlot analysis={analysis} choice={choice} target={target} />
        </Accordion>
        <Accordion id="boxes" label="Box nghi lỗi" meta={String(analysis.boxes.length)} open={open === 'boxes'} toggle={toggle}>
          <div style={{ padding: '0 12px 14px', display: 'flex', flexDirection: 'column' }}>
            {boxItems.map(box => <button key={box.pred_id} type="button" className={'li' + (active === `b${box.pred_id}` ? ' is-active' : '')} onClick={() => pick(`b${box.pred_id}`)}
              onMouseEnter={() => setHover(`b${box.pred_id}`)} onMouseLeave={() => setHover(null)}>
              <span style={{ width: 10, height: 10, boxSizing: 'border-box', borderRadius: 2, border: `2px solid ${KIND_COLOR[dominant(box)]}` }} />
              <span className="nw" style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{box.class_name}</span>
              <span className="nw" style={{ color: 'var(--t2)' }}>{sortKind ? `${KIND_NAME[sortKind].toLowerCase()} ${percentOf(events(box)[sortKind])}%` : `mức lỗi ${fixed(box.expected_severity, 2)}`}</span>
            </button>)}
          </div>
        </Accordion>
        <Accordion id="regions" label="Vùng nghi thiếu" meta={String(regionItems.length)} open={open === 'regions'} toggle={toggle}>
          <div style={{ padding: '0 12px 14px', display: 'flex', flexDirection: 'column' }}>
            {regionItems.map(region => { const position = plan.indexOf(region.region_key), inPlan = position >= 0
              return <button key={region.region_key} type="button" className={'li' + (active === `r${region.region_key}` ? ' is-active' : '')}
                onClick={() => { pick(`r${region.region_key}`); if (!inPlan) setKind('add') }} onMouseEnter={() => setHover(`r${region.region_key}`)} onMouseLeave={() => setHover(null)}>
                <span style={{ width: 10, height: 10, boxSizing: 'border-box', borderRadius: 2, border: '1.5px dashed #49d3f2' }} />
                <span className="nw">{inPlan ? `Vùng ${position + 1}, trong kế hoạch` : 'Ngoài kế hoạch'}</span>
                <span className="nw" style={{ color: 'var(--t2)' }}>≈ {fixed(region.expected_objects)} đối tượng</span>
              </button> })}
          </div>
        </Accordion>
        <Accordion id="tech" label="Thông số" meta="" open={open === 'tech'} toggle={toggle}>
          <div style={{ padding: '0 20px 18px', display: 'flex', flexDirection: 'column', gap: 8 }}>
            {tech.map(([key, value]) => <span key={key} style={{ display: 'flex', justifyContent: 'space-between', gap: 12, fontSize: 14 }}><span style={{ color: 'var(--t2)' }}>{key}</span><span className="nw">{value}</span></span>)}
          </div>
        </Accordion>
        <div style={{ borderTop: '1px solid var(--line)' }} />
      </aside>}
    </div>
  </div>
}

function CardFrame({ swatch, title, meta, closable, close, children }: { swatch: string; title: string; meta: string; closable: boolean; close: () => void; children: ReactNode }) {
  return <div style={{ position: 'absolute', left: 16, bottom: 16, zIndex: 5, width: 260, boxSizing: 'border-box', padding: '14px 16px', borderRadius: 10, background: 'var(--card)',
    border: '1px solid var(--line2)', boxShadow: '0 12px 32px var(--shadow)', display: 'flex', flexDirection: 'column', gap: 10 }} onPointerDown={event => event.stopPropagation()}>
    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
      <span style={{ width: 10, height: 10, borderRadius: 2, boxSizing: 'border-box', border: swatch }} />
      <strong className="nw" style={{ fontSize: 14, fontWeight: 600 }}>{title}</strong><span className="t-c nw" style={{ marginLeft: 'auto' }}>{meta}</span>
      {closable && <button type="button" className="ib" onClick={close} aria-label="Bỏ chọn" style={{ width: 24, height: 24, marginRight: -6 }}><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12" /></svg></button>}
    </div>
    {children}
  </div>
}

function CardRow({ name, color, value, width }: { name: string; color: string; value: string; width: string }) {
  return <div style={{ display: 'grid', gridTemplateColumns: '84px minmax(0,1fr) 40px', alignItems: 'center', gap: 10, fontSize: 13 }}>
    <span className="nw" style={{ color: 'var(--t2)' }}>{name}</span>
    <span style={{ height: 4, borderRadius: 2, background: 'var(--base)' }}><span className="bar" style={{ display: 'block', height: 4, borderRadius: 2, background: color, width }} /></span>
    <span className="nw" style={{ textAlign: 'right', fontWeight: 500 }}>{value}</span>
  </div>
}

function LayerButton({ on, label, swatch, radius, toggle }: { on: boolean; label: string; swatch: string; radius: number; toggle: () => void }) {
  return <button type="button" className="lay nw" onClick={toggle} aria-pressed={on}>
    <span style={{ width: 10, height: 10, boxSizing: 'border-box', border: swatch, borderRadius: radius, opacity: on ? 1 : 0.35 }} />{label}
  </button>
}

function NavButton({ to, label, path }: { to: string | null; label: string; path: string }) {
  const icon = <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d={path} /></svg>
  return to ? <Link className="ib" to={to} aria-label={label}>{icon}</Link> : <button type="button" className="ib" disabled aria-label={label}>{icon}</button>
}

export default function Workspace() {
  const { id = '' } = useParams()
  return <Studio key={id} imageId={id} />
}
