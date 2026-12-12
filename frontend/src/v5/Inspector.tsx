import { useMemo, useState } from 'react'
import { Badge, Info } from '../components/ui'
import type { Selection } from './AnnotationViewer'
import { actionColour, actionLabel, number, percent } from './format'
import type { Analysis, BoxEstimate, SuggestedAction, Xyxy } from './types'

function Crop({ imageUrl, xyxy, width, height }: { imageUrl: string; xyxy: Xyxy; width: number; height: number }) {
  const [x1, y1, x2, y2] = xyxy
  const pad = 0.15
  const boxWidth = Math.max(1, x2 - x1), boxHeight = Math.max(1, y2 - y1)
  const left = Math.max(0, x1 - boxWidth * pad), top = Math.max(0, y1 - boxHeight * pad)
  const right = Math.min(width, x2 + boxWidth * pad), bottom = Math.min(height, y2 + boxHeight * pad)
  const cropWidth = right - left, cropHeight = bottom - top
  const size = 132
  const scale = size / Math.max(cropWidth, cropHeight)
  return <div className="v5-crop" style={{ width: cropWidth * scale, height: cropHeight * scale,
    backgroundImage: `url(${imageUrl})`, backgroundSize: `${width * scale}px ${height * scale}px`,
    backgroundPosition: `${-left * scale}px ${-top * scale}px` }} role="img" aria-label="Vùng cắt của box" />
}

function BoxDetail({ box, analysis, imageUrl }: { box: BoxEstimate; analysis: Analysis; imageUrl: string }) {
  const truth = analysis.evaluation?.boxes.find(item => item.pred_id === box.pred_id)
  const values: [string, string, string?][] = [
    ['p_DELETE', percent(box.p_delete, 1), 'P(box nên bị xóa).'],
    ['p_RESIZE | KEEP', percent(box.p_resize_given_keep, 1), 'P(cần chỉnh khung | box được giữ).'],
    ['p_RELABEL | KEEP', percent(box.p_relabel_given_keep, 1), 'P(cần đổi lớp | box được giữ).'],
    ['p_DUPLICATE | DELETE', percent(box.p_duplicate_given_delete, 1)],
    ['IoU dự đoán', number(box.predicted_iou)],
    ['Expected severity', number(box.expected_severity)],
  ]
  return <div className="v5-detail">
    <Crop imageUrl={imageUrl} xyxy={box.xyxy} width={analysis.image.width} height={analysis.image.height} />
    <div>
      <div className="v5-detail-head">
        <strong>#{box.pred_id} · {box.class_name}</strong>
        <span className="tabular muted">conf {number(box.confidence)}</span>
        <Badge tone="neutral">{box.size_bucket}</Badge>
        {box.is_critical_class && <Badge tone="red">critical class</Badge>}
      </div>
      <dl className="v5-mini-grid">{values.map(([label, value, hint]) => <div key={label}><dt>{label}{hint && <Info text={hint} />}</dt><dd className="tabular">{value}</dd></div>)}</dl>
      <div className="v5-detail-foot">
        <span>Suggested action: <b style={{ color: actionColour[box.suggested_action] }}>{actionLabel[box.suggested_action]}</b></span>
        <span>Duplicate Rule: <b>{box.duplicate_rule_flag ? 'có cờ' : 'không'}</b></span>
        <span>Targeted flag: <b>{box.targeted_flag ? 'có' : 'không'}</b></span>
        {truth && <span>GT: <b>{truth.true_kind}</b>{truth.iou != null && ` · IoU ${truth.iou.toFixed(2)}`}{truth.ground_truth_class && ` · ${truth.ground_truth_class}`}</span>}
      </div>
      <p className="v5-footnote">Các xác suất là xác suất có điều kiện của từng sự kiện, không phải một phân phối đa lớp và không cộng lại thành 1.</p>
    </div>
  </div>
}

export function ObjectInspector({ analysis, imageUrl, selection, onSelect }: { analysis: Analysis; imageUrl: string; selection: Selection; onSelect: (selection: Selection) => void }) {
  const [search, setSearch] = useState('')
  const [className, setClassName] = useState('')
  const [minimumConfidence, setMinimumConfidence] = useState(0)
  const [action, setAction] = useState<'' | SuggestedAction | 'flagged'>('')
  const classes = useMemo(() => [...new Set(analysis.boxes.map(box => box.class_name))].sort(), [analysis.boxes])
  const boxes = analysis.boxes.filter(box =>
    (!search || box.class_name.includes(search.toLowerCase()) || String(box.pred_id) === search.trim())
    && (!className || box.class_name === className)
    && (box.confidence ?? 0) >= minimumConfidence
    && (!action || (action === 'flagged' ? box.suggested_action !== 'keep' : box.suggested_action === action)))
  const selected = selection?.kind === 'box' ? analysis.boxes.find(box => box.pred_id === selection.id) : undefined
  return <section className="v5-card">
    <div className="v5-card-head"><h3>Object Inspector</h3><small>{boxes.length}/{analysis.boxes.length} pre-label</small></div>
    <div className="v5-filters">
      <input type="search" placeholder="Tìm class hoặc #id" value={search} onChange={event => setSearch(event.target.value)} aria-label="Tìm box" />
      <select value={className} onChange={event => setClassName(event.target.value)} aria-label="Lọc class"><option value="">Mọi class</option>{classes.map(name => <option key={name}>{name}</option>)}</select>
      <label className="v5-range">conf ≥ {minimumConfidence.toFixed(2)}<input type="range" min={0} max={1} step={0.05} value={minimumConfidence} onChange={event => setMinimumConfidence(Number(event.target.value))} /></label>
      <select value={action} onChange={event => setAction(event.target.value as typeof action)} aria-label="Lọc loại lỗi">
        <option value="">Mọi loại lỗi</option><option value="flagged">Có gợi ý kiểm tra</option>
        {(Object.keys(actionLabel) as SuggestedAction[]).map(key => <option key={key} value={key}>{actionLabel[key]}</option>)}
      </select>
    </div>
    {selected && <BoxDetail box={selected} analysis={analysis} imageUrl={imageUrl} />}
    <div className="v5-table-wrap v5-scroll"><table className="v5-table">
      <thead><tr><th>#</th><th>Class</th><th>Conf</th><th>p_DEL</th><th>p_RSZ|K</th><th>p_RLB|K</th><th>Dup</th><th>Severity</th><th>Action</th></tr></thead>
      <tbody>{boxes.map(box => <tr key={box.pred_id} className={'v5-clickable' + (selected?.pred_id === box.pred_id ? ' selected' : '')} onClick={() => onSelect({ kind: 'box', id: box.pred_id })}>
        <td>{box.pred_id}</td><td>{box.class_name}</td><td>{number(box.confidence)}</td><td>{number(box.p_delete)}</td>
        <td>{number(box.p_resize_given_keep)}</td><td>{number(box.p_relabel_given_keep)}</td><td>{box.duplicate_rule_flag ? '●' : ''}</td>
        <td>{number(box.expected_severity)}</td><td><span className="v5-dot" style={{ background: actionColour[box.suggested_action] }} />{actionLabel[box.suggested_action]}</td>
      </tr>)}</tbody>
    </table>{!boxes.length && <p className="v5-footnote">Không có box nào khớp bộ lọc.</p>}</div>
  </section>
}

export function RegionInspector({ analysis, selection, onSelect }: { analysis: Analysis; selection: Selection; onSelect: (selection: Selection) => void }) {
  const { missing } = analysis
  return <section className="v5-card">
    <div className="v5-card-head"><h3>Region Inspector</h3><small>Nguồn đếm: {missing.count_source}</small></div>
    <div className="v5-operations">
      <div><small>E[ADD] từ B1 (candidate)</small><b className="tabular">{number(missing.expected_add_b1)}</b></div>
      <div><small>E[ADD] từ B2 (vùng)</small><b className="tabular">{number(missing.expected_add_b2_region_share)}</b></div>
      <div><small>Tổng E[ADD]</small><b className="tabular">{number(analysis.expected_operations.add)}</b></div>
      <div><small>Vùng / candidate</small><b className="tabular">{missing.regions.length} / {missing.candidates.length}</b></div>
    </div>
    <div className="v5-split">
      <div className="v5-table-wrap"><table className="v5-table">
        <thead><tr><th>Vùng</th><th>Ưu tiên</th><th>Expected</th><th>Diện tích</th><th>Targeted</th></tr></thead>
        <tbody>{missing.regions.map(region => <tr key={region.region_key} className={'v5-clickable' + (selection?.kind === 'region' && selection.id === region.region_key ? ' selected' : '')} onClick={() => onSelect({ kind: 'region', id: region.region_key })}>
          <td>R{region.region_key}</td><td>#{region.priority}</td><td>{number(region.expected_objects)}</td><td>{percent(region.area_fraction, 1)}</td><td>{region.targeted_flag ? '●' : ''}</td>
        </tr>)}</tbody>
      </table>{!missing.regions.length && <p className="v5-footnote">Không có vùng nào.</p>}</div>
      <div className="v5-table-wrap"><table className="v5-table">
        <thead><tr><th>Candidate</th><th>Class</th><th>Conf</th><th>p_missing</th><th>Targeted</th></tr></thead>
        <tbody>{missing.candidates.map(candidate => <tr key={candidate.pred_id} className={'v5-clickable' + (selection?.kind === 'candidate' && selection.id === candidate.pred_id ? ' selected' : '')} onClick={() => onSelect({ kind: 'candidate', id: candidate.pred_id })}>
          <td>C{candidate.pred_id}</td><td>{candidate.class_name}</td><td>{number(candidate.confidence)}</td><td>{number(candidate.p_missing)}</td><td>{candidate.targeted_flag ? '●' : ''}</td>
        </tr>)}</tbody>
      </table>{!missing.candidates.length && <p className="v5-footnote">Không có candidate nào (detection dưới ngưỡng pre-label).</p>}</div>
    </div>
    <p className="v5-footnote">Heatmap: {missing.heatmap.quantity} ({missing.heatmap.rows}×{missing.heatmap.columns}). Bật lớp Heatmap trong viewer để xem.</p>
  </section>
}
