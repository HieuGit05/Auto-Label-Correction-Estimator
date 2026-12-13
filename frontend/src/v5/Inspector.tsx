import { useMemo, useState, type ReactNode } from 'react'
import { Badge, Info } from '../components/ui'
import type { Selection } from './AnnotationViewer'
import { actionColour, actionLabel, number, percent, sizeLabel } from './format'
import type { Analysis, BoxEstimate, Candidate, Region, Xyxy } from './types'

export type InspectorTab = 'boxes' | 'regions' | 'candidates'
type Select = (selection: Selection, focus?: boolean) => void

function Crop({ imageUrl, xyxy, width, height }: { imageUrl: string; xyxy: Xyxy; width: number; height: number }) {
  const [x1, y1, x2, y2] = xyxy
  const pad = 0.15
  const boxWidth = Math.max(1, x2 - x1), boxHeight = Math.max(1, y2 - y1)
  const left = Math.max(0, x1 - boxWidth * pad), top = Math.max(0, y1 - boxHeight * pad)
  const right = Math.min(width, x2 + boxWidth * pad), bottom = Math.min(height, y2 + boxHeight * pad)
  const cropWidth = right - left, cropHeight = bottom - top
  const size = 120
  const scale = size / Math.max(cropWidth, cropHeight)
  return <div className="v5-crop" style={{ width: cropWidth * scale, height: cropHeight * scale,
    backgroundImage: `url(${imageUrl})`, backgroundSize: `${width * scale}px ${height * scale}px`,
    backgroundPosition: `${-left * scale}px ${-top * scale}px` }} role="img" aria-label="Vùng ảnh được chọn" />
}

function Detail({ crop, title, children, foot }: { crop: ReactNode; title: ReactNode; children: ReactNode; foot?: ReactNode }) {
  return <div className="v5-detail">{crop}<div>
    <div className="v5-detail-head">{title}</div>
    <dl className="v5-mini-grid">{children}</dl>
    {foot}
  </div></div>
}
function Item({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return <div><dt>{label}{hint && <Info text={hint} />}</dt><dd className="tabular">{value}</dd></div>
}

function BoxDetail({ box, analysis, imageUrl }: { box: BoxEstimate; analysis: Analysis; imageUrl: string }) {
  const truth = analysis.evaluation?.boxes.find(item => item.pred_id === box.pred_id)
  return <Detail crop={<Crop imageUrl={imageUrl} xyxy={box.xyxy} width={analysis.image.width} height={analysis.image.height} />}
    title={<><strong>Box #{box.pred_id} · {box.class_name}</strong><span className="tabular muted">confidence {number(box.confidence)}</span>
      <Badge tone="neutral">vật {sizeLabel[box.size_bucket] ?? box.size_bucket}</Badge>{box.is_critical_class && <Badge tone="red">lớp quan trọng</Badge>}</>}
    foot={<div className="v5-detail-foot">
      <span>Gợi ý: <b style={{ color: actionColour[box.suggested_action] }}>{actionLabel[box.suggested_action]}</b></span>
      {box.duplicate_rule_flag && <span><b>Trùng theo luật IoU ≥ 0,95</b></span>}
      {truth && <span>Nhãn thật: <b>{truth.true_kind}</b>{truth.iou != null && ` · IoU ${number(truth.iou)}`}{truth.ground_truth_class && ` · ${truth.ground_truth_class}`}</span>}
    </div>}>
    <Item label="Có thể thừa" value={percent(box.p_delete, 1)} hint="Xác suất box nên bị xóa." />
    <Item label="Cần chỉnh khung" value={percent(box.p_resize_given_keep, 1)} hint="Xác suất cần chỉnh khung, nếu box được giữ lại." />
    <Item label="Có thể sai lớp" value={percent(box.p_relabel_given_keep, 1)} hint="Xác suất cần đổi lớp, nếu box được giữ lại." />
    <Item label="IoU dự đoán" value={number(box.predicted_iou)} hint="Độ khớp khung ước lượng với vật thật." />
  </Detail>
}

function RegionDetail({ region, analysis, imageUrl }: { region: Region; analysis: Analysis; imageUrl: string }) {
  return <Detail crop={<Crop imageUrl={imageUrl} xyxy={region.xyxy} width={analysis.image.width} height={analysis.image.height} />}
    title={<><strong>Vùng cần kiểm tra #{region.priority}</strong>{region.targeted_flag && <Badge tone="purple">được đánh dấu khi Chỉnh sửa có trọng tâm</Badge>}</>}
    foot={<p className="v5-footnote">Số vật kỳ vọng là tổng số vật bị sót ước lượng trên các ô bản đồ nhiệt thuộc vùng (head B2, đã hiệu chỉnh). Đây là số lượng kỳ vọng, không phải xác suất, nên có thể lớn hơn 1.</p>}>
    <Item label="Số vật bị sót kỳ vọng" value={number(region.expected_objects)} />
    <Item label="Diện tích so với ảnh" value={percent(region.area_fraction, 1)} />
    <Item label="Thứ hạng ưu tiên" value={`${region.priority} / ${analysis.missing.regions.length}`} hint="Xếp theo số vật kỳ vọng giảm dần." />
  </Detail>
}

function CandidateDetail({ candidate, analysis, imageUrl }: { candidate: Candidate; analysis: Analysis; imageUrl: string }) {
  return <Detail crop={<Crop imageUrl={imageUrl} xyxy={candidate.xyxy} width={analysis.image.width} height={analysis.image.height} />}
    title={<><strong>Ứng viên #{candidate.pred_id} · {candidate.class_name}</strong>{candidate.targeted_flag && <Badge tone="purple">được đánh dấu khi Chỉnh sửa có trọng tâm</Badge>}</>}
    foot={<p className="v5-footnote">Ứng viên là detection có confidence dưới ngưỡng pre-label nên không được đưa vào nhãn. Head B1 ước lượng xác suất đây là một vật thật bị bỏ sót.</p>}>
    <Item label="Xác suất bị sót" value={percent(candidate.p_missing, 1)} />
    <Item label="Confidence YOLO26s" value={number(candidate.confidence)} />
    <Item label="Kích thước" value={sizeLabel[candidate.size_bucket] ?? candidate.size_bucket} />
  </Detail>
}

function Table({ head, children, empty }: { head: string[]; children: ReactNode; empty?: string }) {
  return <div className="v5-table-wrap v5-scroll"><table className="v5-table">
    <thead><tr>{head.map(cell => <th key={cell}>{cell}</th>)}</tr></thead><tbody>{children}</tbody>
  </table>{empty && <p className="v5-footnote">{empty}</p>}</div>
}

export function Inspector({ analysis, imageUrl, selection, onSelect, tab, setTab }: {
  analysis: Analysis; imageUrl: string; selection: Selection; onSelect: Select; tab: InspectorTab; setTab: (tab: InspectorTab) => void
}) {
  const { missing } = analysis
  const [className, setClassName] = useState('')
  const [onlyWarnings, setOnlyWarnings] = useState(false)
  const classes = useMemo(() => [...new Set(analysis.boxes.map(box => box.class_name))].sort(), [analysis.boxes])
  const boxes = analysis.boxes.filter(box => (!className || box.class_name === className) && (!onlyWarnings || box.suggested_action !== 'keep'))
  const warnings = analysis.boxes.filter(box => box.suggested_action !== 'keep').length
  const selectedBox = selection?.kind === 'box' ? analysis.boxes.find(box => box.pred_id === selection.id) : undefined
  const selectedRegion = selection?.kind === 'region' ? missing.regions.find(region => region.region_key === selection.id) : undefined
  const selectedCandidate = selection?.kind === 'candidate' ? missing.candidates.find(item => item.pred_id === selection.id) : undefined
  const row = (kind: NonNullable<Selection>['kind'], id: number) => ({
    className: 'v5-clickable' + (selection?.kind === kind && selection.id === id ? ' selected' : ''),
    onClick: () => onSelect({ kind, id }, true), tabIndex: 0,
    onKeyDown: (event: React.KeyboardEvent) => { if (event.key === 'Enter') onSelect({ kind, id }, true) },
  })
  const tabs: [InspectorTab, string, number][] = [
    ['boxes', 'Box đã phát hiện', analysis.boxes.length], ['regions', 'Vùng cần kiểm tra', missing.regions.length],
    ['candidates', 'Ứng viên nghi bị sót', missing.candidates.length],
  ]
  return <section className="v5-card v5-inspector">
    <div className="v5-tabs" role="tablist" aria-label="Chi tiết đối tượng">
      {tabs.map(([key, label, count]) => <button key={key} type="button" role="tab" aria-selected={tab === key} onClick={() => setTab(key)}>{label} <span className="v5-count">{count}</span></button>)}
    </div>
    {tab === 'boxes' && <>
      <div className="v5-filters">
        <select value={className} onChange={event => setClassName(event.target.value)} aria-label="Lọc theo lớp"><option value="">Mọi lớp</option>{classes.map(name => <option key={name}>{name}</option>)}</select>
        <label className="v5-check"><input type="checkbox" checked={onlyWarnings} onChange={event => setOnlyWarnings(event.target.checked)} /> Chỉ box có cảnh báo ({warnings})</label>
      </div>
      {selectedBox && <BoxDetail box={selectedBox} analysis={analysis} imageUrl={imageUrl} />}
      <Table head={['#', 'Lớp', 'Confidence', 'Có thể thừa', 'Chỉnh khung', 'Sai lớp', 'Gợi ý']} empty={boxes.length ? undefined : 'Không có box nào khớp bộ lọc.'}>
        {boxes.map(box => <tr key={box.pred_id} {...row('box', box.pred_id)}>
          <td>{box.pred_id}</td><td>{box.class_name}</td><td>{number(box.confidence)}</td><td>{percent(box.p_delete)}</td>
          <td>{percent(box.p_resize_given_keep)}</td><td>{percent(box.p_relabel_given_keep)}</td>
          <td><span className="v5-dot" style={{ background: actionColour[box.suggested_action] }} />{actionLabel[box.suggested_action]}</td>
        </tr>)}
      </Table>
      <p className="v5-footnote">Các xác suất là ước lượng cho từng loại lỗi riêng, không cộng lại thành 100%. Click một dòng để phóng tới box trên ảnh.</p>
    </>}
    {tab === 'regions' && <>
      <div className="v5-operations">
        <div><small>Vật bị sót kỳ vọng (B1)</small><b className="tabular">{number(missing.expected_add_b1, 1)}</b></div>
        <div><small>Vật bị sót kỳ vọng (B2)</small><b className="tabular">{number(missing.expected_add_b2_region_share, 1)}</b></div>
        <div><small>Tổng</small><b className="tabular">{number(analysis.expected_operations.add, 1)}</b></div>
      </div>
      {selectedRegion && <RegionDetail region={selectedRegion} analysis={analysis} imageUrl={imageUrl} />}
      <Table head={['Ưu tiên', 'Số vật kỳ vọng', 'Diện tích ảnh', 'Đánh dấu']} empty={missing.regions.length ? undefined : 'Không có vùng nào cần kiểm tra.'}>
        {missing.regions.map(region => <tr key={region.region_key} {...row('region', region.region_key)}>
          <td>#{region.priority}</td><td>{number(region.expected_objects)}</td><td>{percent(region.area_fraction, 1)}</td><td>{region.targeted_flag ? '●' : ''}</td>
        </tr>)}
      </Table>
      <p className="v5-footnote">Vùng từ head B2: số vật bị sót <b>kỳ vọng</b> trong vùng, không phải xác suất. Trên ảnh, mặc định chỉ hiện các vùng ưu tiên cao nhất; đây chỉ là bộ lọc hiển thị.</p>
    </>}
    {tab === 'candidates' && <>
      {selectedCandidate && <CandidateDetail candidate={selectedCandidate} analysis={analysis} imageUrl={imageUrl} />}
      <Table head={['#', 'Lớp', 'Confidence', 'Xác suất bị sót', 'Đánh dấu']} empty={missing.candidates.length ? undefined : 'Không có ứng viên nào (không có detection dưới ngưỡng pre-label).'}>
        {missing.candidates.map(candidate => <tr key={candidate.pred_id} {...row('candidate', candidate.pred_id)}>
          <td>{candidate.pred_id}</td><td>{candidate.class_name}</td><td>{number(candidate.confidence)}</td><td>{percent(candidate.p_missing, 1)}</td><td>{candidate.targeted_flag ? '●' : ''}</td>
        </tr>)}
      </Table>
      <p className="v5-footnote">Ứng viên từ head B1: detection dưới ngưỡng pre-label, kèm xác suất là vật thật bị bỏ sót.</p>
    </>}
  </section>
}

export function tabOf(selection: Selection): InspectorTab | null {
  if (!selection) return null
  return selection.kind === 'region' ? 'regions' : selection.kind === 'candidate' ? 'candidates' : selection.kind === 'box' ? 'boxes' : null
}
