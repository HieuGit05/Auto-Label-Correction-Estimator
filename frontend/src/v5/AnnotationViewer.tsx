import { Maximize2, Minus, Plus, RotateCcw } from 'lucide-react'
import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { Button } from '../components/ui'
import { actionColour, actionLabel, number, percent } from './format'
import type { Analysis, Region, SuggestedAction, Xyxy } from './types'
import { useV5, type Layers } from './workspace'

export type Selection = { kind: 'box' | 'candidate' | 'region' | 'ground_truth'; id: number } | null

// Primary layers (each with its own toggle) and secondary text options.
const mainLayers: [keyof Layers, string, string][] = [
  ['prelabels', 'Pre-label', 'Box do YOLO26s dự đoán (trên ngưỡng pre-label).'],
  ['errors', 'Cảnh báo lỗi', 'Tô màu box có xác suất lỗi ước lượng từ ngưỡng hiển thị trở lên.'],
  ['regions', 'Vùng cần kiểm tra', 'Vùng có thể còn vật bị sót, từ head B2 (bản đồ nhiệt).'],
  ['candidates', 'Ứng viên nghi bị sót', 'Detection dưới ngưỡng pre-label được head B1 chấm điểm.'],
  ['heatmap', 'Bản đồ nhiệt', 'Số vật bị sót kỳ vọng trên từng ô lưới của head B2.'],
]
const textLayers: [keyof Layers, string][] = [['labels', 'Tên lớp'], ['confidence', 'Confidence']]

/** Regions drawn on the image: the highest-priority ones (display filter only) plus the selected one. */
export function visibleRegions(regions: Region[], limit: number, showAll: boolean, selected: number | null) {
  if (showAll) return regions
  return regions.filter(region => region.priority <= limit || region.region_key === selected)
}

function Heatmap({ analysis }: { analysis: Analysis }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const { heatmap } = analysis.missing
  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    const maximum = Math.max(1e-9, ...heatmap.values.flat())
    const image = context.createImageData(heatmap.columns, heatmap.rows)
    heatmap.values.forEach((row, rowIndex) => row.forEach((value, columnIndex) => {
      const offset = (rowIndex * heatmap.columns + columnIndex) * 4
      const intensity = Math.sqrt(value / maximum)
      image.data.set([170, 60, 255, Math.round(intensity * 200)], offset)
    }))
    context.putImageData(image, 0, 0)
  }, [heatmap])
  return <canvas ref={canvas} width={heatmap.columns} height={heatmap.rows} className="v5-heatmap" aria-label="Bản đồ nhiệt số vật bị sót kỳ vọng" />
}

function itemBox(analysis: Analysis, selection: Selection): Xyxy | undefined {
  if (!selection) return undefined
  if (selection.kind === 'box') return analysis.boxes.find(box => box.pred_id === selection.id)?.xyxy
  if (selection.kind === 'candidate') return analysis.missing.candidates.find(item => item.pred_id === selection.id)?.xyxy
  if (selection.kind === 'region') return analysis.missing.regions.find(item => item.region_key === selection.id)?.xyxy
  return analysis.evaluation?.ground_truth_boxes.find(item => item.box_index === selection.id)?.xyxy
}

export function AnnotationViewer({ analysis, imageUrl, selection, onSelect, evaluation, focusRequest = 0, compact = false }: {
  analysis: Analysis; imageUrl: string; selection: Selection; onSelect: (selection: Selection) => void
  evaluation: boolean; focusRequest?: number; compact?: boolean
}) {
  const { layers, setLayers, regionLimit } = useV5()
  const frame = useRef<HTMLDivElement>(null)
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 })
  const drag = useRef<{ x: number; y: number; startX: number; startY: number; moved: boolean } | null>(null)
  const { width, height } = analysis.image
  const stroke = Math.max(1.6, width / 640)
  const fontSize = Math.max(12, width / 85)
  useEffect(() => setView({ scale: 1, x: 0, y: 0 }), [analysis.image_id])
  // Focus the item chosen in the inspector: zoom so that it fills about half of the view, centred.
  useEffect(() => {
    const box = itemBox(analysis, selection)
    const element = frame.current
    if (!focusRequest || !box || !element) return
    const [x1, y1, x2, y2] = box
    const scale = Math.min(4, Math.max(1.5, 0.45 * Math.min(width / Math.max(1, x2 - x1), height / Math.max(1, y2 - y1))))
    const pixels = element.clientWidth / width
    setView({ scale, x: -((x1 + x2) / 2 - width / 2) * pixels * scale, y: -((y1 + y2) / 2 - height / 2) * pixels * scale })
  }, [focusRequest]) // eslint-disable-line react-hooks/exhaustive-deps
  const zoom = (factor: number) => setView(old => old.scale * factor <= 1 ? { scale: 1, x: 0, y: 0 } : { ...old, scale: Math.min(8, old.scale * factor) })
  const onWheel = (event: React.WheelEvent) => { if (!compact) zoom(event.deltaY < 0 ? 1.15 : 1 / 1.15) }
  const onPointerDown = (event: ReactPointerEvent) => { drag.current = { x: view.x, y: view.y, startX: event.clientX, startY: event.clientY, moved: false } }
  const onPointerMove = (event: ReactPointerEvent) => {
    const state = drag.current
    if (!state || view.scale === 1) return
    const dx = event.clientX - state.startX, dy = event.clientY - state.startY
    if (Math.abs(dx) + Math.abs(dy) > 3) state.moved = true
    setView(old => ({ ...old, x: state.x + dx, y: state.y + dy }))
  }
  const choose = (next: Selection) => { if (!drag.current?.moved) onSelect(next) }
  const groundTruth = evaluation && layers.groundTruth ? analysis.evaluation?.ground_truth_boxes ?? [] : []
  const toggle = (key: keyof Layers) => setLayers({ ...layers, [key]: !layers[key] })
  const selectedRegion = selection?.kind === 'region' ? selection.id : null
  const regions = layers.regions ? visibleRegions(analysis.missing.regions, regionLimit, layers.allRegions, selectedRegion) : []
  const candidates = layers.candidates ? analysis.missing.candidates : []
  const flagged = (action: SuggestedAction) => layers.errors && action !== 'keep'
  const isSelected = (kind: NonNullable<Selection>['kind'], id: number) => selection?.kind === kind && selection.id === id
  const hiddenRegions = analysis.missing.regions.length - regionLimit
  return <div className={'v5-viewer' + (compact ? ' compact' : '')}>
    {!compact && <div className="v5-viewer-toolbar">
      <div className="v5-layer-toggles" role="group" aria-label="Lớp hiển thị">
        {mainLayers.map(([key, label, hint]) => <button key={key} type="button" title={hint} aria-pressed={layers[key]} onClick={() => toggle(key)}>{label}</button>)}
        {layers.regions && hiddenRegions > 0 && <select className="v5-region-limit" aria-label="Số vùng hiển thị"
          value={layers.allRegions ? 'all' : 'top'} onChange={event => setLayers({ ...layers, allRegions: event.target.value === 'all' })}>
          <option value="top">{regionLimit} vùng ưu tiên nhất</option><option value="all">Tất cả {analysis.missing.regions.length} vùng</option>
        </select>}
        <span className="v5-toolbar-gap" aria-hidden="true" />
        {textLayers.map(([key, label]) => <button key={key} type="button" className="secondary" aria-pressed={layers[key]} onClick={() => toggle(key)}>{label}</button>)}
        {evaluation && <button type="button" className="secondary" aria-pressed={layers.groundTruth} onClick={() => toggle('groundTruth')}>Nhãn thật (GT)</button>}
      </div>
      <div className="v5-zoom">
        <Button size="icon" variant="ghost" aria-label="Thu nhỏ" onClick={() => zoom(1 / 1.25)}><Minus size={15} /></Button>
        <span className="tabular">{Math.round(view.scale * 100)}%</span>
        <Button size="icon" variant="ghost" aria-label="Phóng to" onClick={() => zoom(1.25)}><Plus size={15} /></Button>
        <Button size="icon" variant="ghost" aria-label="Xem toàn ảnh" title="Xem toàn ảnh" onClick={() => setView({ scale: 1, x: 0, y: 0 })}><RotateCcw size={15} /></Button>
        <Button size="icon" variant="ghost" aria-label="Toàn màn hình" title="Toàn màn hình" onClick={() => { void frame.current?.requestFullscreen?.() }}><Maximize2 size={15} /></Button>
      </div>
    </div>}
    <div ref={frame} className="v5-canvas" onWheel={onWheel} onPointerDown={onPointerDown} onPointerMove={onPointerMove}
      onPointerUp={() => { setTimeout(() => { drag.current = null }) }} onPointerLeave={() => { drag.current = null }}
      style={{ aspectRatio: `${width} / ${height}`, cursor: view.scale > 1 ? 'grab' : 'default' }}>
      <div className="v5-stage" style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }}>
        <img src={imageUrl} alt={`Ảnh ${analysis.image_id}`} draggable={false} />
        {layers.heatmap && !compact && <Heatmap analysis={analysis} />}
        <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" className="v5-overlay">
          {!compact && regions.map(region => {
            const [x1, y1, x2, y2] = region.xyxy
            const selected = isSelected('region', region.region_key)
            return <g key={'r' + region.region_key} className="v5-clickable" onClick={() => choose({ kind: 'region', id: region.region_key })}>
              <title>{`Vùng cần kiểm tra #${region.priority}: khoảng ${number(region.expected_objects)} vật có thể bị sót (số kỳ vọng)`}</title>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} style={{ fill: actionColour.region, stroke: actionColour.region }}
                fillOpacity={selected ? .14 : .04} strokeOpacity={selected ? 1 : .85} strokeWidth={selected ? stroke * 1.6 : stroke} strokeDasharray={`${stroke * 4} ${stroke * 3}`} />
              <text x={x1 + 4} y={y1 + fontSize} fontSize={fontSize * .85} style={{ fill: actionColour.region }} className="v5-svg-label">#{region.priority}</text>
            </g>
          })}
          {!compact && candidates.map(candidate => {
            const [x1, y1, x2, y2] = candidate.xyxy
            const selected = isSelected('candidate', candidate.pred_id)
            return <g key={'c' + candidate.pred_id} className="v5-clickable" onClick={() => choose({ kind: 'candidate', id: candidate.pred_id })}>
              <title>{`Ứng viên nghi bị sót: ${candidate.class_name}, xác suất bị sót ${percent(candidate.p_missing)}`}</title>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} style={{ fill: 'none', stroke: actionColour.candidate }}
                strokeOpacity={selected ? 1 : .8} strokeWidth={selected ? stroke * 1.8 : stroke} strokeDasharray={`${stroke} ${stroke * 1.6}`} />
            </g>
          })}
          {groundTruth.map(box => {
            const [x1, y1, x2, y2] = box.xyxy
            return <rect key={'g' + box.box_index} x={x1} y={y1} width={x2 - x1} height={y2 - y1} style={{ fill: 'none', stroke: 'var(--text)' }}
              strokeOpacity={.85} strokeWidth={stroke * (box.missed_by_prelabels ? 1.4 : .8)} strokeDasharray={box.missed_by_prelabels ? `${stroke * 3} ${stroke * 2}` : undefined}
              className="v5-clickable" onClick={() => choose({ kind: 'ground_truth', id: box.box_index })} />
          })}
          {layers.prelabels && analysis.boxes.map(box => {
            const [x1, y1, x2, y2] = box.xyxy
            const warn = flagged(box.suggested_action)
            const colour = warn ? actionColour[box.suggested_action] : layers.errors ? actionColour.keep : 'var(--blue)'
            const selected = isSelected('box', box.pred_id)
            const caption = [(layers.labels || selected) && box.class_name, layers.confidence && box.confidence != null && number(box.confidence),
              warn && (selected || layers.labels) && actionLabel[box.suggested_action]].filter(Boolean).join(' · ')
            return <g key={'b' + box.pred_id} className="v5-clickable" onClick={() => choose({ kind: 'box', id: box.pred_id })}>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} style={{ fill: selected ? 'color-mix(in srgb, ' + colour + ' 18%, transparent)' : 'transparent', stroke: colour }}
                strokeOpacity={warn || selected ? 1 : .7} strokeWidth={selected ? stroke * 2.2 : warn ? stroke * 1.4 : stroke} />
              {caption && <text x={x1 + 2} y={Math.max(fontSize, y1 - 4)} fontSize={fontSize} style={{ fill: colour }} className="v5-svg-label">{caption}</text>}
            </g>
          })}
        </svg>
      </div>
    </div>
    {!compact && <div className="v5-legend">
      {layers.prelabels && layers.errors && <>
        <span><i style={{ background: actionColour.keep }} />Ít rủi ro</span>
        <span><i style={{ background: actionColour.check_resize }} />Cần chỉnh khung</span>
        <span><i style={{ background: actionColour.check_delete }} />Có thể thừa / trùng</span>
        <span><i style={{ background: actionColour.check_relabel }} />Có thể sai lớp</span>
      </>}
      {layers.regions && <span><i className="dashed" style={{ borderColor: actionColour.region }} />Vùng cần kiểm tra (B2){!layers.allRegions && hiddenRegions > 0 ? ` · ${regionLimit}/${analysis.missing.regions.length} vùng` : ''}</span>}
      {layers.candidates && <span><i className="dotted" style={{ borderColor: actionColour.candidate }} />Ứng viên nghi bị sót (B1)</span>}
      {evaluation && layers.groundTruth && <span><i className="outline" />Nhãn thật (nét đứt = vật bị sót)</span>}
      <em>Màu thể hiện lỗi <b>ước lượng</b>, không phải lỗi đã xác nhận.</em>
    </div>}
  </div>
}
