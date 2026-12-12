import { Maximize2, Minus, Plus, RotateCcw } from 'lucide-react'
import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { Button } from '../components/ui'
import { actionColour, actionLabel, number } from './format'
import type { Analysis, SuggestedAction } from './types'
import { useV5, type Layers } from './workspace'

export type Selection = { kind: 'box' | 'candidate' | 'region' | 'ground_truth'; id: number } | null

const layerNames: [keyof Layers, string][] = [
  ['prelabels', 'Pre-labels'], ['errors', 'Error overlay'], ['missing', 'Missing candidates'],
  ['heatmap', 'Heatmap'], ['groundTruth', 'GT'], ['labels', 'Label'], ['confidence', 'Confidence'], ['flags', 'Flag'],
]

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
      image.data.set([196, 112, 255, Math.round(intensity * 190)], offset)
    }))
    context.putImageData(image, 0, 0)
  }, [heatmap])
  return <canvas ref={canvas} width={heatmap.columns} height={heatmap.rows} className="v5-heatmap" aria-label={heatmap.quantity} />
}

export function AnnotationViewer({ analysis, imageUrl, selection, onSelect, evaluation, compact = false }: {
  analysis: Analysis; imageUrl: string; selection: Selection; onSelect: (selection: Selection) => void
  evaluation: boolean; compact?: boolean
}) {
  const { layers, setLayers } = useV5()
  const frame = useRef<HTMLDivElement>(null)
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 })
  const drag = useRef<{ x: number; y: number; startX: number; startY: number; moved: boolean } | null>(null)
  const { width, height } = analysis.image
  const stroke = Math.max(2, width / 520)
  const fontSize = Math.max(12, width / 85)
  useEffect(() => setView({ scale: 1, x: 0, y: 0 }), [analysis.image_id])
  const zoom = (factor: number) => setView(old => ({ ...old, scale: Math.min(8, Math.max(1, old.scale * factor)) }))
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
  const colourOf = (action: SuggestedAction) => layers.errors ? actionColour[action] : 'var(--blue)'
  return <div className={'v5-viewer' + (compact ? ' compact' : '')}>
    {!compact && <div className="v5-viewer-toolbar">
      <div className="v5-layer-toggles" role="group" aria-label="Lớp hiển thị">
        {layerNames.filter(([key]) => key !== 'groundTruth' || evaluation).map(([key, label]) =>
          <button key={key} type="button" aria-pressed={layers[key]} onClick={() => toggle(key)}>{label}</button>)}
      </div>
      <div className="v5-zoom">
        <Button size="icon" variant="ghost" aria-label="Thu nhỏ" onClick={() => zoom(1 / 1.25)}><Minus size={15} /></Button>
        <span className="tabular">{Math.round(view.scale * 100)}%</span>
        <Button size="icon" variant="ghost" aria-label="Phóng to" onClick={() => zoom(1.25)}><Plus size={15} /></Button>
        <Button size="icon" variant="ghost" aria-label="Đặt lại" onClick={() => setView({ scale: 1, x: 0, y: 0 })}><RotateCcw size={15} /></Button>
        <Button size="icon" variant="ghost" aria-label="Toàn màn hình" onClick={() => { void frame.current?.requestFullscreen?.() }}><Maximize2 size={15} /></Button>
      </div>
    </div>}
    <div ref={frame} className="v5-canvas" onWheel={onWheel} onPointerDown={onPointerDown} onPointerMove={onPointerMove}
      onPointerUp={() => { setTimeout(() => { drag.current = null }) }} onPointerLeave={() => { drag.current = null }}
      style={{ aspectRatio: `${width} / ${height}`, cursor: view.scale > 1 ? 'grab' : 'default' }}>
      <div className="v5-stage" style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }}>
        <img src={imageUrl} alt={`Ảnh ${analysis.image_id}`} draggable={false} />
        {layers.heatmap && <Heatmap analysis={analysis} />}
        <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" className="v5-overlay">
          {layers.missing && analysis.missing.regions.map(region => {
            const [x1, y1, x2, y2] = region.xyxy
            const selected = selection?.kind === 'region' && selection.id === region.region_key
            return <g key={'r' + region.region_key} className="v5-clickable" onClick={() => choose({ kind: 'region', id: region.region_key })}>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} style={{ fill: "color-mix(in srgb, var(--purple) 10%, transparent)", stroke: actionColour.missing }}
                strokeWidth={selected ? stroke * 2 : stroke} strokeDasharray={`${stroke * 4} ${stroke * 3}`} />
              {layers.labels && <text x={x1 + 4} y={y2 - 6} fontSize={fontSize * .9} style={{ fill: actionColour.missing }} className="v5-svg-label">#{region.priority} · {number(region.expected_objects)}</text>}
            </g>
          })}
          {layers.missing && analysis.missing.candidates.map(candidate => {
            const [x1, y1, x2, y2] = candidate.xyxy
            const selected = selection?.kind === 'candidate' && selection.id === candidate.pred_id
            return <rect key={'c' + candidate.pred_id} x={x1} y={y1} width={x2 - x1} height={y2 - y1} style={{ fill: "none", stroke: actionColour.missing }}
              strokeWidth={selected ? stroke * 2 : stroke} strokeDasharray={`${stroke} ${stroke * 2}`} className="v5-clickable"
              onClick={() => choose({ kind: 'candidate', id: candidate.pred_id })} />
          })}
          {groundTruth.map(box => {
            const [x1, y1, x2, y2] = box.xyxy
            return <rect key={'g' + box.box_index} x={x1} y={y1} width={x2 - x1} height={y2 - y1} style={{ fill: "none", stroke: "var(--text)" }}
              strokeOpacity={.85} strokeWidth={stroke * (box.missed_by_prelabels ? 1.4 : .8)} strokeDasharray={box.missed_by_prelabels ? `${stroke * 3} ${stroke * 2}` : undefined}
              className="v5-clickable" onClick={() => choose({ kind: 'ground_truth', id: box.box_index })} />
          })}
          {layers.prelabels && analysis.boxes.map(box => {
            const [x1, y1, x2, y2] = box.xyxy
            const colour = colourOf(box.suggested_action)
            const selected = selection?.kind === 'box' && selection.id === box.pred_id
            const caption = [layers.labels && box.class_name, layers.confidence && box.confidence != null && box.confidence.toFixed(2),
              layers.flags && layers.errors && box.suggested_action !== 'keep' && actionLabel[box.suggested_action]].filter(Boolean).join(' · ')
            return <g key={'b' + box.pred_id} className="v5-clickable" onClick={() => choose({ kind: 'box', id: box.pred_id })}>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} style={{ fill: selected ? 'color-mix(in srgb, ' + colour + ' 18%, transparent)' : 'transparent', stroke: colour }} strokeWidth={selected ? stroke * 2.2 : stroke} />
              {caption && <text x={x1 + 2} y={Math.max(fontSize, y1 - 4)} fontSize={fontSize} style={{ fill: colour }} className="v5-svg-label">{caption}</text>}
            </g>
          })}
        </svg>
      </div>
    </div>
    {!compact && <div className="v5-legend">
      {(['keep', 'check_resize', 'check_delete', 'check_relabel'] as SuggestedAction[]).map(action =>
        <span key={action}><i style={{ background: actionColour[action] }} />{action === 'check_delete' ? 'Delete / Duplicate' : actionLabel[action]}</span>)}
      <span><i style={{ background: actionColour.missing }} />Missing region / candidate</span>
      {evaluation && <span><i className="outline" />GT (nét đứt = vật bị sót)</span>}
      <em>Màu là lỗi <b>ước lượng</b> (ngưỡng hiển thị {analysis.visualization?.suggested_action_threshold ?? 0.5}), không phải lỗi đã xác nhận.</em>
    </div>}
  </div>
}
