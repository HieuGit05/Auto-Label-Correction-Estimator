import { Maximize2, Minimize2, Minus, Plus, Scan } from 'lucide-react'
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import type { Analysis, BoxEstimate, Xyxy } from './types'
import { fixed, percent } from './format'

export type Selection = { kind: 'box' | 'region' | 'candidate' | 'truth'; id: number } | null
export type ErrorKind = 'delete' | 'resize' | 'relabel' | 'missing'
export type Overlays = { boxes: boolean; regions: 'plan' | 'all' | 'none'; candidates: boolean; heatmap: boolean; truth: boolean; labels: boolean; focus: ErrorKind | null }
export const defaultOverlays: Overlays = { boxes: true, regions: 'plan', candidates: false, heatmap: false, truth: true, labels: false, focus: null }

type View = { scale: number; x: number; y: number }
const MAX_SCALE = 12
const truthKind: Record<string, string> = { correct: 'đúng', delete: 'thừa', duplicate: 'trùng', resize: 'lệch khung', relabel: 'sai lớp', resize_and_relabel: 'lệch và sai lớp' }

export const errorTone: Record<ErrorKind, string> = { delete: 'var(--err-delete)', resize: 'var(--err-resize)', relabel: 'var(--err-relabel)', missing: 'var(--signal)' }
export const errorName: Record<ErrorKind, string> = { delete: 'Box thừa', resize: 'Lệch khung', relabel: 'Sai lớp', missing: 'Vật bị sót' }
/** The most likely error of a pre-label (model probabilities; display only). */
export function dominantError(box: BoxEstimate): Exclude<ErrorKind, 'missing'> {
  const events = { delete: box.expected_events.delete ?? 0, resize: box.expected_events.resize ?? 0, relabel: box.expected_events.relabel ?? 0 }
  return (Object.keys(events) as (keyof typeof events)[]).reduce((best, kind) => events[kind] > events[best] ? kind : best, 'delete')
}
/** Severity-weighted expected error of a box mapped to 0–1 for stroke strength (0.25 ≈ a box very likely wrong). */
export const boxStrength = (box: BoxEstimate) => Math.min(1, Math.max(0, (box.expected_severity ?? 0) / 0.25))

function Heatmap({ analysis }: { analysis: Analysis }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const { heatmap } = analysis.missing
  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    const maximum = Math.max(1e-9, ...heatmap.values.flat())
    const image = context.createImageData(heatmap.columns, heatmap.rows)
    heatmap.values.forEach((row, r) => row.forEach((value, c) => {
      const intensity = Math.sqrt(value / maximum)
      image.data.set([40, 200, 230, Math.round(intensity * 190)], (r * heatmap.columns + c) * 4)
    }))
    context.putImageData(image, 0, 0)
  }, [heatmap])
  return <canvas ref={canvas} width={heatmap.columns} height={heatmap.rows} className="st-heatmap" aria-hidden="true" />
}

/**
 * Image with AI overlays. Wheel / pinch zooms around the pointer (non-passive listener, so the
 * page never scrolls), drag pans inside bounds, double-click zooms in or back to fit, keys
 * + − 0 F and arrows work when the image has focus. Overlay coordinates are image pixels.
 */
export function ImageViewer({ analysis, imageUrl, overlays, planRegions, selection, onSelect, hovered, onHover, focusRequest = 0, toolbar }: {
  analysis: Analysis; imageUrl: string; overlays: Overlays; planRegions: number[]
  selection: Selection; onSelect: (selection: Selection) => void
  hovered?: Selection; onHover?: (selection: Selection) => void
  focusRequest?: number; toolbar?: ReactNode
}) {
  const wrapper = useRef<HTMLDivElement>(null)
  const viewport = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  const [view, setView] = useState<View>({ scale: 1, x: 0, y: 0 })
  const [animated, setAnimated] = useState(false)
  const [fullscreen, setFullscreen] = useState(false)
  const [loaded, setLoaded] = useState(false)
  const drag = useRef<{ startX: number; startY: number; x: number; y: number; moved: boolean } | null>(null)
  const moved = useRef(false)
  const { width: W, height: H } = analysis.image

  useLayoutEffect(() => {
    const element = viewport.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => setSize({ width: entry.contentRect.width, height: entry.contentRect.height }))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  const fit = size.width && size.height ? Math.min(size.width / W, size.height / H) : 0
  const offset = { x: (size.width - W * fit) / 2, y: (size.height - H * fit) / 2 }

  const clamp = useCallback((next: View): View => {
    const scale = Math.min(MAX_SCALE, Math.max(1, next.scale))
    const contentWidth = W * fit * scale, contentHeight = H * fit * scale
    const bound = (value: number, content: number, room: number, origin: number) =>
      content <= room ? (room - content) / 2 - origin : Math.min(-origin, Math.max(room - content - origin, value))
    return { scale, x: bound(next.x, contentWidth, size.width, offset.x), y: bound(next.y, contentHeight, size.height, offset.y) }
  }, [W, H, fit, size.width, size.height, offset.x, offset.y])

  const zoomAt = useCallback((pointX: number, pointY: number, factor: number, smooth = false) => {
    setAnimated(smooth)
    setView(old => {
      const scale = Math.min(MAX_SCALE, Math.max(1, old.scale * factor))
      const imageX = (pointX - offset.x - old.x) / (fit * old.scale)
      const imageY = (pointY - offset.y - old.y) / (fit * old.scale)
      return clamp({ scale, x: pointX - offset.x - imageX * fit * scale, y: pointY - offset.y - imageY * fit * scale })
    })
  }, [clamp, fit, offset.x, offset.y])
  const reset = useCallback(() => { setAnimated(true); setView({ scale: 1, x: 0, y: 0 }) }, [])
  useEffect(() => { setView({ scale: 1, x: 0, y: 0 }); setLoaded(false) }, [analysis.image_id])
  useEffect(() => { setView(old => clamp(old)) }, [size.width, size.height]) // eslint-disable-line react-hooks/exhaustive-deps

  // Native, non-passive wheel listener: React's onWheel is passive and cannot stop page scroll.
  useEffect(() => {
    const element = viewport.current
    if (!element) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      const rect = element.getBoundingClientRect()
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? rect.height : 1
      const speed = event.ctrlKey ? 0.01 : 0.0016 // ctrl + wheel = trackpad pinch
      zoomAt(event.clientX - rect.left, event.clientY - rect.top, Math.exp(-event.deltaY * unit * speed))
    }
    element.addEventListener('wheel', onWheel, { passive: false })
    return () => element.removeEventListener('wheel', onWheel)
  }, [zoomAt])

  useEffect(() => {
    const onChange = () => setFullscreen(document.fullscreenElement === wrapper.current)
    document.addEventListener('fullscreenchange', onChange)
    return () => document.removeEventListener('fullscreenchange', onChange)
  }, [])
  const toggleFullscreen = () => {
    if (document.fullscreenElement) void document.exitFullscreen()
    else void wrapper.current?.requestFullscreen?.()
  }

  const focusOn = useCallback((xyxy: Xyxy) => {
    const [x1, y1, x2, y2] = xyxy
    const scale = Math.min(6, Math.max(1.6, 0.42 * Math.min(W / Math.max(8, x2 - x1), H / Math.max(8, y2 - y1))))
    setAnimated(true)
    setView(clamp({ scale, x: size.width / 2 - offset.x - ((x1 + x2) / 2) * fit * scale, y: size.height / 2 - offset.y - ((y1 + y2) / 2) * fit * scale }))
  }, [W, H, clamp, fit, offset.x, offset.y, size.width, size.height])
  const itemBox = (item: Selection): Xyxy | undefined => {
    if (!item) return undefined
    if (item.kind === 'box') return analysis.boxes.find(b => b.pred_id === item.id)?.xyxy
    if (item.kind === 'region') return analysis.missing.regions.find(r => r.region_key === item.id)?.xyxy
    if (item.kind === 'candidate') return analysis.missing.candidates.find(c => c.pred_id === item.id)?.xyxy
    return analysis.evaluation?.ground_truth_boxes.find(b => b.box_index === item.id)?.xyxy
  }
  useEffect(() => {
    const box = itemBox(selection)
    if (focusRequest && box) focusOn(box)
  }, [focusRequest]) // eslint-disable-line react-hooks/exhaustive-deps

  const onPointerDown = (event: React.PointerEvent) => {
    if (event.button !== 0) return
    drag.current = { startX: event.clientX, startY: event.clientY, x: view.x, y: view.y, moved: false }
    moved.current = false
  }
  const onPointerMove = (event: React.PointerEvent) => {
    const state = drag.current
    if (!state || view.scale <= 1) return
    const dx = event.clientX - state.startX, dy = event.clientY - state.startY
    if (!state.moved && Math.hypot(dx, dy) > 4) {
      state.moved = moved.current = true
      viewport.current?.setPointerCapture(event.pointerId)
    }
    if (state.moved) { setAnimated(false); setView(old => clamp({ ...old, x: state.x + dx, y: state.y + dy })) }
  }
  const endDrag = (event: React.PointerEvent) => {
    if (viewport.current?.hasPointerCapture(event.pointerId)) viewport.current.releasePointerCapture(event.pointerId)
    drag.current = null
  }
  const choose = (item: Selection) => { if (!moved.current) onSelect(item) }
  const onDoubleClick = (event: React.MouseEvent) => {
    const rect = viewport.current!.getBoundingClientRect()
    if (view.scale > 1.8) reset()
    else zoomAt(event.clientX - rect.left, event.clientY - rect.top, 2.5, true)
  }
  const onKeyDown = (event: React.KeyboardEvent) => {
    const centre = [size.width / 2, size.height / 2] as const
    const pan = (dx: number, dy: number) => { setAnimated(true); setView(old => clamp({ ...old, x: old.x + dx, y: old.y + dy })) }
    const actions: Record<string, () => void> = {
      '+': () => zoomAt(...centre, 1.3, true), '=': () => zoomAt(...centre, 1.3, true), '-': () => zoomAt(...centre, 1 / 1.3, true),
      '0': reset, f: toggleFullscreen, F: toggleFullscreen, Escape: () => onSelect(null),
      ArrowLeft: () => pan(80, 0), ArrowRight: () => pan(-80, 0), ArrowUp: () => pan(0, 80), ArrowDown: () => pan(0, -80),
    }
    const action = actions[event.key]
    if (action) { event.preventDefault(); action() }
  }

  const unit = fit * view.scale || 1 // screen pixels per image pixel
  const hoverBox = hovered?.kind === 'box' && !drag.current?.moved ? analysis.boxes.find(box => box.pred_id === hovered.id) : undefined
  const label = 12.5 / unit
  const planOrder = new Map(planRegions.map((key, index) => [key, index + 1]))
  const regionMode = overlays.focus === 'missing' ? 'all' : overlays.focus ? 'none' : overlays.regions
  const regions = regionMode === 'none' ? [] : analysis.missing.regions.filter(r => regionMode === 'all' || planOrder.has(r.region_key) || (selection?.kind === 'region' && selection.id === r.region_key))
  const is = (kind: NonNullable<Selection>['kind'], id: number, item?: Selection) => item?.kind === kind && item.id === id
  const truth = overlays.truth ? analysis.evaluation?.ground_truth_boxes ?? [] : []
  const transform = `translate(${offset.x + view.x}px, ${offset.y + view.y}px) scale(${unit})`
  const visible = view.scale > 1.05 ? {
    x: Math.max(0, (-offset.x - view.x) / unit), y: Math.max(0, (-offset.y - view.y) / unit),
    width: Math.min(W, size.width / unit), height: Math.min(H, size.height / unit),
  } : null

  return <div ref={wrapper} className={'st-viewer' + (fullscreen ? ' is-fullscreen' : '')}>
    <div ref={viewport} className={'st-viewport' + (view.scale > 1 ? ' can-pan' : '') + (drag.current?.moved ? ' is-dragging' : '')} tabIndex={0}
      role="application" aria-label={`Ảnh ${analysis.image_id}. Lăn chuột để phóng to, kéo để di chuyển, phím 0 để xem toàn ảnh.`}
      onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={endDrag} onPointerCancel={endDrag}
      onDoubleClick={onDoubleClick} onKeyDown={onKeyDown}>
      {fit > 0 && <div className={'st-stage' + (animated ? ' is-animated' : '') + (loaded ? ' is-loaded' : '')} style={{ width: W, height: H, transform }}
        onTransitionEnd={() => setAnimated(false)}>
        <img src={imageUrl} alt="" width={W} height={H} draggable={false} onLoad={() => setLoaded(true)} />
        {overlays.heatmap && <Heatmap analysis={analysis} />}
        <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} className="st-overlay">
          {regions.map((region, index) => {
            const [x1, y1, x2, y2] = region.xyxy
            const order = planOrder.get(region.region_key)
            const active = is('region', region.region_key, selection) || is('region', region.region_key, hovered)
            return <g key={'r' + region.region_key} className={'st-shape st-region' + (order ? ' is-plan' : '') + (active ? ' is-active' : '')} style={{ ['--i' as string]: index }}
              onClick={() => choose({ kind: 'region', id: region.region_key })}
              onPointerEnter={() => onHover?.({ kind: 'region', id: region.region_key })} onPointerLeave={() => onHover?.(null)}>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} vectorEffect="non-scaling-stroke" />
              {order && <g transform={`translate(${x1} ${y1}) scale(${1 / unit})`}>
                <circle cx="15" cy="15" r="11" /><text x="15" y="19.5" textAnchor="middle">{order}</text>
              </g>}
            </g>
          })}
          {(overlays.candidates || overlays.focus === 'missing') && analysis.missing.candidates.map(candidate => {
            const [x1, y1, x2, y2] = candidate.xyxy
            return <rect key={'c' + candidate.pred_id} x={x1} y={y1} width={x2 - x1} height={y2 - y1} vectorEffect="non-scaling-stroke"
              className={'st-shape st-candidate' + (is('candidate', candidate.pred_id, selection) ? ' is-active' : '')}
              onClick={() => choose({ kind: 'candidate', id: candidate.pred_id })} />
          })}
          {truth.map(box => {
            const [x1, y1, x2, y2] = box.xyxy
            return <rect key={'t' + box.box_index} x={x1} y={y1} width={x2 - x1} height={y2 - y1} vectorEffect="non-scaling-stroke"
              className={'st-shape st-truth' + (box.missed_by_prelabels ? ' is-missed' : '') + (is('truth', box.box_index, selection) ? ' is-active' : '')}
              onClick={() => choose({ kind: 'truth', id: box.box_index })} />
          })}
          {overlays.boxes && [...analysis.boxes].sort((a, b) => (a.expected_severity ?? 0) - (b.expected_severity ?? 0)).map(box => {
            const [x1, y1, x2, y2] = box.xyxy
            const active = is('box', box.pred_id, selection), near = is('box', box.pred_id, hovered)
            const kind = dominantError(box), strength = boxStrength(box)
            const dimmed = overlays.focus !== null && (overlays.focus === 'missing' || overlays.focus !== kind)
            return <g key={'b' + box.pred_id} className={'st-shape st-box' + (dimmed ? ' is-dimmed' : '') + (active ? ' is-active' : '') + (near ? ' is-hovered' : '')}
              style={{ ['--tone' as string]: strength < 0.12 ? 'var(--err-ok)' : errorTone[kind], ['--strength' as string]: 0.3 + 0.7 * strength, ['--weight' as string]: 1 + 1.8 * strength }}
              onClick={() => choose({ kind: 'box', id: box.pred_id })}
              onPointerEnter={() => onHover?.({ kind: 'box', id: box.pred_id })} onPointerLeave={() => onHover?.(null)}>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} vectorEffect="non-scaling-stroke" />
              {(overlays.labels || active) && <text x={x1} y={y1 - 3 / unit} fontSize={label}>{box.class_name}</text>}
            </g>
          })}
        </svg>
      </div>}
      {!loaded && <div className="st-scan" aria-hidden="true" />}
    </div>
    {toolbar}
    {hoverBox && (() => {
      const [x1, y1, x2] = hoverBox.xyxy
      const left = offset.x + view.x + x2 * unit + 10, top = Math.max(8, offset.y + view.y + y1 * unit)
      const flip = left + 220 > size.width
      const truth = analysis.evaluation?.boxes.find(item => item.pred_id === hoverBox.pred_id)
      return <div className="st-hover-card" style={{ left: flip ? offset.x + view.x + x1 * unit - 230 : left, top }}>
        <b>{hoverBox.class_name}</b> <span style={{ color: '#a7a9af' }}>tin cậy {percent(hoverBox.confidence, 0)}</span>
        <dl>
          <dt>Box thừa</dt><dd>{percent(hoverBox.expected_events.delete, 0)}</dd>
          <dt>Lệch khung</dt><dd>{percent(hoverBox.expected_events.resize, 0)}</dd>
          <dt>Sai lớp</dt><dd>{percent(hoverBox.expected_events.relabel, 0)}</dd>
          <dt>IoU dự đoán</dt><dd>{fixed(hoverBox.predicted_iou, 2)}</dd>
          {truth && <><dt style={{ color: 'var(--truth)' }}>Nhãn chuẩn</dt><dd style={{ color: 'var(--truth)' }}>{truthKind[truth.true_kind] ?? truth.true_kind}</dd></>}
        </dl>
      </div>
    })()}
    <div className="st-zoom" role="group" aria-label="Thu phóng">
      <button type="button" onClick={() => zoomAt(size.width / 2, size.height / 2, 1 / 1.4, true)} aria-label="Thu nhỏ" disabled={view.scale <= 1}><Minus size={16} /></button>
      <button type="button" className="st-zoom-value st-tabular" onClick={reset} title="Xem toàn ảnh (phím 0)">{Math.round(view.scale * 100)}%</button>
      <button type="button" onClick={() => zoomAt(size.width / 2, size.height / 2, 1.4, true)} aria-label="Phóng to" disabled={view.scale >= MAX_SCALE}><Plus size={16} /></button>
      <button type="button" onClick={reset} aria-label="Xem toàn ảnh" title="Xem toàn ảnh"><Scan size={16} /></button>
      <button type="button" onClick={toggleFullscreen} aria-label={fullscreen ? 'Thoát toàn màn hình' : 'Toàn màn hình'} title="Toàn màn hình (phím F)">{fullscreen ? <Minimize2 size={16} /> : <Maximize2 size={16} />}</button>
    </div>
    {visible && <div className="st-minimap" aria-hidden="true" style={{ aspectRatio: `${W} / ${H}` }}>
      <img src={imageUrl} alt="" draggable={false} />
      <i style={{ left: `${(visible.x / W) * 100}%`, top: `${(visible.y / H) * 100}%`, width: `${(visible.width / W) * 100}%`, height: `${(visible.height / H) * 100}%` }} />
    </div>}
  </div>
}
