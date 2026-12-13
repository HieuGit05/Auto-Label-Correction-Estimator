import { forwardRef, useCallback, useEffect, useImperativeHandle, useLayoutEffect, useRef, useState, type ReactNode } from 'react'

// Zoom and pan engine of the original studio ImageViewer, laid out as in the approved workspace design:
// the image sits in a 16 px padded dark stage, overlays are SVG in image pixels.
type View = { scale: number; x: number; y: number }
export type ViewerHandle = { zoomIn: () => void; zoomOut: () => void; fit: () => void; scale: number }
const PADDING = 16
const MAX_SCALE = 8
const STEPS = [1, 1.5, 2, 3, 4, 6, 8]

export const WorkspaceViewer = forwardRef<ViewerHandle, {
  imageUrl: string; width: number; height: number; label: string
  overlay: (unit: number) => ReactNode; children?: ReactNode
  onBackground?: () => void; onScale?: (scale: number) => void; onKey?: (key: string) => boolean
}>(function WorkspaceViewer({ imageUrl, width: W, height: H, label, overlay, children, onBackground, onScale, onKey }, handle) {
  const viewport = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  const [view, setView] = useState<View>({ scale: 1, x: 0, y: 0 })
  const [animated, setAnimated] = useState(false)
  const [loaded, setLoaded] = useState(false)
  const drag = useRef<{ startX: number; startY: number; x: number; y: number; moved: boolean } | null>(null)
  const moved = useRef(false)
  const [dragging, setDragging] = useState(false)

  useLayoutEffect(() => {
    const element = viewport.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => setSize({ width: entry.contentRect.width, height: entry.contentRect.height }))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  const room = { width: Math.max(0, size.width - 2 * PADDING), height: Math.max(0, size.height - 2 * PADDING) }
  const fit = room.width && room.height ? Math.min(room.width / W, room.height / H) : 0
  const offset = { x: (size.width - W * fit) / 2, y: (size.height - H * fit) / 2 }

  const clamp = useCallback((next: View): View => {
    const scale = Math.min(MAX_SCALE, Math.max(1, next.scale))
    const contentWidth = W * fit * scale, contentHeight = H * fit * scale
    const bound = (value: number, content: number, space: number, origin: number) =>
      content <= space ? (space - content) / 2 - origin : Math.min(-origin + PADDING, Math.max(space - content - origin - PADDING, value))
    return { scale, x: bound(next.x, contentWidth, size.width, offset.x), y: bound(next.y, contentHeight, size.height, offset.y) }
  }, [W, H, fit, size.width, size.height, offset.x, offset.y])

  const zoomAt = useCallback((pointX: number, pointY: number, target: (scale: number) => number, smooth = false) => {
    setAnimated(smooth)
    setView(old => {
      const scale = Math.min(MAX_SCALE, Math.max(1, target(old.scale)))
      const imageX = (pointX - offset.x - old.x) / (fit * old.scale)
      const imageY = (pointY - offset.y - old.y) / (fit * old.scale)
      return clamp({ scale, x: pointX - offset.x - imageX * fit * scale, y: pointY - offset.y - imageY * fit * scale })
    })
  }, [clamp, fit, offset.x, offset.y])
  const centre = () => [size.width / 2, size.height / 2] as const
  const zoomIn = () => zoomAt(...centre(), scale => STEPS.find(step => step > scale + 1e-6) ?? MAX_SCALE, true)
  const zoomOut = () => zoomAt(...centre(), scale => [...STEPS].reverse().find(step => step < scale - 1e-6) ?? 1, true)
  const reset = useCallback(() => { setAnimated(true); setView({ scale: 1, x: 0, y: 0 }) }, [])
  useImperativeHandle(handle, () => ({ zoomIn, zoomOut, fit: reset, scale: view.scale }))
  useEffect(() => { onScale?.(view.scale) }, [view.scale]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { setView({ scale: 1, x: 0, y: 0 }); setLoaded(false) }, [imageUrl])
  useEffect(() => { setView(old => clamp(old)) }, [size.width, size.height]) // eslint-disable-line react-hooks/exhaustive-deps

  // Native, non-passive wheel listener so the page never scrolls while zooming the image.
  useEffect(() => {
    const element = viewport.current
    if (!element) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      const rect = element.getBoundingClientRect()
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? rect.height : 1
      const speed = event.ctrlKey ? 0.01 : 0.0016
      zoomAt(event.clientX - rect.left, event.clientY - rect.top, scale => scale * Math.exp(-event.deltaY * unit * speed))
    }
    element.addEventListener('wheel', onWheel, { passive: false })
    return () => element.removeEventListener('wheel', onWheel)
  }, [zoomAt])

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
      setDragging(true)
      viewport.current?.setPointerCapture(event.pointerId)
    }
    if (state.moved) { setAnimated(false); setView(old => clamp({ ...old, x: state.x + dx, y: state.y + dy })) }
  }
  const endDrag = (event: React.PointerEvent) => {
    if (viewport.current?.hasPointerCapture(event.pointerId)) viewport.current.releasePointerCapture(event.pointerId)
    drag.current = null
    setDragging(false)
  }
  const onKeyDown = (event: React.KeyboardEvent) => {
    const pan = (dx: number, dy: number) => { setAnimated(true); setView(old => clamp({ ...old, x: old.x + dx, y: old.y + dy })) }
    const actions: Record<string, () => void> = {
      '+': zoomIn, '=': zoomIn, '-': zoomOut, '0': reset,
      ArrowLeft: () => pan(80, 0), ArrowRight: () => pan(-80, 0), ArrowUp: () => pan(0, 80), ArrowDown: () => pan(0, -80),
    }
    const action = actions[event.key]
    if (action) { event.preventDefault(); action() } else if (onKey?.(event.key)) event.preventDefault()
  }

  const unit = fit * view.scale || 1
  const transform = `translate(${offset.x + view.x}px, ${offset.y + view.y}px) scale(${unit})`
  return <div ref={viewport} className={'viewport' + (view.scale > 1 ? ' can-pan' : '') + (dragging ? ' is-dragging' : '')} tabIndex={0} role="application"
    aria-label={`${label}. Lăn chuột hoặc phím + và − để phóng to, kéo để di chuyển, phím 0 để vừa khung.`}
    onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={endDrag} onPointerCancel={endDrag} onKeyDown={onKeyDown}
    onClick={event => { if (!moved.current && event.target === event.currentTarget) onBackground?.() }}
    onDoubleClick={event => { const rect = viewport.current!.getBoundingClientRect(); if (view.scale > 1.8) reset(); else zoomAt(event.clientX - rect.left, event.clientY - rect.top, scale => scale * 2, true) }}>
    {fit > 0 && <div className={'stage' + (animated ? ' is-animated' : '')} style={{ width: W, height: H, transform }} onTransitionEnd={() => setAnimated(false)}
      onClick={event => { if (!moved.current && ['IMG', 'svg'].includes((event.target as Element).tagName)) onBackground?.() }}>
      <img src={imageUrl} alt="Ảnh với nhãn AI" width={W} height={H} draggable={false} onLoad={() => setLoaded(true)} style={{ opacity: loaded ? 1 : 0, transition: 'opacity .2s' }} />
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} className="overlay" onClickCapture={event => { if (moved.current) event.stopPropagation() }}>{overlay(unit)}</svg>
    </div>}
    {!loaded && <div className="scan" aria-hidden="true" />}
    {children}
  </div>
})
