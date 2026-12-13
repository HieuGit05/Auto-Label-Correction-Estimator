import { useEffect, useRef, useState, type ReactNode } from 'react'
import { AlertTriangle, Brush, CheckCheck, Info, PenLine, RotateCw, Timer, Upload } from 'lucide-react'
import { Link } from 'react-router-dom'
import { decisionName, DATASET_TIP, SIMULATED_TIP, targetPercent } from './format'
import { TARGETS, type Decision, type Target } from './types'

const reducedMotion = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

/** A number that eases to its value (~0.6 s) when it changes; static when motion is reduced. */
export function CountUp({ value, format }: { value: number; format: (value: number) => string }) {
  const [shown, setShown] = useState(value)
  const from = useRef(value)
  useEffect(() => {
    if (reducedMotion() || !Number.isFinite(value)) { setShown(value); from.current = value; return }
    const start = performance.now(), origin = Number.isFinite(from.current) ? from.current : value
    let frame = 0
    const step = (now: number) => {
      const progress = Math.min(1, (now - start) / 600)
      const eased = 1 - Math.pow(1 - progress, 3)
      setShown(origin + (value - origin) * eased)
      if (progress < 1) frame = requestAnimationFrame(step)
      else from.current = value
    }
    frame = requestAnimationFrame(step)
    return () => { cancelAnimationFrame(frame); from.current = value }
  }, [value])
  return <span className="st-tabular">{format(shown)}</span>
}

export const decisionIcon: Record<Decision, typeof CheckCheck> = { quick_review: CheckCheck, correction: PenLine, manual_annotation: Brush }

export function DecisionChip({ decision, size = 'md' }: { decision: Decision; size?: 'sm' | 'md' | 'lg' }) {
  const Icon = decisionIcon[decision]
  return <span className={`st-decision st-decision-${size}`} data-decision={decision}>
    <Icon size={size === 'lg' ? 19 : size === 'md' ? 15 : 13} aria-hidden="true" />{decisionName[decision]}
  </span>
}

export function Tip({ text, children }: { text: string; children?: ReactNode }) {
  return <span className="st-tip" tabIndex={0} aria-label={text}>{children ?? <Info size={14} aria-hidden="true" />}<span role="tooltip">{text}</span></span>
}

export function Simulated({ label = 'mô phỏng' }: { label?: string }) {
  return <Tip text={SIMULATED_TIP}><span className="st-simulated"><Timer size={12} aria-hidden="true" />{label}</span></Tip>
}

export function TargetPicker({ value, onChange, compact = false }: { value: Target; onChange: (value: Target) => void; compact?: boolean }) {
  return <div className="st-target">
    {!compact && <span className="st-target-label">Mục tiêu lỗi của lô <Tip text={DATASET_TIP} /></span>}
    <div className="st-segmented" role="radiogroup" aria-label="Mục tiêu lỗi còn lại của lô">
      {TARGETS.map(target => <button key={target} type="button" role="radio" aria-checked={value === target} onClick={() => onChange(target)}>
        ≤ {targetPercent(target)}{target === '0.05' && !compact && <small>chính</small>}
      </button>)}
    </div>
  </div>
}

export function Skeleton({ height = 160 }: { height?: number }) {
  return <div className="st-skeleton" style={{ height }} aria-busy="true" aria-label="Đang tải" />
}

export function Problem({ title, message, retry }: { title: string; message?: string; retry?: () => void }) {
  return <div className="st-problem" role="alert">
    <AlertTriangle size={20} aria-hidden="true" />
    <div><strong>{title}</strong>{message && <p>{message}</p>}</div>
    {retry && <button type="button" className="st-button ghost small" onClick={retry}><RotateCw size={15} /> Thử lại</button>}
  </div>
}

/** One horizontal bar split by decision, with a labelled legend (never colour alone). */
export function DecisionBar({ counts }: { counts: Partial<Record<Decision, number>> }) {
  const total = Object.values(counts).reduce((sum, value) => sum + (value ?? 0), 0) || 1
  const order: Decision[] = ['quick_review', 'correction', 'manual_annotation']
  return <div className="st-decision-bar">
    <div className="st-bar-track" role="img" aria-label={order.map(d => `${decisionName[d]} ${counts[d] ?? 0}`).join(', ')}>
      {order.map(decision => (counts[decision] ?? 0) > 0 && <i key={decision} data-decision={decision} style={{ width: `${((counts[decision] ?? 0) / total) * 100}%` }} />)}
    </div>
    <ul>{order.map(decision => <li key={decision} data-decision={decision}><i />{decisionName[decision]}<b>{(counts[decision] ?? 0).toLocaleString('vi-VN')}</b></li>)}</ul>
  </div>
}

/** Image thumbnail with its decision; the whole tile is a link. */
export function ImageTile({ imageId, imageUrl, decision, to, primary, secondary }: {
  imageId: string; imageUrl: string; decision: Decision; to: string; primary: ReactNode; secondary?: ReactNode
}) {
  return <Link to={to} className="st-tile" data-decision={decision} aria-label={`Ảnh ${imageId}: ${decisionName[decision]}`}>
    <div className="st-tile-image"><img src={imageUrl} alt="" loading="lazy" /><DecisionChip decision={decision} size="sm" /></div>
    <div className="st-tile-body"><div className="stats">{primary}</div>{secondary && <div className="option">{secondary}</div>}</div>
  </Link>
}

/** Drop or pick images. */
export function Dropzone({ multiple, onFiles, title, hint, disabled }: { multiple: boolean; onFiles: (files: File[]) => void; title: string; hint?: string; disabled?: boolean }) {
  const [over, setOver] = useState(false)
  const accept = (list: FileList | null) => { const files = [...(list ?? [])].filter(file => file.type.startsWith('image/')); if (files.length) onFiles(files) }
  return <label className={'st-drop' + (over ? ' is-over' : '')} onDragOver={event => { event.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
    onDrop={event => { event.preventDefault(); setOver(false); if (!disabled) accept(event.dataTransfer.files) }}>
    <Upload size={26} className="st-drop-icon" aria-hidden="true" />
    <strong>{title}</strong>
    {hint && <span className="st-muted">{hint}</span>}
    <input type="file" accept="image/jpeg,image/png" multiple={multiple} disabled={disabled} onChange={event => { accept(event.target.files); event.target.value = '' }} />
  </label>
}
