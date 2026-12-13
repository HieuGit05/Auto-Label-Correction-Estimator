import { useEffect, useRef, useState, type ReactNode } from 'react'
import { AlertTriangle, Brush, CheckCheck, Info, PenLine, RotateCw, Timer, Upload } from 'lucide-react'
import { Link } from 'react-router-dom'
import { decisionName, DATASET_TIP, SIMULATED_TIP, targetPercent } from './format'
import { TARGETS, type Decision, type Target } from './types'

const reducedMotion = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

/** A number that counts up to its value (eased, ~0.7 s); static when motion is reduced. */
export function CountUp({ value, format }: { value: number; format: (value: number) => string }) {
  const [shown, setShown] = useState(reducedMotion() ? value : 0)
  const from = useRef(0)
  useEffect(() => {
    if (reducedMotion()) { setShown(value); return }
    const start = performance.now(), origin = from.current
    let frame = 0
    const step = (now: number) => {
      const progress = Math.min(1, (now - start) / 700)
      const eased = 1 - Math.pow(1 - progress, 3)
      setShown(origin + (value - origin) * eased)
      if (progress < 1) frame = requestAnimationFrame(step)
      else from.current = value
    }
    frame = requestAnimationFrame(step)
    return () => cancelAnimationFrame(frame)
  }, [value])
  return <span className="st-tabular">{format(shown)}</span>
}

export const decisionIcon: Record<Decision, typeof CheckCheck> = { quick_review: CheckCheck, correction: PenLine, manual_annotation: Brush }

export function DecisionChip({ decision, size = 'md' }: { decision: Decision; size?: 'sm' | 'md' | 'lg' }) {
  const Icon = decisionIcon[decision]
  return <span className={`st-decision st-decision-${size}`} data-decision={decision}>
    <Icon size={size === 'lg' ? 22 : size === 'md' ? 16 : 13} aria-hidden="true" />{decisionName[decision]}
  </span>
}

export function Tip({ text, children }: { text: string; children?: ReactNode }) {
  return <span className="st-tip" tabIndex={0} role="note" aria-label={text}>{children ?? <Info size={14} aria-hidden="true" />}<span role="tooltip">{text}</span></span>
}

export function Simulated({ label = 'mô phỏng' }: { label?: string }) {
  return <Tip text={SIMULATED_TIP}><span className="st-simulated"><Timer size={12} aria-hidden="true" />{label}</span></Tip>
}

export function TargetPicker({ value, onChange, compact = false }: { value: Target; onChange: (value: Target) => void; compact?: boolean }) {
  return <div className={'st-target' + (compact ? ' compact' : '')}>
    {!compact && <span className="st-target-label">Mục tiêu lỗi còn lại của lô <Tip text={DATASET_TIP} /></span>}
    <div className="st-segmented" role="radiogroup" aria-label="Mục tiêu chất lượng của lô">
      {TARGETS.map(target => <button key={target} type="button" role="radio" aria-checked={value === target} onClick={() => onChange(target)}>
        ≤ {targetPercent(target)}{target === '0.05' && <small>chính</small>}
      </button>)}
    </div>
  </div>
}

export function Card({ title, action, children, className = '', delay = 0 }: { title?: ReactNode; action?: ReactNode; children: ReactNode; className?: string; delay?: number }) {
  return <section className={'st-card st-reveal ' + className} style={{ ['--delay' as string]: `${delay * 70}ms` }}>
    {(title || action) && <header className="st-card-head">{title && <h2>{title}</h2>}{action}</header>}
    {children}
  </section>
}

export function Skeleton({ height = 160 }: { height?: number }) {
  return <div className="st-skeleton" style={{ height }} aria-busy="true" aria-label="Đang tải" />
}

export function Problem({ title, message, retry }: { title: string; message?: string; retry?: () => void }) {
  return <div className="st-problem" role="alert">
    <AlertTriangle size={20} aria-hidden="true" />
    <div><strong>{title}</strong>{message && <p>{message}</p>}</div>
    {retry && <button type="button" className="st-button ghost" onClick={retry}><RotateCw size={15} /> Thử lại</button>}
  </div>
}

/** One horizontal bar per decision share (sum = 1), labelled directly. */
export function DecisionBar({ counts }: { counts: Partial<Record<Decision, number>> }) {
  const total = Object.values(counts).reduce((sum, value) => sum + (value ?? 0), 0) || 1
  const order: Decision[] = ['quick_review', 'correction', 'manual_annotation']
  return <div className="st-decision-bar">
    <div className="st-bar-track" role="img" aria-label={order.map(d => `${decisionName[d]} ${counts[d] ?? 0}`).join(', ')}>
      {order.map(decision => (counts[decision] ?? 0) > 0 && <i key={decision} data-decision={decision} style={{ width: `${((counts[decision] ?? 0) / total) * 100}%` }} />)}
    </div>
    <ul>{order.map(decision => <li key={decision} data-decision={decision}><i />{decisionName[decision]}<b className="st-tabular">{counts[decision] ?? 0}</b></li>)}</ul>
  </div>
}

/** Image thumbnail with its decision; the whole tile is a link. */
export function ImageTile({ imageId, imageUrl, decision, to, primary, secondary, delay = 0 }: {
  imageId: string; imageUrl: string; decision: Decision; to: string; primary: ReactNode; secondary?: ReactNode; delay?: number
}) {
  return <Link to={to} className="st-tile" data-decision={decision} style={{ ['--delay' as string]: `${Math.min(delay, 12) * 40}ms` }} aria-label={`Ảnh ${imageId}: ${decisionName[decision]}`}>
    <div className="st-tile-image"><img src={imageUrl} alt="" loading="lazy" /><DecisionChip decision={decision} size="sm" /></div>
    <div className="st-tile-stripe" />
    <div className="st-tile-body"><div className="stats">{primary}</div>{secondary && <div className="option">{secondary}</div>}</div>
  </Link>
}

/** Drop or pick images. */
export function Dropzone({ multiple, onFiles, title, hint, disabled }: { multiple: boolean; onFiles: (files: File[]) => void; title: string; hint?: string; disabled?: boolean }) {
  const [over, setOver] = useState(false)
  const accept = (list: FileList | null) => { const files = [...(list ?? [])].filter(file => file.type.startsWith('image/')); if (files.length) onFiles(files) }
  return <label className={'st-drop' + (over ? ' is-over' : '')} onDragOver={event => { event.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
    onDrop={event => { event.preventDefault(); setOver(false); if (!disabled) accept(event.dataTransfer.files) }}>
    <span className="st-drop-icon"><Upload size={26} aria-hidden="true" /></span>
    <strong>{title}</strong>
    {hint && <span className="st-muted">{hint}</span>}
    <input type="file" accept="image/jpeg,image/png" multiple={multiple} disabled={disabled} onChange={event => { accept(event.target.files); event.target.value = '' }} />
  </label>
}
