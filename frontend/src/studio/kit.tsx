// Shared pieces of the approved ALCE design (Claude Design handoff 1797138609-3730).
import { useState, type ReactNode } from 'react'
import { fixed } from './format'
import { TARGETS, type Decision, type Target } from './types'

export const DECISION_COLOR: Record<Decision, string> = { quick_review: 'var(--quick)', correction: 'var(--corr)', manual_annotation: 'var(--man)' }
export const DECISION_ORDER: Decision[] = ['quick_review', 'correction', 'manual_annotation']
export const targetLabel = (target: string | number) => `≤ ${fixed(Number(target) * 100, 0)}%`
export const sameTarget = (value: number, target: string) => Math.abs(value - Number(target)) < 1e-9
/** Signed number with a true minus sign, as in the design. */
export const signed = (value: number, digits = 1) => (value > 0 ? '+' : value < 0 ? '−' : '') + fixed(Math.abs(value), digits)
const TARGET_NOTE: Record<Target, string> = { '0.1': 'Nhanh nhất, chủ yếu chỉnh sửa', '0.05': 'Mặc định, cân bằng', '0.02': 'Gần như sạch, nhiều ảnh gán từ đầu' }
export const TARGET_TIP = 'Tỉ lệ lỗi còn lại cho phép sau khi xử lý, tính trung bình cho cả lô.'

/** The segmented target control (≤ 10% / ≤ 5% / ≤ 2%). */
export function TargetSeg({ value, onChange, label = 'Mục tiêu lỗi' }: { value: Target; onChange: (value: Target) => void; label?: string }) {
  return <div className="seg" role="group" aria-label={label}>
    {TARGETS.map(target => <button key={target} type="button" aria-pressed={value === target} onClick={() => onChange(target)}>{targetLabel(target)}</button>)}
  </div>
}

/** Target control with its title and note, as on the drop zone of the start pages. */
export function TargetBlock({ value, onChange }: { value: Target; onChange: (value: Target) => void }) {
  return <div style={{ flex: 'none', display: 'flex', flexDirection: 'column', gap: 10, paddingLeft: 32, borderLeft: '1px solid var(--line)' }}>
    <span className="nw" style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 14, fontWeight: 500 }}>Mục tiêu lỗi <span className="info" title={TARGET_TIP} aria-label={TARGET_TIP}>?</span></span>
    <TargetSeg value={value} onChange={onChange} />
    <span className="t-c nw">{TARGET_NOTE[value]}</span>
  </div>
}

const corners = [
  { top: 10, left: 10, borderWidth: '2px 0 0 2px', borderTopLeftRadius: 4 },
  { top: 10, right: 10, borderWidth: '2px 2px 0 0', borderTopRightRadius: 4 },
  { bottom: 10, left: 10, borderWidth: '0 0 2px 2px', borderBottomLeftRadius: 4 },
  { bottom: 10, right: 10, borderWidth: '0 2px 2px 0', borderBottomRightRadius: 4 },
]

/** Drop zone with corner marks; files dropped anywhere on it are accepted (JPG / PNG only). */
export function DropZone({ label, title, hint, children, side, onFiles, disabled }: {
  label: string; title: ReactNode; hint: ReactNode; children: ReactNode; side?: ReactNode; onFiles: (files: File[]) => void; disabled?: boolean
}) {
  const [over, setOver] = useState(false)
  return <section className={'drop' + (over ? ' is-over' : '')} aria-label={label}
    onDragOver={event => { event.preventDefault(); if (!disabled) setOver(true) }} onDragLeave={() => setOver(false)}
    onDrop={event => { event.preventDefault(); setOver(false); if (!disabled) onFiles(imageFiles(event.dataTransfer.files)) }}>
    {corners.map((style, index) => <span key={index} className="cn" style={style} />)}
    <span style={{ flex: 'none', display: 'flex', alignItems: 'center', justifyContent: 'center', width: 56, height: 56, borderRadius: 12, background: 'var(--raised)' }}>
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="var(--acc)" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M12 16V4M7 9l5-5 5 5M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" /></svg>
    </span>
    <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}><h2 className="t-h">{title}</h2><span className="t-c">{hint}</span></div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>{children}</div>
    </div>
    {side}
  </section>
}

export const imageFiles = (list: FileList | null | undefined) => [...(list ?? [])].filter(file => file.type === 'image/jpeg' || file.type === 'image/png')

export function Spinner({ size = 16 }: { size?: number }) {
  return <svg className="spin" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M21 12a9 9 0 1 1-6.2-8.56" /></svg>
}

export function Skeleton({ height = 160, width = '100%' }: { height?: number; width?: number | string }) {
  return <div className="skel" style={{ height, width }} aria-busy="true" aria-label="Đang tải" />
}

export function Problem({ title, message, retry }: { title: string; message?: string; retry?: () => void }) {
  return <div className="problem" role="alert">
    <i />
    <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', gap: 2 }}><strong style={{ fontWeight: 500 }}>{title}</strong>{message && <span className="t-c">{message}</span>}</div>
    {retry && <button type="button" className="btn btn-s" onClick={retry}>Thử lại</button>}
  </div>
}

/** A small square colour mark. */
export const Mark = ({ color, size = 8, radius = 2 }: { color: string; size?: number; radius?: number | string }) =>
  <span aria-hidden="true" style={{ flex: 'none', width: size, height: size, borderRadius: radius, background: color }} />
