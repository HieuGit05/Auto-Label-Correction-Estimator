import { useQuery } from '@tanstack/react-query'
import { Link, Outlet, useLocation } from 'react-router-dom'
import { api } from './api'
import { useStudio } from './context'
import { Problem } from './kit'
import './alce.css'

const items = [
  { to: '/', label: 'Lô ảnh', match: (path: string) => path === '/' || path.startsWith('/batch'),
    icon: <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><rect x="3" y="7" width="14" height="14" rx="2" /><path d="M7 3h12a2 2 0 0 1 2 2v12" /></svg> },
  { to: '/image', label: 'Phân tích', match: (path: string) => path.startsWith('/image'),
    icon: <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M3 8V5a2 2 0 0 1 2-2h3M16 3h3a2 2 0 0 1 2 2v3M21 16v3a2 2 0 0 1-2 2h-3M8 21H5a2 2 0 0 1-2-2v-3" /><rect x="8" y="8" width="8" height="8" rx="1" /></svg> },
  { to: '/work', label: 'Công việc', match: (path: string) => path.startsWith('/work'),
    icon: <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M9 6h11M9 12h11M9 18h11" /><path d="m3.5 6 1 1 2-2M3.5 12l1 1 2-2M3.5 18l1 1 2-2" /></svg> },
  { to: '/research', label: 'Nghiên cứu', match: (path: string) => path.startsWith('/research'),
    icon: <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2" /></svg> },
]

/** CVAT connection state for the rail: writable sandbox, read-only, or not connected. */
function CvatState() {
  const status = useQuery({ queryKey: ['cvat-status'], queryFn: api.cvatStatus, staleTime: 60_000, retry: false })
  const data = status.data
  const [color, title] = status.isPending ? ['var(--line2)', 'Đang kiểm tra CVAT']
    : !data?.connected ? ['var(--t3)', 'CVAT chưa kết nối' + (data?.error ? `: ${data.error}` : '')]
    : data.writes_enabled ? ['var(--ok)', `CVAT có quyền ghi vào ${data.sandbox_project ?? 'sandbox'}`]
    : ['var(--warn)', 'CVAT đang ở chế độ chỉ đọc']
  return <span title={title} role="status" aria-label={title} style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 6, fontSize: 12, lineHeight: '16px', color: 'var(--t2)' }}>
    <span style={{ width: 8, height: 8, borderRadius: '50%', background: color }} />CVAT
  </span>
}

/** Light/dark switch; the choice is stored by the studio context. */
function ThemeToggle() {
  const { theme, setTheme } = useStudio()
  const label = theme === 'dark' ? 'Chuyển sang giao diện sáng' : 'Chuyển sang giao diện tối'
  return <button type="button" className="ri" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label={label} title={label}>
    {theme === 'dark'
      ? <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></svg>
      : <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5Z" /></svg>}
    {theme === 'dark' ? 'Sáng' : 'Tối'}
  </button>
}

export function StudioShell() {
  const { online, retry } = useStudio()
  const { pathname } = useLocation()
  return <div className="app">
    <nav className="rail" aria-label="Điều hướng chính">
      <Link to="/" aria-label="ALCE" style={{ display: 'flex', padding: '6px 0 14px' }}>
        <svg width="22" height="22" viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M2 7V2h5M13 2h5v5M18 13v5h-5M7 18H2v-5" stroke="var(--t1)" strokeWidth="2" /><circle cx="12.5" cy="7.5" r="2.5" fill="#49d3f2" /></svg>
      </Link>
      {items.map(item => <Link key={item.to} className="ri" to={item.to} aria-current={item.match(pathname) ? 'page' : undefined}>{item.icon}{item.label}</Link>)}
      <div style={{ flex: 1 }} />
      <ThemeToggle />
      <div style={{ height: 8 }} />
      <CvatState />
    </nav>
    <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column' }}>
      {online === 'offline' && <div style={{ padding: '16px 48px 0' }}><Problem title="Không kết nối được máy chủ ALCE" message="Chạy alce v5-serve rồi thử lại." retry={retry} /></div>}
      <Outlet />
    </div>
  </div>
}
