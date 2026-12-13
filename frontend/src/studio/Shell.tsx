import { Images, Moon, ScanSearch, Sun, Workflow, FlaskConical } from 'lucide-react'
import { NavLink, Outlet } from 'react-router-dom'
import { useStudio } from './context'
import { Problem } from './ui'
import './studio.css'

const links = [
  { to: '/', label: 'Lô ảnh', icon: Images, end: true },
  { to: '/image', label: 'Phân tích ảnh', icon: ScanSearch },
  { to: '/research', label: 'Kết quả nghiên cứu', icon: FlaskConical },
  { to: '/how', label: 'Cách hoạt động', icon: Workflow },
]

export function StudioShell() {
  const { theme, setTheme, online, retry, health } = useStudio()
  return <div className="st-app">
    <header className="st-top">
      <NavLink to="/" className="st-brand" aria-label="ALCE, về trang lô ảnh"><span className="st-brand-mark">A</span>ALCE</NavLink>
      <nav className="st-nav" aria-label="Chính">
        {links.map(({ to, label, icon: Icon, end }) => <NavLink key={to} to={to} end={end}><Icon size={17} aria-hidden="true" /><span>{label}</span></NavLink>)}
      </nav>
      <div className="st-top-right">
        <span className="st-status" data-state={online} title={health ? `${health.decision_protocol?.version ?? ''} · ${health.device}` : undefined}>
          <i /><span>{online === 'connected' ? 'Đã kết nối' : online === 'checking' ? 'Đang kết nối' : 'Mất kết nối'}</span>
        </span>
        <button type="button" className="st-icon-button" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label={theme === 'dark' ? 'Giao diện sáng' : 'Giao diện tối'}>
          {theme === 'dark' ? <Sun size={17} /> : <Moon size={17} />}
        </button>
      </div>
    </header>
    {online === 'offline' && <div className="st-offline"><Problem title="Không kết nối được máy chủ ALCE" message="Chạy alce v5-serve rồi thử lại." retry={retry} /></div>}
    <main className="st-main" id="main"><Outlet /></main>
    <footer className="st-footer">
      <span>Mọi thời gian là giây mô phỏng theo mô hình chi phí, không phải thời gian đo với người.</span>
      <span>Mục tiêu chất lượng tính trung bình trên cả lô.</span>
    </footer>
  </div>
}
