import { FlaskConical, Images, Moon, ScanEye, ScanSearch, Sun } from 'lucide-react'
import { NavLink, Outlet } from 'react-router-dom'
import { useStudio } from './context'
import { Problem } from './ui'
import './studio.css'

const links = [
  { to: '/', label: 'Lô ảnh', icon: Images, end: true },
  { to: '/image', label: 'Phân tích ảnh', icon: ScanSearch },
  { to: '/research', label: 'Nghiên cứu', icon: FlaskConical },
]

export function StudioShell() {
  const { theme, setTheme, online, retry, health } = useStudio()
  return <div className="st-app">
    <header className="st-top">
      <NavLink to="/" className="st-brand" aria-label="ALCE, về trang lô ảnh"><ScanEye size={22} aria-hidden="true" />ALCE</NavLink>
      <nav className="st-nav" aria-label="Chính">
        {links.map(({ to, label, icon: Icon, end }) => <NavLink key={to} to={to} end={end}><Icon size={17} aria-hidden="true" /><span>{label}</span></NavLink>)}
      </nav>
      <div className="st-top-right">
        <span className="st-status" data-state={online} title={health?.decision_protocol?.version}>
          <i /><span>{online === 'connected' ? 'Đã kết nối' : online === 'checking' ? 'Đang kết nối' : 'Mất kết nối'}</span>
        </span>
        <button type="button" className="st-icon-button" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label={theme === 'dark' ? 'Chuyển giao diện sáng' : 'Chuyển giao diện tối'}>
          {theme === 'dark' ? <Sun size={17} /> : <Moon size={17} />}
        </button>
      </div>
    </header>
    {online === 'offline' && <div className="st-offline"><Problem title="Không kết nối được máy chủ ALCE" message="Chạy alce v5-serve rồi thử lại." retry={retry} /></div>}
    <main id="main"><Outlet /></main>
  </div>
}
