import { Activity, Box, ChartNoAxesCombined, Focus, Images, Menu, Moon, Network, PanelLeftClose, PanelLeftOpen, Plug, RotateCw, ScanLine, Settings, Sun } from 'lucide-react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { useEffect, useState } from 'react'
import { Button } from '../components/ui'
import { useV5 } from './workspace'
import { SIMULATED } from './format'

export const links = [
  { to: '/analysis', name: 'Phân tích ảnh', icon: Focus },
  { to: '/demo-cases', name: 'Ảnh thử nghiệm', icon: Images },
  { to: '/experiments', name: 'Kết quả nghiên cứu', icon: ChartNoAxesCombined },
  { to: '/cvat', name: 'Công việc gán nhãn', icon: Plug },
  { to: '/architecture', name: 'Kiến trúc hệ thống', icon: Network },
  { to: '/settings', name: 'Cài đặt', icon: Settings },
]
const apiStatus = { connected: 'API V5 đã kết nối', checking: 'Đang kiểm tra API', offline: 'API mất kết nối' }

export function V5Shell() {
  const { theme, setTheme, health, healthState, healthRefreshing, retryHealth } = useV5()
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem('alce-sidebar') === 'collapsed')
  const [mobile, setMobile] = useState(false)
  const location = useLocation()
  const current = links.find(link => location.pathname.startsWith(link.to)) ?? links[0]
  useEffect(() => { setMobile(false); document.title = current.name + ' · ALCE V5' }, [location.pathname, current.name])
  const collapse = () => setCollapsed(old => { localStorage.setItem('alce-sidebar', old ? 'expanded' : 'collapsed'); return !old })
  return <div className={'shell' + (collapsed ? ' collapsed' : '') + (mobile ? ' mobile-open' : '')}>
    <a href="#main" className="skip-link">Đến nội dung chính</a>
    {mobile && <button className="mobile-overlay" aria-label="Đóng menu" onClick={() => setMobile(false)} />}
    <aside className="sidebar">
      <NavLink to="/analysis" className="brand" title="Auto-Label Correction Estimator"><span className="brand-icon"><ScanLine size={23} /></span><span className="brand-copy"><strong>ALCE<span>.</span></strong><small>Ước lượng công sửa nhãn</small></span></NavLink>
      <div className="nav-group">
        <p className="nav-label">ALCE V5</p>
        <nav aria-label="Điều hướng chính">{links.map(({ to, name, icon: Icon }) => <NavLink key={to} to={to} title={name}><Icon size={18} /><span>{name}</span></NavLink>)}</nav>
      </div>
      <div className="sidebar-bottom">
        <button className="nav-action collapse-button" onClick={collapse} title={collapsed ? 'Mở rộng thanh bên' : 'Thu gọn thanh bên'}>{collapsed ? <PanelLeftOpen size={18} /> : <PanelLeftClose size={18} />}<span>Thu gọn thanh bên</span></button>
      </div>
    </aside>
    <div className="frame">
      <header className="topbar">
        <div className="breadcrumb">
          <Button size="icon" className="mobile-menu" onClick={() => setMobile(!mobile)} aria-label="Bật hoặc tắt menu" aria-expanded={mobile}><Menu size={19} /></Button>
          <span className="project">ALCE V5</span><span className="slash">/</span><span className="current">{current.name}</span>
        </div>
        <div className="top-meta">
          <span className="meta-tag" title="Bộ dữ liệu nghiên cứu"><Box size={14} /> BDD100K</span>
          <span className="meta-tag model-tag" title={health ? `Pipeline đã khóa ở P5 · detector ${health.detector_version} · manifest ${health.manifest_git_commit}` : 'Chưa tải mô hình'}>{health ? `V5 · ${health.detector_version.slice(0, 8)}` : '—'}</span>
          <span className="connection"><i className={healthState} />{apiStatus[healthState]}</span>
          <div className="theme-switch" role="group" aria-label="Giao diện sáng hoặc tối">
            <button type="button" aria-pressed={theme === 'light'} onClick={() => setTheme('light')}><Sun size={15} aria-hidden="true" /> Sáng</button>
            <button type="button" aria-pressed={theme === 'dark'} onClick={() => setTheme('dark')}><Moon size={15} aria-hidden="true" /> Tối</button>
          </div>
        </div>
      </header>
      <main id="main" className="main v5-main">
        {healthState !== 'connected' && <section className="panel connection-notice" aria-label="Kết nối máy chủ">
          <div>
            <h2>{healthState === 'checking' ? 'Đang kiểm tra API V5' : 'Không kết nối được API V5'}</h2>
            <p>{healthState === 'checking' ? 'Máy chủ cần khoảng 15 giây để kiểm tra các file mô hình và nạp pipeline.' : 'Khởi động máy chủ bằng lệnh alce v5-serve rồi thử lại.'}</p>
          </div>
          <Button onClick={retryHealth} disabled={healthRefreshing}><RotateCw size={15} /> {healthRefreshing ? 'Đang kết nối…' : 'Thử kết nối lại'}</Button>
        </section>}
        {healthState === 'connected' && <Outlet />}
      </main>
      <footer className="footer"><span><Activity size={14} /> Pipeline đã khóa ở P5 · không train lại, không đổi ngưỡng</span><span>Mọi số giây là {SIMULATED}, không phải thời gian đo thật</span></footer>
    </div>
  </div>
}
