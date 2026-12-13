import { Button, PageHeader } from '../../components/ui'
import { REGION_DISPLAY_CHOICES, defaultLayers, useV5, type Layers } from '../workspace'

const layerLabels: Record<keyof Layers, string> = {
  prelabels: 'Pre-label', errors: 'Cảnh báo lỗi', regions: 'Vùng cần kiểm tra (B2)', allRegions: 'Hiện toàn bộ vùng (thay vì vùng ưu tiên)',
  candidates: 'Ứng viên nghi bị sót (B1)', heatmap: 'Bản đồ nhiệt', groundTruth: 'Nhãn thật (chỉ khi so với nhãn thật)',
  labels: 'Tên lớp trên ảnh', confidence: 'Confidence trên ảnh',
}

export default function Settings() {
  const { theme, setTheme, layers, setLayers, cutPoints, setCutPoints, regionLimit, setRegionLimit, health } = useV5()
  return <div className="v5-page">
    <PageHeader title="Cài đặt" subtitle="Tùy chọn hiển thị, lưu trong trình duyệt. Không thay đổi mô hình, ngưỡng hay chính sách quyết định." />
    <div className="v5-two">
      <section className="v5-card">
        <div className="v5-card-head"><h3>Giao diện</h3></div>
        <div className="v5-setting"><span>Chủ đề</span>
          <div className="theme-switch" role="group"><button type="button" aria-pressed={theme === 'dark'} onClick={() => setTheme('dark')}>Tối</button><button type="button" aria-pressed={theme === 'light'} onClick={() => setTheme('light')}>Sáng</button></div>
        </div>
        <div className="v5-setting"><span>Ngưỡng mức cần chỉnh sửa</span>
          <select value={cutPoints} onChange={event => setCutPoints(event.target.value as typeof cutPoints)}>
            <option value="original">Gốc 0,2 / 0,6 (chính)</option><option value="cal_b_tuned">Chọn trên cal-B 0,2821 / 0,5882</option>
          </select>
        </div>
        <div className="v5-setting"><span>Số vùng cần kiểm tra hiển thị mặc định</span>
          <select value={regionLimit} onChange={event => setRegionLimit(Number(event.target.value))}>
            {REGION_DISPLAY_CHOICES.map(value => <option key={value} value={value}>{value} vùng ưu tiên nhất</option>)}
          </select>
        </div>
        <p className="v5-footnote">Đây chỉ là bộ lọc hiển thị: điểm công sửa, các vùng, phương án đề xuất và dữ liệu chuyển sang CVAT không đổi.</p>
      </section>
      <section className="v5-card">
        <div className="v5-card-head"><h3>Lớp hiển thị mặc định trên ảnh</h3><Button size="sm" variant="ghost" onClick={() => setLayers(defaultLayers)}>Khôi phục mặc định</Button></div>
        {(Object.keys(layerLabels) as (keyof Layers)[]).map(key => <label key={key} className="v5-setting">
          <span>{layerLabels[key]}</span><input type="checkbox" checked={layers[key]} onChange={() => setLayers({ ...layers, [key]: !layers[key] })} />
        </label>)}
      </section>
      {health && <section className="v5-card">
        <div className="v5-card-head"><h3>Máy chủ</h3></div>
        <dl className="v5-mini-grid">
          <div><dt>Phiên bản schema</dt><dd>{health.schema_version}</dd></div>
          <div><dt>Thiết bị</dt><dd>{health.device === 'cpu' ? 'CPU' : 'GPU'}</dd></div>
          <div><dt>Detector</dt><dd className="mono">{health.detector_version}</dd></div>
          <div><dt>Commit manifest</dt><dd className="mono">{health.manifest_git_commit.slice(0, 10)}</dd></div>
          <div><dt>File đã kiểm tra hash</dt><dd>{health.verified_files}</dd></div>
          <div><dt>Hồ sơ chi phí / λ</dt><dd>{health.cost_profile} / {health.penalty_factor_lambda}</dd></div>
        </dl>
      </section>}
    </div>
  </div>
}
