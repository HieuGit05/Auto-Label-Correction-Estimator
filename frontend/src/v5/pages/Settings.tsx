import { Button, PageHeader } from '../../components/ui'
import { defaultLayers, useV5, type Layers } from '../workspace'

const layerLabels: Record<keyof Layers, string> = {
  prelabels: 'Pre-labels', errors: 'Error overlay', missing: 'Missing candidates / regions', heatmap: 'Heatmap',
  groundTruth: 'GT (chỉ Evaluation Mode)', labels: 'Nhãn class', confidence: 'Confidence', flags: 'Flag',
}

export default function Settings() {
  const { theme, setTheme, layers, setLayers, cutPoints, setCutPoints, health } = useV5()
  return <div className="v5-page">
    <PageHeader title="Settings" subtitle="Tùy chọn hiển thị, lưu trong trình duyệt. Không thay đổi model, ngưỡng hay policy." />
    <div className="v5-two">
      <section className="v5-card">
        <div className="v5-card-head"><h3>Giao diện</h3></div>
        <div className="v5-setting"><span>Theme</span>
          <div className="theme-switch" role="group"><button type="button" aria-pressed={theme === 'dark'} onClick={() => setTheme('dark')}>Tối</button><button type="button" aria-pressed={theme === 'light'} onClick={() => setTheme('light')}>Sáng</button></div>
        </div>
        <div className="v5-setting"><span>Ngưỡng level hiển thị</span>
          <select value={cutPoints} onChange={event => setCutPoints(event.target.value as typeof cutPoints)}>
            <option value="original">Gốc 0,2 / 0,6 (chính)</option><option value="cal_b_tuned">cal-B tuned 0,2821 / 0,5882</option>
          </select>
        </div>
        <p className="v5-footnote">Ngưỡng level chỉ đổi nhãn Low/Medium/High trên giao diện; Effort Score và quyết định workflow không đổi.</p>
      </section>
      <section className="v5-card">
        <div className="v5-card-head"><h3>Lớp mặc định của viewer</h3><Button size="sm" variant="ghost" onClick={() => setLayers(defaultLayers)}>Mặc định</Button></div>
        {(Object.keys(layerLabels) as (keyof Layers)[]).map(key => <label key={key} className="v5-setting">
          <span>{layerLabels[key]}</span><input type="checkbox" checked={layers[key]} onChange={() => setLayers({ ...layers, [key]: !layers[key] })} />
        </label>)}
      </section>
      {health && <section className="v5-card">
        <div className="v5-card-head"><h3>Máy chủ</h3></div>
        <dl className="v5-mini-grid">
          <div><dt>Schema</dt><dd>{health.schema_version}</dd></div>
          <div><dt>Device</dt><dd>{health.device}</dd></div>
          <div><dt>Detector</dt><dd className="mono">{health.detector_version}</dd></div>
          <div><dt>Manifest commit</dt><dd className="mono">{health.manifest_git_commit.slice(0, 10)}</dd></div>
          <div><dt>Artifact đã kiểm hash</dt><dd>{health.verified_files}</dd></div>
          <div><dt>Cost profile / λ</dt><dd>{health.cost_profile} / {health.penalty_factor_lambda}</dd></div>
        </dl>
      </section>}
    </div>
  </div>
}
