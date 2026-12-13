/* eslint-disable @typescript-eslint/no-explicit-any */
import { useQuery } from '@tanstack/react-query'
import { AlertTriangle, BarChart3, Boxes, Brain, GitCompareArrows, Layers, LayoutDashboard, ScanSearch, ShieldAlert, Target as TargetIcon, Timer } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { CartesianGrid, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { useStudio } from '../context'
import { fixed, percent, seconds, targetPercent } from '../format'
import { TradeOffPlot, type TradePoint } from '../TradeOffPlot'
import type { Comparison, Decision, QualitySection, Target } from '../types'
import { DecisionBar, Problem, Simulated, Skeleton, TargetPicker, Tip } from '../ui'

const TARGETS: Target[] = ['0.1', '0.05', '0.02']
type Tab = 'overview' | 'ai' | 'decision' | 'detector' | 'errors' | 'missing' | 'effort' | 'ablation' | 'limits'
const TABS: { key: Tab; name: string; icon: typeof Brain; group?: string }[] = [
  { key: 'overview', name: 'Tổng quan', icon: LayoutDashboard },
  { key: 'ai', name: 'AI hay gán từ đầu', icon: GitCompareArrows, group: 'Kết quả chính' },
  { key: 'decision', name: 'Quyết định từng ảnh', icon: TargetIcon },
  { key: 'detector', name: 'Nhãn AI: YOLO26s', icon: Boxes, group: 'Từng thành phần' },
  { key: 'errors', name: 'Lỗi box: LightGBM', icon: ScanSearch },
  { key: 'missing', name: 'Vật bị sót', icon: Layers },
  { key: 'effort', name: 'Ước lượng công sức', icon: Timer },
  { key: 'ablation', name: 'Ablation', icon: BarChart3 },
  { key: 'limits', name: 'Giới hạn', icon: ShieldAlert, group: '' },
]
const signed = (value: number, digits = 1) => Math.abs(value) < 0.5 * 10 ** -digits ? '0' : `${value > 0 ? '+' : '−'}${fixed(Math.abs(value), digits)}`
const comparison = (block: QualitySection['targets'][string], prefix: string) =>
  Object.entries(block.paired_workload_differences).find(([name]) => name.startsWith(prefix))?.[1] as Comparison | undefined

function Panel({ title, note, children }: { title: string; note?: ReactNode; children: ReactNode }) {
  return <section className="st-panel" style={{ padding: '18px 20px', marginTop: 16 }}>
    <div className="st-section-head" style={{ marginBottom: 12 }}><h3 className="st-heading">{title}</h3>{note && <span className="st-dim" style={{ fontSize: 13 }}>{note}</span>}</div>
    {children}
  </section>
}

/** Before → after on a shared 0..maximum scale. */
function Dumbbell({ rows, maximum, before, after }: { rows: { label: string; a: number; b: number; text?: string }[]; maximum?: number; before: string; after: string }) {
  const top = maximum ?? Math.max(...rows.flatMap(row => [row.a, row.b])) * 1.05
  const at = (value: number) => `${Math.max(0, Math.min(1, value / top)) * 100}%`
  return <>
    <div className="st-legend" style={{ marginBottom: 12 }}><span><i className="ring" style={{ ['--swatch' as string]: 'var(--dim)' }} />{before}</span><span><i style={{ ['--swatch' as string]: 'var(--accent)' }} />{after}</span></div>
    <div className="st-dumbbell">{rows.map(row => <div key={row.label} className="st-dumbbell-row">
      <span>{row.label}</span>
      <span className="lane" role="img" aria-label={`${row.label}: ${row.text}`}>
        <span className="rail" style={{ left: at(Math.min(row.a, row.b)), width: `calc(${at(Math.max(row.a, row.b))} - ${at(Math.min(row.a, row.b))})` }} />
        <span className="a" style={{ left: at(row.a) }} /><span className="b" style={{ left: at(row.b) }} />
      </span>
      <span className="value">{row.text}</span>
    </div>)}</div>
  </>
}

function methodPoints(section: QualitySection, target: string): TradePoint[] {
  const points = section.targets[target].points
  const item = (key: keyof typeof points, label: string, role: TradePoint['role']): TradePoint =>
    ({ key, label, rate: points[key].weighted_error_rate, workload: points[key].mean_workload, role, showLabel: true })
  return [item('fixed_option', 'Cố định', 'reference'), { ...item('manual_only', 'Gán từ đầu', 'manual'), labelSide: 'above' }, { ...item('oracle', 'Biết trước', 'oracle'), labelSide: 'below' }, { ...item('proposed', 'ALCE', 'chosen'), labelSide: 'left' }]
}

function Overview({ section }: { section: QualitySection }) {
  const primary = section.targets['0.05']
  const fixedGap = comparison(primary, 'proposed - best_single'), manualGap = comparison(primary, 'proposed - manual_only')
  return <>
    <p className="st-claim">Trên {section.images.toLocaleString('vi-VN')} ảnh BDD100K, ALCE đưa lỗi của nhãn AI từ {percent(section.unreviewed_prelabels_weighted_error_rate)} xuống {percent(primary.points.proposed.weighted_error_rate)} với {seconds(primary.points.proposed.mean_workload)} mỗi ảnh.</p>
    <div className="st-facts">
      <div className="st-fact"><div className="st-label">Lỗi sau khi xử lý</div><div className="st-big">{percent(primary.points.proposed.weighted_error_rate)}</div><p>mục tiêu chính ≤ 5%</p></div>
      <div className="st-fact"><div className="st-label">Giây mỗi ảnh <Simulated /></div><div className="st-big">{seconds(primary.points.proposed.mean_workload)}</div><p>mô phỏng theo mô hình chi phí</p></div>
      {fixedGap && <div className="st-fact"><div className="st-label">So với một cách cho mọi ảnh</div><div className="st-big">{signed(fixedGap.difference)} s</div><p>và ít lỗi hơn ({percent(primary.points.fixed_option.weighted_error_rate)})</p></div>}
      {manualGap && <div className="st-fact"><div className="st-label">So với gán từ đầu</div><div className="st-big">{signed(manualGap.difference, 0)} s</div><p>nhưng gán từ đầu ít lỗi hơn ({percent(primary.points.manual_only.weighted_error_rate)})</p></div>}
    </div>
    <div className="st-multiples" style={{ marginTop: 28 }}>{TARGETS.map(target => {
      const block = section.targets[target]
      return <div key={target} className="st-panel st-multiple" data-decision="correction">
        <h3><span>Mục tiêu ≤ {targetPercent(target)}{block.is_primary && <span className="st-dim" style={{ fontWeight: 500 }}> (chính)</span>}</span>
          <span className={block.points.proposed.meets_target ? 'st-pill good' : 'st-pill warn'}>{block.points.proposed.meets_target ? 'đạt' : 'không đạt'}</span></h3>
        <TradeOffPlot points={methodPoints(section, target)} target={Number(target)} height={240} maximumRate={Math.max(Number(target) * 2.2, 0.06)} labelRoom={64} />
      </div>
    })}</div>
    <p className="st-dim" style={{ fontSize: 13, marginTop: 10 }}>Trục ngang: lỗi còn lại. Trục dọc: giây mô phỏng mỗi ảnh. "Biết trước" là giới hạn khi biết nhãn chuẩn, không phải phương pháp dùng được.</p>
    <div className="st-note warn" style={{ marginTop: 24 }}><AlertTriangle size={16} />
      <span>Thời gian là mô phỏng, chưa đo với người gán nhãn thật. Tập final_test đã dùng ở V3/V4 nên không phải tập kiểm tra mới.</span></div>
  </>
}

function AiVsManual({ section, equal }: { section: QualitySection; equal: any }) {
  return <>
    <p className="st-claim">ALCE tốn ít giây hơn gán từ đầu ở cả ba mục tiêu. Khi so ở cùng chất lượng, lợi thế của nhãn AI giảm dần và đảo chiều ở 2%.</p>
    <Panel title="Kết quả khóa trên final_test" note={<>giây mỗi ảnh <Simulated /></>}>
      <table className="st-table">
        <thead><tr><th>Mục tiêu</th><th className="num">ALCE</th><th className="num">Gán từ đầu tất cả</th><th className="num">Chênh lệch</th></tr></thead>
        <tbody>{TARGETS.map(target => {
          const points = section.targets[target].points
          const difference = points.proposed.mean_workload - points.manual_only.mean_workload
          return <tr key={target} className={section.targets[target].is_primary ? 'is-highlight' : ''}>
            <td>≤ {targetPercent(target)}</td>
            <td className="num">{seconds(points.proposed.mean_workload)} <span className="st-dim">· {percent(points.proposed.weighted_error_rate)}</span></td>
            <td className="num">{seconds(points.manual_only.mean_workload)} <span className="st-dim">· {percent(points.manual_only.weighted_error_rate)}</span></td>
            <td className="num">{signed(difference, 0)} s ({signed((difference / points.manual_only.mean_workload) * 100, 0)}%)</td>
          </tr>
        })}</tbody>
      </table>
      <p className="st-dim" style={{ fontSize: 13, marginTop: 10 }}>Gán từ đầu dùng cấu hình khóa trên cal-B nên thường ít lỗi hơn mục tiêu. Hai cột không cùng chất lượng; phần dưới so sánh ở cùng chất lượng.</p>
    </Panel>
    {equal && <Panel title="Ở cùng chất lượng" note={<span className="st-pill">thăm dò · {equal.split}</span>}>
      <div className="st-facts" style={{ marginTop: 0 }}>{TARGETS.map(target => {
        const saving = equal.pooled_saving_uniform_review_vs_manual?.[target]
        const image = equal.per_image?.[target]
        return <div key={target} className="st-fact">
          <div className="st-label">Mục tiêu ≤ {targetPercent(target)}</div>
          <div className="st-big" style={{ color: saving < 0 ? 'var(--warn)' : undefined }}>{saving < 0 ? `+${fixed(-saving * 100, 0)}%` : `−${fixed(saving * 100, 0)}%`}</div>
          <p>{saving < 0 ? 'dùng nhãn AI tốn hơn gán từ đầu' : 'giây khi dùng nhãn AI so với gán từ đầu'}</p>
          {image && <p>gán từ đầu rẻ hơn ở {percent(image.share_manual_cheaper, 0)} ảnh</p>}
        </div>
      })}</div>
      <p className="st-dim" style={{ fontSize: 13, marginTop: 14 }}>Duyệt đều mọi ảnh so với gán từ đầu, mỗi bên lấy cấu hình rẻ nhất thực sự đạt cùng ngưỡng. Kết quả thăm dò trên estimator_val, không phải kết quả khóa.</p>
    </Panel>}
  </>
}

function Decisions({ section, calibration }: { section: QualitySection; calibration: any }) {
  const { target, setTarget } = useStudio()
  const block = section.targets[target]
  const shares = block.points.proposed.decision_shares
  const counts = shares ? Object.fromEntries(Object.entries(shares).map(([key, value]) => [key, Math.round((value ?? 0) * section.images)])) as Partial<Record<Decision, number>> : {}
  const groups: any[] = calibration?.targets?.[target]?.groups ?? []
  const quantiles = calibration?.targets?.[target]?.realized_per_image_rate_quantiles
  const data = groups.map((group, index) => ({ x: group.predicted_weighted_error_rate * 100, y: group.realized_weighted_error_rate * 100, index: index + 1, images: group.images }))
  const top = Math.ceil(Math.max(1, ...data.flatMap(point => [point.x, point.y])) * 1.1)
  const gaps: [string, string][] = [['proposed - best_single', 'ALCE so với một cách cho mọi ảnh'], ['proposed - manual_only', 'ALCE so với gán từ đầu tất cả'], ['oracle - best_single', 'Biết trước nhãn chuẩn so với một cách cho mọi ảnh']]
  return <>
    <div className="st-section-head" style={{ alignItems: 'flex-start' }}>
      <p className="st-claim" style={{ fontSize: 22 }}>ALCE chọn cách xử lý riêng cho từng ảnh và thu được {percent(block.share_of_oracle_saving_captured, 0)} phần tiết kiệm tối đa có thể có.</p>
      <TargetPicker value={target} onChange={setTarget} compact />
    </div>
    <Panel title={`ALCE chọn gì cho ${section.images.toLocaleString('vi-VN')} ảnh`}><div style={{ maxWidth: 720 }}><DecisionBar counts={counts} /></div>
      <p className="st-muted" style={{ fontSize: 14, marginTop: 12 }}>Nhận ra ảnh nên gán từ đầu: đúng {percent(block.manual_detection_vs_oracle.precision, 0)}, tìm được {percent(block.manual_detection_vs_oracle.recall, 0)} so với khi biết trước nhãn chuẩn.</p></Panel>
    <Panel title="Chênh lệch giây mỗi ảnh" note="khoảng tin cậy 95%, bootstrap cặp">
      <table className="st-table"><tbody>{gaps.map(([prefix, name]) => {
        const item = comparison(block, prefix)
        return item && <tr key={prefix}><td>{name}</td><td className="num"><b>{signed(item.difference)} s</b></td><td className="num st-muted">[{signed(item.ci95[0])}; {signed(item.ci95[1])}]</td></tr>
      })}</tbody></table>
    </Panel>
    {data.length > 0 && <Panel title="Lỗi dự đoán so với thực tế" note={<Tip text={`Thực tế = lỗi theo nhãn chuẩn sau khi mô phỏng phương án đã chọn, không phải annotation thật (${calibration.split}).`}>10 nhóm ảnh</Tip>}>
      <div className="st-chart" style={{ height: 260, maxWidth: 560 }}>
        <ResponsiveContainer>
          <ScatterChart margin={{ top: 10, right: 24, bottom: 22, left: 4 }}>
            <CartesianGrid vertical={false} />
            <XAxis type="number" dataKey="x" domain={[0, top]} tickFormatter={value => `${value}%`} axisLine={false} tickLine={false} label={{ value: 'lỗi dự đoán', position: 'insideBottomRight', offset: -12, fontSize: 12 }} />
            <YAxis type="number" dataKey="y" domain={[0, top]} tickFormatter={value => `${value}%`} axisLine={false} tickLine={false} width={44} />
            <ReferenceLine segment={[{ x: 0, y: 0 }, { x: top, y: top }]} stroke="var(--line-strong)" strokeDasharray="4 4" />
            <Tooltip cursor={false} isAnimationActive={false} content={({ active, payload }: any) => {
              const point = active && payload?.[0]?.payload
              return point ? <div className="st-chart-tooltip"><b>Nhóm {point.index}</b>dự đoán {fixed(point.x)}% · thực tế {fixed(point.y)}%<div className="st-muted">{point.images} ảnh</div></div> : null
            }} />
            <Scatter data={data} fill="var(--accent)" isAnimationActive={false} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <p className="st-dim" style={{ fontSize: 12.5 }}>Trục dọc: lỗi thực tế. Đường chéo: dự đoán đúng.</p>
      {quantiles && <p className="st-muted" style={{ fontSize: 14, marginTop: 6 }}>Từng ảnh lệch nhiều: một nửa số ảnh còn trên {percent(quantiles['0.5'])} lỗi, 10% ảnh trên {percent(quantiles['0.9'])}. Mục tiêu đúng cho cả tập, không cho từng ảnh.</p>}
    </Panel>}
    <Panel title="Chính sách P5 cũ (đường cơ sở)">
      <p className="st-muted" style={{ fontSize: 14 }}>Không có mục tiêu chất lượng: {seconds(block.points.p5_policy.mean_workload)} mỗi ảnh nhưng còn {percent(block.points.p5_policy.weighted_error_rate)} lỗi. Vì vậy V5 chuyển sang quyết định theo mục tiêu lỗi.</p>
    </Panel>
  </>
}

const CLASS_NAMES: Record<string, string> = { pedestrian: 'Người đi bộ', rider: 'Người lái', car: 'Ô tô', truck: 'Xe tải', bus: 'Xe buýt', train: 'Tàu', motorcycle: 'Xe máy', bicycle: 'Xe đạp', 'traffic light': 'Đèn giao thông', 'traffic sign': 'Biển báo' }
function Detector({ detector }: { detector: any }) {
  const rows = Object.keys(detector.fine_tuned.recall_by_class).map(name => ({
    label: CLASS_NAMES[name] ?? name, a: detector.pretrained.recall_by_class[name].recall, b: detector.fine_tuned.recall_by_class[name].recall,
    text: `${percent(detector.pretrained.recall_by_class[name].recall, 0)} → ${percent(detector.fine_tuned.recall_by_class[name].recall, 0)}`,
  })).sort((x, y) => y.b - x.b)
  return <>
    <p className="st-claim">Fine-tune trên BDD100K nâng tỉ lệ vật được phát hiện từ {percent(detector.pretrained.recall, 0)} lên {percent(detector.fine_tuned.recall, 0)}, độ chính xác {percent(detector.fine_tuned.precision, 0)}.</p>
    <Panel title="Tỉ lệ vật được phát hiện theo lớp" note={`${detector.images} ảnh final_test`}><Dumbbell rows={rows} maximum={1} before="pretrained" after="fine-tune BDD100K" /></Panel>
  </>
}

const EVENT_NAMES: Record<string, string> = { delete: 'Box thừa', relabel: 'Sai lớp', severe_resize_iou_below_050: 'Lệch khung nặng', duplicate: 'Box trùng' }
function Errors({ errors }: { errors: any }) {
  const rows = Object.keys(errors.lightgbm_hierarchical.per_event_auprc).map(key => ({
    label: EVENT_NAMES[key] ?? key, a: errors.confidence.per_event_auprc[key], b: errors.lightgbm_hierarchical.per_event_auprc[key],
    text: `${fixed(errors.confidence.per_event_auprc[key], 2)} → ${fixed(errors.lightgbm_hierarchical.per_event_auprc[key], 2)}`,
  }))
  return <>
    <p className="st-claim">LightGBM tìm box sai tốt hơn chỉ dùng độ tin cậy của YOLO (AUPRC {fixed(errors.confidence.macro_auprc_all, 2)} → {fixed(errors.lightgbm_hierarchical.macro_auprc_all, 2)}), nhưng vẫn thấp về tuyệt đối.</p>
    <Panel title="AUPRC theo loại lỗi" note={errors.split}><Dumbbell rows={rows} maximum={0.5} before="độ tin cậy YOLO" after="LightGBM phân tầng" /></Panel>
    <p className="st-dim" style={{ fontSize: 13, marginTop: 10 }}>Vì vậy trang phân tích ảnh tô box theo mức lỗi kỳ vọng liên tục, không khẳng định box nào chắc chắn sai.</p>
  </>
}

function Missing({ missing }: { missing: any }) {
  const methods = missing.final_test?.methods
  const rows = methods ? [
    { label: 'Mọi vật bị sót', key: 'all_missed' }, { label: 'Vật nhỏ', key: 'small' }, { label: 'Vật chỉ tìm được theo vùng', key: 'group_r_region_targets' },
  ].map(row => ({ label: row.label, a: methods.b1_only[row.key], b: methods.unified_regions[row.key], text: `${percent(methods.b1_only[row.key], 0)} → ${percent(methods.unified_regions[row.key], 0)}` })) : []
  return <>
    <p className="st-claim">Xem {percent(missing.area_budget, 0)} diện tích ảnh do ALCE chỉ ra tìm được {percent(methods?.unified_regions.all_missed ?? missing.estimator_val?.b1_plus_b2?.all_missed, 0)} số vật mà nhãn AI bỏ sót.</p>
    {rows.length > 0 && <Panel title={`Vật sót nằm trong ${percent(missing.area_budget, 0)} diện tích được chỉ ra`} note="final_test"><Dumbbell rows={rows} maximum={1} before="chỉ ứng viên yếu" after="ứng viên + vùng" /></Panel>}
  </>
}

function Effort({ effort, density }: { effort: any; density: any }) {
  const counts: number[][] = density?.counts ?? []
  const largest = Math.max(1, ...counts.flat())
  const bins = counts.length
  return <>
    <p className="st-claim">Mức hỏng của nhãn AI tách ảnh tốt và ảnh tệ rất rõ (AUROC {fixed(effort.good_bad_auroc.auroc, 2)}), nhưng xếp hạng từng ảnh chỉ ở mức vừa (Spearman {fixed(effort.effort_score.spearman, 2)}).</p>
    <div className="st-split" style={{ marginTop: 4 }}>
      {bins > 0 && <Panel title="Dự đoán so với thực tế" note={`${effort.effort_score.images.toLocaleString('vi-VN')} ảnh`}>
        <div style={{ display: 'grid', gridTemplateColumns: '22px 1fr', gap: 8, maxWidth: 400 }}>
          <span className="st-dim" style={{ fontSize: 12, writingMode: 'vertical-rl', transform: 'rotate(180deg)', textAlign: 'center' }}>thực tế, theo nhãn chuẩn</span>
          <div className="st-heat" style={{ gridTemplateColumns: `repeat(${bins}, 1fr)` }} role="img" aria-label="Phân bố mức hỏng dự đoán so với thực tế">
            {[...counts].reverse().map((row, r) => row.map((count, c) => <i key={`${r}-${c}`} title={`${count} ảnh`}
              style={{ background: count ? `color-mix(in srgb, var(--accent) ${Math.round(12 + 88 * Math.sqrt(count / largest))}%, var(--sunken))` : 'var(--sunken)' }} />))}
          </div>
          <span /><span className="st-dim" style={{ fontSize: 12, textAlign: 'center' }}>dự đoán (thang 0–1)</span>
        </div>
      </Panel>}
      <Panel title="Sai số">
        <table className="st-table"><tbody>
          <tr><td>Mức hỏng: sai số tuyệt đối trung bình</td><td className="num">{fixed(effort.effort_score.mae, 3)}</td></tr>
          <tr><td>Giây sửa mọi lỗi: sai số trung bình <Simulated /></td><td className="num">{seconds(effort.correction_seconds.mae)}</td></tr>
          <tr><td>Giây sửa mọi lỗi: Spearman</td><td className="num">{fixed(effort.correction_seconds.spearman, 2)}</td></tr>
          <tr><td>Ảnh tốt được xếp mức thấp</td><td className="num">{percent(effort.good_images_predicted_low?.original?.predicted_low_share, 0)}</td></tr>
        </tbody></table>
      </Panel>
    </div>
  </>
}

const ABLATION_NAMES: Record<string, string> = {
  hierarchical_vs_flat: 'LightGBM phân tầng thay vì phẳng', dinov3_head_a: 'Thêm DINOv3 cho lỗi box', dinov3_head_b1: 'Thêm DINOv3 cho ứng viên sót',
  dinov3_head_b2: 'Thêm DINOv3 cho vùng sót', count_image_lightgbm_vs_b1_plus_b2: 'Đếm vật sót bằng một mô hình ảnh', duplicate_rule: 'Luật box trùng',
}
const METRIC_NAMES: Record<string, string> = {
  macro_auprc: 'AUPRC lỗi box (cao hơn là tốt)', auprc: 'AUPRC ứng viên sót (cao hơn là tốt)',
  'cell_recall_at_0.1': 'Recall vùng ở 10% diện tích (cao hơn là tốt)', decision_objective_seconds: 'Mục tiêu quyết định P5, giây (thấp hơn là tốt)',
}
function Ablation({ rows }: { rows: any[] }) {
  const groups = [...new Set(rows.map(row => row.metric))]
  return <>
    <p className="st-claim">Chỉ giữ thay đổi có lợi rõ ràng. DINOv3 không giúp thêm, nên ALCE dùng đặc trưng thủ công.</p>
    {groups.map(metric => {
      const items = rows.filter(row => row.metric === metric)
      const span = Math.max(1e-6, ...items.flatMap(row => [Math.abs(row.comparison.ci95[0]), Math.abs(row.comparison.ci95[1]), Math.abs(row.comparison.difference)])) * 1.15
      const at = (value: number) => `${50 + (value / span) * 50}%`
      return <Panel key={metric} title={METRIC_NAMES[metric] ?? metric}>
        <div className="st-dumbbell">{items.map(row => <div key={row.key} className="st-dumbbell-row" style={{ gridTemplateColumns: '250px minmax(0, 1fr) 110px' }}>
          <span>{ABLATION_NAMES[row.key] ?? row.key}{!row.kept && <span className="st-dim"> · không giữ</span>}</span>
          <span className="lane" role="img" aria-label={`${ABLATION_NAMES[row.key] ?? row.key}: ${signed(row.comparison.difference, 4)}, khoảng tin cậy ${fixed(row.comparison.ci95[0], 4)} đến ${fixed(row.comparison.ci95[1], 4)}`}>
            <span className="rail" style={{ left: '50%', width: 1, top: 0, height: 22, background: 'var(--line-strong)' }} />
            <span className="rail" style={{ left: at(row.comparison.ci95[0]), width: `calc(${at(row.comparison.ci95[1])} - ${at(row.comparison.ci95[0])})`, background: 'var(--muted)' }} />
            <span className="b" style={{ left: at(row.comparison.difference), background: row.kept ? 'var(--accent)' : 'var(--dim)' }} />
          </span>
          <span className="value"><b>{signed(row.comparison.difference, Math.abs(row.comparison.difference) < 0.1 ? 4 : 2)}</b></span>
        </div>)}</div>
      </Panel>
    })}
    <p className="st-dim" style={{ fontSize: 13, marginTop: 10 }}>Chấm: chênh lệch so với cấu hình gốc. Vạch: khoảng tin cậy 95%. Đường dọc: không đổi.</p>
  </>
}

function Limits({ section, research }: { section: QualitySection | null; research: any }) {
  const items: [string, string][] = [
    ['Thời gian là mô phỏng', 'Mọi con số giây dùng mô hình chi phí với đơn giá và luật phát hiện giả định; chưa đo với người gán nhãn thật.'],
    ['final_test là holdout dùng lại', research.final_test_nature ?? 'Các phiên bản trước đã dùng tập này.'],
    ['Mục tiêu tính cho cả tập', 'Một ảnh hoặc một lô nhỏ có thể vượt mục tiêu; tham số được khóa để tập lớn đạt trung bình.'],
    ['Nhãn chuẩn BDD100K có nhiễu', 'Một phần "lỗi" là vật mà chính nhãn chuẩn bỏ sót.'],
    ['Ngoài BDD100K chưa được kiểm chứng', 'Ảnh có kích thước hoặc camera khác có thể làm ước lượng lệch.'],
  ]
  if (section) items.push(['Trạng thái đánh giá', section.final_test_status])
  return <>
    <p className="st-claim" style={{ marginBottom: 16 }}>Đọc mọi kết quả với các giới hạn sau.</p>
    {items.map(([title, text]) => <div key={title} className="st-limit"><AlertTriangle size={18} /><div><strong>{title}</strong><p>{text}</p></div></div>)}
  </>
}

export default function Research() {
  const [tab, setTab] = useState<Tab>('overview')
  const research = useQuery({ queryKey: ['research'], queryFn: api.research, staleTime: Infinity })
  if (research.isPending) return <div className="st-page"><Skeleton height={80} /><div style={{ height: 20 }} /><Skeleton height={420} /></div>
  if (research.error) return <div className="st-page"><Problem title="Không tải được kết quả nghiên cứu" message={research.error.message} retry={() => void research.refetch()} /></div>
  const data = research.data
  const section = data.quality_constrained
  const noSection = <Problem title="Chưa có kết quả đánh giá v5-qc" message="Chạy alce v5-qc-final rồi khởi động lại máy chủ." />
  const body: Record<Tab, () => ReactNode> = {
    overview: () => section ? <Overview section={section} /> : noSection,
    ai: () => section ? <AiVsManual section={section} equal={data.equal_quality} /> : noSection,
    decision: () => section ? <Decisions section={section} calibration={data.decision_calibration} /> : noSection,
    detector: () => data.detector ? <Detector detector={data.detector} /> : <Problem title="Chưa có kết quả detector" />,
    errors: () => data.object_errors ? <Errors errors={data.object_errors} /> : <Problem title="Chưa có kết quả lỗi box" />,
    missing: () => data.missing ? <Missing missing={data.missing} /> : <Problem title="Chưa có kết quả vật bị sót" />,
    effort: () => data.effort ? <Effort effort={data.effort} density={data.effort_density} /> : <Problem title="Chưa có kết quả ước lượng công sức" />,
    ablation: () => <Ablation rows={data.ablation?.rows ?? []} />,
    limits: () => <Limits section={section} research={data} />,
  }
  return <div className="st-research">
    <nav className="st-research-nav" aria-label="Phần kết quả">
      {TABS.map(item => <div key={item.key} style={{ display: 'contents' }}>
        {item.group !== undefined && (item.group ? <div className="group">{item.group}</div> : <hr />)}
        <button type="button" aria-current={tab === item.key} onClick={() => setTab(item.key)}><item.icon size={16} aria-hidden="true" />{item.name}</button>
      </div>)}
      {section && <div style={{ marginTop: 'auto', padding: 12, fontSize: 12.5 }} className="st-dim">{section.version}<br />{section.split}, {section.images.toLocaleString('vi-VN')} ảnh</div>}
    </nav>
    <div className="st-research-main" key={tab}>{body[tab]()}</div>
  </div>
}
