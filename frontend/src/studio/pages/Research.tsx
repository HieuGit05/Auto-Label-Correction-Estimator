/* eslint-disable @typescript-eslint/no-explicit-any */
import { useQuery } from '@tanstack/react-query'
import { AlertTriangle, ChevronRight, Table2, ScatterChart as ChartIcon } from 'lucide-react'
import { useState } from 'react'
import { CartesianGrid, LabelList, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { useStudio } from '../context'
import { decisionName, duration, fixed, percent, targetPercent } from '../format'
import type { Comparison, Decision, QualityPoint, QualitySection, Target } from '../types'
import { DecisionBar, Problem, Simulated, Skeleton, TargetPicker, Tip } from '../ui'

const POINTS: { key: keyof QualitySection['targets'][string]['points']; name: string; ours?: boolean; reference?: boolean }[] = [
  { key: 'proposed', name: 'ALCE', ours: true },
  { key: 'fixed_option', name: 'Một cách cho mọi ảnh' },
  { key: 'manual_only', name: 'Gán từ đầu tất cả' },
  { key: 'oracle', name: 'Biết trước nhãn thật', reference: true },
  { key: 'p5_policy', name: 'Chính sách P5 cũ' },
]
const signed = (value: number, digits = 1) => Math.abs(value) < 0.5 * 10 ** -digits ? '0' : `${value > 0 ? '+' : '−'}${fixed(Math.abs(value), digits)}`

function Mark(props: any) {
  const { cx, cy, payload } = props
  if (cx == null || cy == null) return null
  if (payload.ours) return <g><circle cx={cx} cy={cy} r={11} fill="var(--st-accent)" opacity={.18} /><circle cx={cx} cy={cy} r={7} fill="var(--st-accent)" stroke="var(--st-surface)" strokeWidth={2} /></g>
  if (payload.reference) return <circle cx={cx} cy={cy} r={6} fill="var(--st-surface)" stroke="var(--st-muted)" strokeWidth={2} strokeDasharray="3 2" />
  return <circle cx={cx} cy={cy} r={6} fill="var(--st-muted)" stroke="var(--st-surface)" strokeWidth={2} />
}

function ChartTip({ active, payload }: any) {
  const point = active && payload?.[0]?.payload
  if (!point) return null
  return <div className="st-chart-tooltip"><b>{point.name}</b>{duration(point.y)} mỗi ảnh · còn {fixed(point.x)}% lỗi{point.meets ? '' : ' · không đạt mục tiêu'}</div>
}

function TradeOff({ section, target }: { section: QualitySection; target: Target }) {
  const [table, setTable] = useState(false)
  const block = section.targets[target]
  type Row = { key: string; name: string; ours?: boolean; reference?: boolean; x: number; y: number; meets: boolean; critical: number }
  const data: Row[] = POINTS.filter(point => block.points[point.key]).map(point => {
    const value = block.points[point.key] as QualityPoint
    return { ...point, x: value.weighted_error_rate * 100, y: value.mean_workload, meets: value.meets_target, critical: value.critical_missed_per_image }
  })
  data.push({ key: 'unreviewed', name: 'Không duyệt', x: section.unreviewed_prelabels_weighted_error_rate * 100, y: 0, meets: false, critical: NaN })
  return <div>
    <div className="st-row" style={{ justifyContent: 'flex-end', marginBottom: 8 }}>
      <div className="st-segmented" role="group" aria-label="Kiểu hiển thị">
        <button type="button" aria-pressed={!table} onClick={() => setTable(false)}><ChartIcon size={15} /> Biểu đồ</button>
        <button type="button" aria-pressed={table} onClick={() => setTable(true)}><Table2 size={15} /> Bảng</button>
      </div>
    </div>
    {table ? <table className="st-table">
      <thead><tr><th>Cách làm</th><th className="num">Thời gian / ảnh</th><th className="num">Lỗi còn lại</th><th className="num">Vật quan trọng bị sót / ảnh</th><th>Mục tiêu</th></tr></thead>
      <tbody>{data.map(point => <tr key={point.key} className={point.ours ? 'is-highlight' : ''}>
        <td>{point.name}</td><td className="num">{duration(point.y)}</td><td className="num">{fixed(point.x)}%</td>
        <td className="num">{fixed(point.critical, 3)}</td><td>{point.key === 'unreviewed' ? '' : point.meets ? 'đạt' : 'không đạt'}</td>
      </tr>)}</tbody>
    </table>
      : <div className="st-chart" role="img" aria-label={data.map(point => `${point.name}: ${duration(point.y)}, ${fixed(point.x)}% lỗi`).join('; ')}>
        <ResponsiveContainer>
          <ScatterChart margin={{ top: 24, right: 110, bottom: 28, left: 12 }}>
            <CartesianGrid strokeDasharray="0" vertical={false} />
            <XAxis type="number" dataKey="x" domain={[0, 40]} ticks={[0, 5, 10, 20, 30, 40]} tickFormatter={value => `${value}%`} axisLine={false} tickLine={false}
              label={{ value: 'Lỗi còn lại sau xử lý (thấp hơn là tốt hơn)', position: 'insideBottom', offset: -16 }} />
            <YAxis type="number" dataKey="y" tickFormatter={value => `${value} s`} axisLine={false} tickLine={false} width={56}
              label={{ value: 'Giây mô phỏng / ảnh', angle: -90, position: 'insideLeft', offset: 4, style: { textAnchor: 'middle' } }} />
            <ReferenceLine x={Number(target) * 100} stroke="var(--st-accent)" strokeDasharray="4 4"
              label={{ value: `mục tiêu ${targetPercent(target)}`, position: 'top', fill: 'var(--st-accent)', fontSize: 13 }} />
            <Tooltip content={<ChartTip />} cursor={false} />
            <Scatter data={data} shape={Mark} isAnimationActive animationDuration={700}>
              <LabelList dataKey="name" position="right" offset={12} style={{ fill: 'var(--st-text)', fontSize: 13, fontWeight: 600 }} />
            </Scatter>
          </ScatterChart>
        </ResponsiveContainer>
      </div>}
  </div>
}

function Headline({ section, target }: { section: QualitySection; target: Target }) {
  const block = section.targets[target]
  const ours = block.points.proposed
  const versus = (key: string) => Object.entries(block.paired_workload_differences).find(([name]) => name.startsWith('proposed - ' + key))?.[1] as Comparison | undefined
  const fixedOption = versus('best_single'), manual = versus('manual_only')
  const interval = (item?: Comparison) => item ? `khoảng tin cậy 95%: ${signed(item.ci95[0])} đến ${signed(item.ci95[1])} s` : ''
  return <div className="st-figures">
    <div className="st-figure">
      <div className="label">Lỗi còn lại đạt được</div>
      <div className="value">{percent(ours.weighted_error_rate)}<small>mục tiêu ≤ {targetPercent(target)}</small></div>
      <div className="sub">từ {percent(section.unreviewed_prelabels_weighted_error_rate)} khi không duyệt</div>
    </div>
    <div className="st-figure">
      <div className="label">Thời gian mỗi ảnh <Simulated /></div>
      <div className="value">{duration(ours.mean_workload)}</div>
    </div>
    {fixedOption && <div className="st-figure">
      <div className="label">So với một cách cho mọi ảnh <Tip text={interval(fixedOption)} /></div>
      <div className="value">{signed(fixedOption.difference)}<small>s / ảnh</small></div>
      <div className="sub">lỗi còn lại {percent(block.points.fixed_option.weighted_error_rate)} so với {percent(ours.weighted_error_rate)}</div>
    </div>}
    {manual && <div className="st-figure">
      <div className="label">So với gán từ đầu <Tip text={interval(manual)} /></div>
      <div className="value">{signed(manual.difference, 0)}<small>s / ảnh</small></div>
      <div className="sub">nhưng gán từ đầu còn ít lỗi hơn: {percent(block.points.manual_only.weighted_error_rate)}</div>
    </div>}
  </div>
}

function Bars({ rows }: { rows: { label: string; value: number; ours?: boolean; text: string }[] }) {
  const maximum = Math.max(...rows.map(row => row.value)) || 1
  return <div className="st-bars">{rows.map(row => <div key={row.label} className={row.ours ? 'is-ours' : ''}>
    <span>{row.label}</span><span className="track"><i style={{ width: `${(row.value / maximum) * 100}%` }} /></span><span>{row.text}</span>
  </div>)}</div>
}

function Evidence({ research }: { research: Record<string, any> }) {
  const detector = research.detector, errors = research.object_errors, missing = research.missing?.estimator_val, effort = research.effort
  const ablation: any[] = research.ablation?.rows ?? []
  const ablationName: Record<string, string> = {
    hierarchical_vs_flat: 'LightGBM phân tầng thay vì phẳng', dinov3_head_a: 'Thêm DINOv3 cho lỗi box', dinov3_head_b1: 'Thêm DINOv3 cho vật sót (ứng viên)',
    dinov3_head_b2: 'Thêm DINOv3 cho vật sót (vùng)', count_image_lightgbm_vs_b1_plus_b2: 'Đếm vật sót bằng một mô hình ảnh', duplicate_rule: 'Luật box trùng',
  }
  return <div className="st-evidence">
    {detector && <div>
      <h3 style={{ fontSize: 17 }}>Nhãn AI ban đầu: YOLO26s</h3>
      <p className="st-big" style={{ marginTop: 10 }}>{fixed(detector.fine_tuned.f1 * 100, 0)}<small> F1 sau fine-tune</small></p>
      <Bars rows={[
        { label: 'Fine-tune BDD100K', value: detector.fine_tuned.recall, ours: true, text: percent(detector.fine_tuned.recall, 0) },
        { label: 'Pretrained', value: detector.pretrained.recall, text: percent(detector.pretrained.recall, 0) },
      ]} />
      <p className="st-dim" style={{ fontSize: 13, marginTop: 8 }}>Tỉ lệ vật được phát hiện (recall) · {detector.images} ảnh</p>
    </div>}
    {errors && <div>
      <h3 style={{ fontSize: 17 }}>Tìm box sai: LightGBM</h3>
      <p className="st-big" style={{ marginTop: 10 }}>×{fixed(errors.lightgbm_hierarchical.macro_auprc_all / errors.confidence.macro_auprc_all, 1)}<small> so với chỉ dùng độ tin cậy</small></p>
      <Bars rows={[
        { label: 'LightGBM', value: errors.lightgbm_hierarchical.macro_auprc_all, ours: true, text: fixed(errors.lightgbm_hierarchical.macro_auprc_all, 2) },
        { label: 'Độ tin cậy YOLO', value: errors.confidence.macro_auprc_all, text: fixed(errors.confidence.macro_auprc_all, 2) },
      ]} />
      <p className="st-dim" style={{ fontSize: 13, marginTop: 8 }}>Macro AUPRC, thấp về tuyệt đối: còn nhiều box sai chưa chỉ ra được</p>
    </div>}
    {missing && <div>
      <h3 style={{ fontSize: 17 }}>Tìm vật bị sót</h3>
      <p className="st-big" style={{ marginTop: 10 }}>{percent(missing.b1_plus_b2.all_missed, 0)}<small> vật sót trong 10% diện tích chỉ ra</small></p>
      <Bars rows={[
        { label: 'Ứng viên + vùng', value: missing.b1_plus_b2.all_missed, ours: true, text: percent(missing.b1_plus_b2.all_missed, 0) },
        { label: 'Chỉ ứng viên', value: missing.b1_only.all_missed, text: percent(missing.b1_only.all_missed, 0) },
      ]} />
    </div>}
    {effort && <div>
      <h3 style={{ fontSize: 17 }}>Ước lượng công sửa</h3>
      <p className="st-big" style={{ marginTop: 10 }}>{fixed(effort.good_bad_auroc.auroc, 2)}<small> AUROC tách ảnh tốt / tệ</small></p>
      <p className="st-muted" style={{ fontSize: 14, marginTop: 10 }}>Xếp hạng từng ảnh chỉ ở mức vừa (Spearman {fixed(effort.effort_score.spearman, 2)}); sai số trung bình {duration(effort.correction_seconds.mae)} mỗi ảnh.</p>
    </div>}
    {ablation.length > 0 && <div style={{ gridColumn: '1 / -1' }}>
      <h3 style={{ fontSize: 17, marginBottom: 8 }}>Ablation</h3>
      <table className="st-table">
        <thead><tr><th>Thay đổi</th><th>Chỉ số</th><th className="num">Chênh lệch</th><th className="num">Khoảng tin cậy 95%</th><th>Giữ lại</th></tr></thead>
        <tbody>{ablation.map(row => <tr key={row.key}>
          <td>{ablationName[row.key] ?? row.key}</td><td className="st-muted">{row.metric}</td>
          <td className="num">{signed(row.comparison.difference, 4)}</td><td className="num st-muted">[{fixed(row.comparison.ci95[0], 4)}; {fixed(row.comparison.ci95[1], 4)}]</td>
          <td>{row.kept ? 'có' : 'không'}</td>
        </tr>)}</tbody>
      </table>
    </div>}
  </div>
}

export default function Research() {
  const { target, setTarget } = useStudio()
  const research = useQuery({ queryKey: ['research'], queryFn: api.research, staleTime: Infinity })
  if (research.isPending) return <><Skeleton height={80} /><div style={{ height: 20 }} /><Skeleton height={420} /></>
  if (research.error) return <Problem title="Không tải được kết quả nghiên cứu" message={research.error.message} retry={() => void research.refetch()} />
  const section = research.data.quality_constrained
  const block = section?.targets[target]
  const shares = block?.points.proposed.decision_shares
  const counts = shares ? Object.fromEntries(Object.entries(shares).map(([key, value]) => [key, Math.round((value ?? 0) * section!.images)])) as Partial<Record<Decision, number>> : null

  return <>
    <div className="st-page-head">
      <div><h1>Kết quả nghiên cứu</h1>{section && <p>{section.images.toLocaleString('vi-VN')} ảnh BDD100K · phương pháp khóa trước khi đánh giá</p>}</div>
      <TargetPicker value={target} onChange={setTarget} />
    </div>

    <p className="st-note warn" style={{ marginBottom: 28 }}><AlertTriangle size={16} />
      <span><strong style={{ color: 'var(--st-text)' }}>Đọc kết quả với hai giới hạn: </strong>thời gian là mô phỏng, chưa đối chiếu với người gán nhãn thật; tập final_test đã được dùng ở các phiên bản trước nên không phải tập kiểm tra hoàn toàn mới.</span></p>

    {!section || !block ? <Problem title="Chưa có kết quả đánh giá v5-qc" message="Chạy alce v5-qc-final rồi khởi động lại máy chủ." /> : <>
      <Headline section={section} target={target} />
      <section className="st-section" aria-labelledby="tradeoff"><h2 id="tradeoff">Thời gian và chất lượng</h2><TradeOff section={section} target={target} /></section>
      {counts && <section className="st-section" aria-labelledby="split"><h2 id="split">ALCE chọn gì cho {section.images.toLocaleString('vi-VN')} ảnh</h2>
        <div style={{ maxWidth: 760 }}><DecisionBar counts={counts} /></div>
        <p className="st-muted" style={{ fontSize: 14.5, marginTop: 14, maxWidth: 760 }}>
          ALCE thu được {percent(block.share_of_oracle_saving_captured, 0)} phần tiết kiệm tối đa có thể có nếu biết trước nhãn thật.
          {' '}Nhận ra ảnh nên {decisionName.manual_annotation.toLowerCase()}: đúng {percent(block.manual_detection_vs_oracle.precision, 0)}, tìm được {percent(block.manual_detection_vs_oracle.recall, 0)}.
        </p>
      </section>}
    </>}

    <section className="st-section" aria-labelledby="evidence"><h2 id="evidence">Từng thành phần</h2><Evidence research={research.data} /></section>

    <section className="st-section">
      <details className="st-details">
        <summary><ChevronRight size={17} /> Chính sách P5 cũ (đường cơ sở)</summary>
        <div><p className="st-muted" style={{ fontSize: 14.5, maxWidth: 760 }}>
          P5 tối thiểu hóa thời gian cộng phạt lỗi mà không có mục tiêu chất lượng: nhanh ({duration(block?.points.p5_policy.mean_workload)} mỗi ảnh) nhưng còn {percent(block?.points.p5_policy.weighted_error_rate)} lỗi. Vì vậy V5 chuyển sang quyết định theo mục tiêu chất lượng.
        </p></div>
      </details>
      <details className="st-details">
        <summary><ChevronRight size={17} /> Giới hạn khác</summary>
        <div><ul className="st-limitations">
          <li><strong>Mô hình chi phí</strong> dùng đơn giá và luật phát hiện giả định; kết luận về thời gian chỉ đúng trong mô hình đó.</li>
          <li><strong>Mục tiêu theo lô:</strong> một ảnh hoặc một lô nhỏ có thể vượt mục tiêu.</li>
          <li><strong>Nhãn thật BDD100K có nhiễu:</strong> một phần “lỗi” là vật mà chính nhãn thật bỏ sót.</li>
          <li><strong>Ảnh ngoài BDD100K</strong> (kích thước, camera khác) chưa được kiểm chứng.</li>
          {section && <li><strong>Trạng thái final_test:</strong> {section.final_test_status}</li>}
        </ul></div>
      </details>
    </section>
  </>
}
