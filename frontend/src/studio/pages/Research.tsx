/* eslint-disable @typescript-eslint/no-explicit-any */
// Research page of the approved design: two tabs (Tổng quan, Thực nghiệm). Every number is read from
// /v5/research (locked v5-qc final evaluation and frozen P2–P5 evidence); nothing is recomputed or tuned here.
import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { api } from '../api'
import { fixed } from '../format'
import { Problem, Skeleton, TargetSeg, signed, targetLabel } from '../kit'
import { TARGETS, type Target } from '../types'

const pc = (value: number, digits = 1) => `${fixed(value * 100, digits)}%`
const at = (value: number, low: number, high: number) => `${(value - low) / (high - low) * 100}%`
const integer = (value: number) => Math.round(value).toLocaleString('vi-VN')
const FIXED_DIFFERENCE = 'proposed - best_single_option_from_cal_b'
const METHODS: [string, string, string][] = [
  ['proposed', 'ALCE', 'background:var(--acc)'], ['fixed_option', 'Một phương án cho mọi ảnh', 'background:var(--muted2)'],
  ['manual_only', 'Gán từ đầu toàn bộ', 'background:var(--man)'], ['oracle', 'Oracle', 'border:1.5px dashed var(--t2);background:var(--faint)'],
]
const DECISIONS: [string, string, string][] = [['quick_review', 'Duyệt nhanh', 'var(--quick)'], ['correction', 'Chỉnh sửa', 'var(--corr)'], ['manual_annotation', 'Gán từ đầu', 'var(--man)']]
const css = (text: string) => Object.fromEntries(text.split(';').filter(Boolean).map(rule => {
  const [key, ...value] = rule.split(':')
  return [key.trim().replace(/-([a-z])/g, (_, letter) => letter.toUpperCase()), value.join(':').trim()]
})) as React.CSSProperties
const NOTES: [string, string][] = [
  ['Giây mô phỏng', 'Không có số đo thời gian gán nhãn thật'], ['Holdout dùng lại', 'final_test đã dùng trước khi chốt phương pháp'],
  ['Mục tiêu theo tập', 'Đúng cho trung bình, không cho từng ảnh'], ['Nhãn chuẩn có nhiễu', 'Lỗi theo nhãn chuẩn cũng có sai số'], ['Chỉ BDD100K', 'Chưa kiểm chứng trên dữ liệu khác'],
]

function Overview({ research, target, setTarget }: { research: any; target: Target; setTarget: (target: Target) => void }) {
  const [hover, setHover] = useState<string | null>(null)
  const [highlight, setHighlight] = useState<number | null>(null)
  const quality = research.quality_constrained
  const unreviewed: number = quality.unreviewed_prelabels_weighted_error_rate
  const images = integer(quality.images)
  const block = quality.targets[target], points = block.points
  const proposed = points.proposed, fixedOption = points.fixed_option
  const difference = block.paired_workload_differences[FIXED_DIFFERENCE]
  const targetValue = Number(target)

  // Decision donut: conic gradient with thin background separators.
  let start = 0
  const stops: string[] = []
  const mix = DECISIONS.map(([key, label, color]) => ({ label, color, share: proposed.decision_shares?.[key] ?? 0 }))
  mix.forEach(item => {
    const from = start * 100, to = (start + item.share) * 100
    if (item.share > 0) { stops.push(`${item.color} ${from}% ${to}%`); if (item.share < 0.999) stops.push(`var(--bg) ${to - 0.35}% ${to}%`) }
    start += item.share
  })

  const yMax = 320
  const eligible = ['proposed', 'fixed_option', 'manual_only', 'p5_policy'].filter(method => points[method].meets_target)
  const best = (key: string) => eligible.reduce((winner, method) => points[method][key] < points[winner][key] ? method : winner, eligible[0])
  const bestWorkload = best('mean_workload'), bestError = best('weighted_error_rate'), bestCritical = best('critical_missed_per_image')
  const good: React.CSSProperties = { color: 'var(--ok)', fontWeight: 600 }
  const equal = research.equal_quality
  const low = -0.5, high = 0.25

  return <>
    <section className="sec" style={{ borderTop: 0, paddingTop: 32 }}>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4,minmax(0,1fr))' }}>
        <div className="kpi"><span className="cap">Lỗi còn lại</span><span className="t-m1">{pc(proposed.weighted_error_rate, 2)}</span><span className="cap nw">từ {pc(unreviewed)} của nhãn AI</span>
          <span className="nw" style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, color: proposed.meets_target ? 'var(--ok)' : 'var(--warn)' }}>
            <span style={{ width: 8, height: 8, borderRadius: '50%', background: 'currentColor' }} />{proposed.meets_target ? 'Đạt mục tiêu ' : 'Chưa đạt '}{targetLabel(target)}</span></div>
        <div className="kpi"><span className="cap">Công sức mỗi ảnh</span><span className="t-m1">{fixed(proposed.mean_workload)}<span className="unit">s</span></span><span className="cap nw">giây mô phỏng</span></div>
        <div className="kpi"><span className="cap">So với một phương án cho mọi ảnh</span><span className="t-m1">{signed(difference.difference)}<span className="unit">s</span></span>
          <span className="cap nw">{signed(difference.difference / fixedOption.mean_workload * 100)}% mỗi ảnh</span><span className="cap nw">CI 95%: {signed(difference.ci95[0])} đến {signed(difference.ci95[1])} s</span></div>
        <div className="kpi"><span className="cap">Tập đánh giá</span><span className="t-m1">{images}</span><span className="cap nw">ảnh {quality.split}</span></div>
      </div>
    </section>

    <section className="sec">
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0,1.35fr) minmax(0,1fr)', gap: 72 }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          <div className="sh"><h2 className="h2">Chất lượng nhãn</h2><span className="cap">tỉ lệ lỗi có trọng số theo nhãn chuẩn</span></div>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: 12 }}><span className="t-m2">−{fixed((1 - proposed.weighted_error_rate / unreviewed) * 100, 0)}%</span><span className="cap">lỗi giảm tương đối</span></div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 18, position: 'relative' }}>
            {([['Nhãn AI ban đầu', unreviewed, 'var(--muted)', 1], ['Sau ALCE', proposed.weighted_error_rate, 'var(--acc)', 2]] as const).map(([label, value, color, digits]) =>
              <div key={label} style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={{ display: 'flex', alignItems: 'baseline' }}><span style={{ fontSize: 14 }}>{label}</span><span className="nw" style={{ marginLeft: 'auto', fontSize: 20, lineHeight: '24px', fontWeight: 600 }}>{pc(value, digits)}</span></div>
                <div style={{ position: 'relative', height: 32, borderRadius: 4, background: 'var(--raised)' }} role="img" aria-label={`${label}: ${pc(value, digits)}`}>
                  <div className="bar" style={{ position: 'absolute', left: 0, top: 0, bottom: 0, borderRadius: 4, background: color, width: at(value, 0, 0.4) }} />
                  <div style={{ position: 'absolute', top: -4, bottom: -4, width: 0, borderLeft: '1.5px dashed var(--t1)', left: at(targetValue, 0, 0.4), transition: 'left .25s' }} />
                </div>
              </div>)}
            <div style={{ position: 'relative', height: 16 }}><span className="ax" style={{ transform: 'translateX(-50%)', color: 'var(--t1)', left: at(targetValue, 0, 0.4) }}>mục tiêu {targetLabel(target)}</span><span className="ax" style={{ right: 0 }}>40%</span></div>
          </div>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          <div className="sh"><h2 className="h2">Quyết định</h2><span className="cap">{images} ảnh</span></div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 36 }}>
            <div role="img" aria-label={'Phân bố quyết định: ' + mix.map(item => `${item.label} ${pc(item.share)}`).join(', ')}
              style={{ position: 'relative', width: 196, height: 196, flex: '0 0 196px', borderRadius: '50%', transition: 'background .3s', background: `conic-gradient(${stops.join(',')})` }}>
              <div style={{ position: 'absolute', inset: 30, borderRadius: '50%', background: 'var(--bg)', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}><span className="t-m2">{images}</span><span className="cap">ảnh</span></div>
            </div>
            <div style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
              {mix.map(item => <div key={item.label} className="nw" style={{ display: 'grid', gridTemplateColumns: '12px minmax(0,1fr) auto', columnGap: 10, alignItems: 'baseline', padding: '10px 0', borderBottom: '1px solid var(--line)' }}>
                <span className="sw" style={{ width: 10, height: 10, alignSelf: 'center', background: item.color }} /><span style={{ fontSize: 14 }}>{item.label}</span>
                <span style={{ fontSize: 20, lineHeight: '24px', fontWeight: 600 }}>{pc(item.share, item.share > 0 && item.share < 0.001 ? 2 : 1)}</span>
                <span /><span className="cap">{integer(item.share * quality.images)} ảnh</span><span />
              </div>)}
            </div>
          </div>
        </div>
      </div>
    </section>

    <section className="sec">
      <div className="sh"><h2 className="h2">Công sức ở ba mục tiêu</h2><span className="cap">giây mô phỏng mỗi ảnh, lỗi còn lại ghi dưới cột</span>
        <div style={{ marginLeft: 'auto', display: 'flex', gap: 20 }}>{METHODS.map(([, label, swatch], index) =>
          <span key={label} className="lg" onMouseEnter={() => setHighlight(index)} onMouseLeave={() => setHighlight(null)} style={{ cursor: 'default', opacity: highlight !== null && highlight !== index ? 0.35 : 1 }}>
            <span className="sw" style={css(swatch)} />{index === 3 ? 'Oracle, cận dưới' : label}</span>)}</div></div>
      <div style={{ display: 'flex', gap: 12 }}>
        <div style={{ position: 'relative', width: 44, height: 280, flex: '0 0 44px' }}>{[0, 80, 160, 240, 320].map(value => <span key={value} className="ax" style={{ right: 6, transform: 'translateY(50%)', bottom: at(value, 0, yMax) }}>{value} s</span>)}</div>
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
          <div style={{ position: 'relative', height: 280 }}>
            {[0, 80, 160, 240, 320].map(value => <div key={value} style={{ position: 'absolute', left: 0, right: 0, height: 1, background: 'var(--line)', bottom: at(value, 0, yMax) }} />)}
            <div style={{ position: 'absolute', inset: 0, display: 'flex', gap: 24 }}>
              {TARGETS.map(key => { const group = quality.targets[key].points, on = key === target
                return <div key={key} className="grp" role="button" tabIndex={0} aria-label={`Chọn mục tiêu ${targetLabel(key)}`} aria-pressed={on} onClick={() => setTarget(key)}
                  onKeyDown={event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); setTarget(key) } }} style={on ? { background: 'var(--acc-faint)' } : undefined}>
                  {METHODS.map(([method, name, swatch], index) => { const point = group[method], id = key + index, height = at(Math.min(point.mean_workload, yMax), 0, yMax)
                    return <div key={method} className="col" onMouseEnter={() => setHover(id)} onMouseLeave={() => setHover(null)}
                      style={{ opacity: highlight !== null && highlight !== index ? 0.25 : on || highlight !== null ? 1 : 0.55 }}>
                      {hover === id && <div className="tip" style={{ ...(index === 3 ? { right: 'calc(100% + 10px)' } : { left: 'calc(100% + 10px)' }), bottom: `max(0px, calc(${height} - 96px))` }}>
                        <span style={{ fontWeight: 600 }}>{name}</span><span>{fixed(point.mean_workload)} s mỗi ảnh</span><span>Lỗi còn lại {pc(point.weighted_error_rate, 2)}</span>
                        <span style={{ color: 'var(--t2)' }}>{index === 3 ? 'Biết trước nhãn chuẩn' : (point.meets_target ? 'Đạt mục tiêu ' : 'Không đạt ') + targetLabel(key)}</span></div>}
                      <span className="cv" style={{ fontSize: 13, lineHeight: '16px', fontWeight: 600, bottom: `calc(${height} + 6px)` }}>{fixed(point.mean_workload, 0)}</span>
                      <div className="bar" style={{ borderRadius: '4px 4px 0 0', boxSizing: 'border-box', transition: 'height .3s', ...css(swatch), height }} />
                    </div> })}
                </div> })}
            </div>
          </div>
          <div style={{ display: 'flex', gap: 24, borderTop: '1px solid var(--line2)', paddingTop: 8 }}>
            {TARGETS.map(key => { const group = quality.targets[key].points, on = key === target
              return <div key={key} style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 8 }}>
                <div style={{ display: 'flex', gap: 8 }}>{METHODS.map(([method], index) => <span key={method} className="nw" style={{ width: 46, textAlign: 'center', fontSize: 13, color: 'var(--t2)', transition: 'opacity .15s',
                  opacity: highlight !== null && highlight !== index ? 0.25 : on || highlight !== null ? 1 : 0.55 }}>{pc(group[method].weighted_error_rate, 2)}</span>)}</div>
                <span className="nw" style={{ fontSize: 16, lineHeight: '22px', fontWeight: 600, color: on ? undefined : 'var(--t2)' }}>{targetLabel(key)}</span>
              </div> })}
          </div>
        </div>
      </div>
    </section>

    <section className="sec">
      <div className="sh"><h2 className="h2">Bảng kết quả</h2><span className="cap">mục tiêu {targetLabel(target)}, trung bình trên {images} ảnh</span></div>
      <table className="tbl">
        <thead><tr><th>Phương pháp</th><th>Giây mỗi ảnh</th><th>Lỗi còn lại</th><th>Vật quan trọng bị sót mỗi ảnh</th><th>Mục tiêu</th><th>So với một phương án cho mọi ảnh</th></tr></thead>
        <tbody>{([['proposed', 'ALCE', '', 'background:var(--acc)'], ['fixed_option', 'Một phương án cho mọi ảnh', '', 'background:var(--muted2)'], ['manual_only', 'Gán từ đầu toàn bộ', '', 'background:var(--man)'],
          ['oracle', 'Oracle', 'cận dưới lý thuyết', 'border:1.5px dashed var(--t2)'], ['p5_policy', 'Quy tắc P5', 'baseline cũ', 'background:var(--ring)']] as const).map(([method, name, sub, swatch]) => {
          const point = points[method]
          return <tr key={method} className={method === 'proposed' ? 'hl' : ''}>
            <td><span className="nw" style={{ display: 'inline-flex', alignItems: 'center', gap: 10 }}><span className="sw" style={css(swatch)} />
              <span style={method === 'proposed' ? { fontWeight: 600 } : method === 'oracle' || method === 'p5_policy' ? { color: 'var(--t2)' } : undefined}>{name}</span><span className="cap">{sub}</span></span></td>
            <td style={method === bestWorkload ? good : undefined}>{fixed(point.mean_workload)} s</td>
            <td style={method === bestError ? good : undefined}>{pc(point.weighted_error_rate, 2)}</td>
            <td style={method === bestCritical ? good : undefined}>{fixed(point.critical_missed_per_image, 3)}</td>
            <td><span style={{ display: 'inline-flex', alignItems: 'center', gap: 8, color: point.meets_target ? 'var(--t2)' : 'var(--warn)' }}><span style={{ width: 7, height: 7, borderRadius: '50%', background: 'currentColor' }} />{point.meets_target ? 'Đạt' : 'Không đạt'}</span></td>
            <td style={{ color: 'var(--t2)' }}>{method === 'fixed_option' ? 'tham chiếu' : `${signed(point.mean_workload - fixedOption.mean_workload)} s`}</td>
          </tr> })}</tbody>
      </table>
      <p className="note">Màu xanh: giá trị tốt nhất trong các phương pháp đạt mục tiêu, không tính Oracle. Oracle biết trước nhãn chuẩn nên chỉ là cận dưới lý thuyết.</p>
    </section>

    {equal && <section className="sec">
      <div className="sh"><h2 className="h2">Khi nào nên dùng nhãn AI</h2><span className="nw" style={{ display: 'inline-flex', alignItems: 'center', height: 24, padding: '0 10px', borderRadius: 6, fontSize: 12, fontWeight: 500, background: 'var(--raised)', color: 'var(--t2)' }}>Đánh giá khám phá, {equal.split}</span></div>
      <div style={{ display: 'grid', gridTemplateColumns: '72px minmax(0,1.5fr) 200px minmax(0,1fr)', columnGap: 32, alignItems: 'center' }}>
        <span /><span className="cap">Công sức sửa nhãn AI so với gán từ đầu</span><span className="cap nw" style={{ textAlign: 'right' }}>Lỗi đạt được, AI / từ đầu</span><span className="cap">Ảnh mà gán từ đầu rẻ hơn</span>
        {TARGETS.map(key => { const value = -equal.pooled_saving_uniform_review_vs_manual[key], negative = value < 0, color = negative ? 'var(--corr)' : 'var(--man)', share = equal.per_image[key].share_manual_cheaper
          return [
            <span key={key + 't'} className="nw" style={{ fontSize: 20, lineHeight: '56px', fontWeight: 600 }}>{targetLabel(key)}</span>,
            <div key={key + 'b'} style={{ display: 'flex', alignItems: 'center', gap: 16, height: 56 }}>
              <div style={{ flex: 1, position: 'relative', height: 56 }}><div style={{ position: 'absolute', top: 6, bottom: 6, width: 1, background: 'var(--line2)', left: at(0, low, high) }} />
                <div className="bar" style={{ position: 'absolute', top: 16, height: 24, borderRadius: 3, background: color, left: negative ? at(value, low, high) : at(0, low, high), width: `${Math.abs(value) / (high - low) * 100}%` }} /></div>
              <span className="nw" style={{ flex: '0 0 64px', textAlign: 'right', fontSize: 20, fontWeight: 600, color }}>{signed(value * 100, 0)}%</span>
            </div>,
            <span key={key + 'r'} className="nw" style={{ textAlign: 'right', fontSize: 15 }}>{pc(equal.frontier.uniform_review[key].weighted_error_rate)} / {pc(equal.frontier.manual[key].weighted_error_rate)}</span>,
            <div key={key + 's'} style={{ display: 'flex', alignItems: 'center', gap: 14 }}><div style={{ flex: 1, height: 10, borderRadius: 5, background: 'var(--raised)', position: 'relative' }}>
              <div className="bar" style={{ position: 'absolute', left: 0, top: 0, bottom: 0, borderRadius: 5, background: 'var(--man)', width: `${share * 100}%` }} /></div>
              <span className="nw" style={{ flex: '0 0 40px', textAlign: 'right', fontSize: 16, fontWeight: 600 }}>{fixed(share * 100, 0)}%</span></div>,
          ] })}
      </div>
      <div style={{ display: 'flex', gap: 24, alignItems: 'center' }}><span className="lg"><span className="sw" style={{ background: 'var(--corr)' }} />Sửa nhãn AI rẻ hơn</span><span className="lg"><span className="sw" style={{ background: 'var(--man)' }} />Gán từ đầu rẻ hơn</span></div>
      <p className="note">Mỗi cách lấy phương án rẻ nhất đạt cùng mục tiêu, nên lỗi thực tế đạt được khác nhau. Kết quả này thuộc đánh giá khám phá, tách khỏi protocol cuối trên final_test ở trên.</p>
    </section>}
  </>
}

/** "Recall tăng ở 8/10 lớp. Motorcycle giảm nhẹ; train chỉ có 1 vật trong mẫu nên không kết luận được." from the data. */
function detectorNote(rows: [string, number, number, number][]) {
  const up = rows.filter(([, before, after]) => Math.round(after * 100) > Math.round(before * 100)).length
  const down = rows.filter(([, before, after, count]) => count >= 5 && Math.round(after * 100) < Math.round(before * 100)).map(([name]) => name)
  const small = rows.filter(([, , , count]) => count < 5)
  const parts = [down.length ? `${down.join(', ')} giảm nhẹ` : '', ...small.map(([name, , , count]) => `${name} chỉ có ${count} vật trong mẫu nên không kết luận được`)].filter(Boolean)
  const tail = parts.join('; ')
  return `Recall tăng ở ${up}/${rows.length} lớp.` + (tail ? ` ${tail.charAt(0).toUpperCase()}${tail.slice(1)}.` : '')
}

function Experiments({ research }: { research: any }) {
  const [calibrationTarget, setCalibrationTarget] = useState<Target>('0.05')
  const detector = research.detector
  const classes: [string, number, number, number][] = Object.keys(detector.fine_tuned.recall_by_class).map(name =>
    [name, detector.pretrained.recall_by_class[name].recall, detector.fine_tuned.recall_by_class[name].recall, detector.fine_tuned.recall_by_class[name].ground_truth])
  const sorted = [...classes].sort((a, b) => b[2] - a[2] || b[3] - a[3])
  const kpis = [
    ...(['recall', 'precision'] as const).map(key => ({ label: key === 'recall' ? 'Recall' : 'Precision', value: pc(detector.fine_tuned[key]), from: pc(detector.pretrained[key]), delta: `${signed((detector.fine_tuned[key] - detector.pretrained[key]) * 100)} điểm` })),
    { label: 'F1', value: fixed(detector.fine_tuned.f1, 2), from: fixed(detector.pretrained.f1, 2), delta: signed(detector.fine_tuned.f1 - detector.pretrained.f1, 2) },
  ]
  const grid = '110px 56px minmax(0,1fr) 92px 44px'

  const errors = research.object_errors, errorMax = 0.4
  const errorGroups: [string, string][] = [['duplicate', 'Trùng lặp'], ['delete', 'Box thừa'], ['severe_resize_iou_below_050', 'Lệch khung nặng'], ['relabel', 'Sai lớp']]
  const confidence = errors.confidence.per_event_auprc, lightgbm = errors.lightgbm_hierarchical.per_event_auprc

  const missing = research.missing, methods = missing.final_test.methods
  const missingMethods: [string, string, string][] = [['b1_only', 'Chỉ ứng viên', 'var(--muted2)'], ['b2_regions_only', 'Chỉ vùng', 'var(--muted3)'], ['unified_regions', 'Ứng viên và vùng', 'var(--acc)']]

  const effort = research.effort, density: number[][] = research.effort_density.counts, edges: number[] = research.effort_density.edges
  const maxCount = Math.max(1, ...density.flat())
  const cells: { background: string; title: string }[] = []
  for (let row = density.length - 1; row >= 0; row--) for (let column = 0; column < density[row].length; column++) {
    const count = density[row][column]
    cells.push({ background: count ? `color-mix(in srgb, var(--acc) ${(100 * (0.1 + 0.9 * Math.sqrt(count / maxCount))).toFixed(0)}%, transparent)` : 'var(--faint)', title: `${count} ảnh` })
  }
  const edgeLow = edges[0], edgeHigh = edges[edges.length - 1]
  const effortTicks = [0, 0.25, 0.5, 0.75, 1].map(step => edgeLow + step * (edgeHigh - edgeLow))

  const calibration = research.decision_calibration.targets[calibrationTarget]
  const groups: { predicted_weighted_error_rate: number; realized_weighted_error_rate: number; predicted_mean_workload: number; realized_mean_workload: number; images: number }[] = calibration.groups
  const scatter = (title: string, xs: number[], ys: number[], step: number, format: (value: number) => string, unit: (value: number) => string, zero = false) => {
    const all = [...xs, ...ys]
    const low = zero ? 0 : Math.floor(Math.min(...all) / step) * step
    let high = Math.ceil(Math.max(...all) / step) * step
    const count = Math.round((high - low) / step), every = Math.ceil(count / 5)
    high = low + Math.ceil(count / every) * every * step
    const ticks: { position: string; label: string }[] = []
    for (let value = low; value <= high + 1e-9; value += step * every) ticks.push({ position: at(value, low, high), label: format(value) })
    return { title, ticks, points: xs.map((x, index) => ({ x: at(x, low, high), y: at(ys[index], low, high), title: `dự đoán ${unit(x)}, mô phỏng ${unit(ys[index])}` })) }
  }
  const plots = [
    scatter('Lỗi còn lại', groups.map(group => group.predicted_weighted_error_rate * 100), groups.map(group => group.realized_weighted_error_rate * 100), calibrationTarget === '0.1' ? 2 : 1, value => `${fixed(value, 0)}%`, value => `${fixed(value, 2)}%`, true),
    scatter('Giây mỗi ảnh', groups.map(group => group.predicted_mean_workload), groups.map(group => group.realized_mean_workload), calibrationTarget === '0.1' ? 10 : 40, value => `${fixed(value, 0)} s`, value => `${fixed(value, 1)} s`),
  ]
  const above = groups.filter(group => group.realized_weighted_error_rate > group.predicted_weighted_error_rate).length
  const realizedOverall = research.quality_constrained.targets[calibrationTarget].points.proposed
  const groupSize = groups.length ? integer(groups[0].images) : '—'

  return <>
    <section className="sec" style={{ borderTop: 0, paddingTop: 32 }}>
      <div className="sh"><h2 className="h2">YOLO26s</h2><span className="cap">pre-label trước và sau fine-tune trên BDD100K, {integer(detector.images)} ảnh final_test</span></div>
      <div style={{ display: 'grid', gridTemplateColumns: '240px minmax(0,1fr)', gap: 56 }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 28 }}>
          {kpis.map(kpi => <div key={kpi.label} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}><span className="cap">{kpi.label}</span><span className="t-m1">{kpi.value}</span>
            <span className="cap nw">từ {kpi.from} <span style={{ color: 'var(--ok)', fontWeight: 500, marginLeft: 6 }}>{kpi.delta}</span></span></div>)}
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 20, marginBottom: 6 }}><span className="cap">Recall theo lớp</span><span className="lg" style={{ marginLeft: 'auto' }}><span className="sw" style={{ background: 'var(--muted)' }} />Pretrained</span><span className="lg"><span className="sw" style={{ background: 'var(--acc)' }} />Fine-tune</span></div>
          {sorted.map(([name, before, after, count]) => { const delta = Math.round(after * 100) - Math.round(before * 100)
            return <div key={name} style={{ display: 'grid', gridTemplateColumns: grid, columnGap: 16, alignItems: 'center', height: 34 }}>
              <span className="nw" style={{ fontSize: 14 }}>{name}</span><span className="nw cap" style={{ textAlign: 'right' }}>{integer(count)}</span>
              <div style={{ position: 'relative', height: 34 }} role="img" aria-label={`${name}: recall ${fixed(before * 100, 0)}% → ${fixed(after * 100, 0)}%`}>
                {[25, 50, 75].map(x => <span key={x} style={{ position: 'absolute', top: 0, bottom: 0, width: 1, background: 'var(--line)', left: `${x}%` }} />)}
                <div className="bar" style={{ position: 'absolute', left: 0, top: 8, height: 7, borderRadius: '0 2px 2px 0', background: 'var(--muted)', width: `${before * 100}%` }} />
                <div className="bar" style={{ position: 'absolute', left: 0, top: 17, height: 10, borderRadius: '0 3px 3px 0', background: 'var(--acc)', width: `${after * 100}%` }} />
              </div>
              <span className="nw" style={{ textAlign: 'right', fontSize: 14 }}><span style={{ color: 'var(--t2)' }}>{fixed(before * 100, 0)}</span> → <span style={{ fontWeight: 600 }}>{fixed(after * 100, 0)}%</span></span>
              <span className="nw" style={{ textAlign: 'right', fontSize: 13, fontWeight: 500, color: delta < 0 ? 'var(--neg)' : 'var(--ok)' }}>{count < 5 ? '' : signed(delta, 0)}</span>
            </div> })}
          <div style={{ display: 'grid', gridTemplateColumns: grid, columnGap: 16 }}><span /><span className="cap" style={{ textAlign: 'right' }}>số vật</span>
            <div style={{ position: 'relative', height: 16 }}>{[0, 25, 50, 75, 100].map(x => <span key={x} className="ax" style={{ transform: 'translateX(-50%)', left: `${x}%` }}>{x}%</span>)}</div><span /><span /></div>
        </div>
      </div>
      <p className="note">{detectorNote(classes)}</p>
    </section>

    <section className="sec">
      <div className="sh"><h2 className="h2">Object-level Error Estimator</h2><span className="cap">AUPRC phát hiện box lỗi, {errors.split}</span></div>
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0,1fr) 260px', gap: 56, alignItems: 'start' }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', gap: 20, justifyContent: 'flex-end' }}><span className="lg"><span className="sw" style={{ background: 'var(--muted)' }} />Độ tin cậy YOLO</span><span className="lg"><span className="sw" style={{ background: 'var(--acc)' }} />LightGBM</span></div>
          <div style={{ display: 'flex', gap: 12 }}>
            <div style={{ position: 'relative', width: 36, height: 240, flex: '0 0 36px' }}>{[0, 0.1, 0.2, 0.3, 0.4].map(value => <span key={value} className="ax" style={{ right: 4, transform: 'translateY(50%)', bottom: at(value, 0, errorMax) }}>{fixed(value)}</span>)}</div>
            <div style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
              <div style={{ position: 'relative', height: 240 }}>{[0, 0.1, 0.2, 0.3, 0.4].map(value => <div key={value} style={{ position: 'absolute', left: 0, right: 0, height: 1, background: 'var(--line)', bottom: at(value, 0, errorMax) }} />)}
                <div style={{ position: 'absolute', inset: 0, display: 'flex' }}>
                  {errorGroups.map(([key]) => <div key={key} style={{ flex: 1, display: 'flex', justifyContent: 'center', alignItems: 'flex-end', gap: 8, height: '100%' }}>
                    <div className="col" style={{ width: 52 }}><span className="cv" style={{ fontSize: 13, lineHeight: '16px', color: 'var(--t2)', bottom: `calc(${at(confidence[key], 0, errorMax)} + 6px)` }}>{fixed(confidence[key], 2)}</span><div className="bar" style={{ borderRadius: '4px 4px 0 0', background: 'var(--muted)', height: at(confidence[key], 0, errorMax) }} /></div>
                    <div className="col" style={{ width: 52 }}><span className="cv" style={{ fontSize: 14, lineHeight: '18px', fontWeight: 600, bottom: `calc(${at(lightgbm[key], 0, errorMax)} + 6px)` }}>{fixed(lightgbm[key], 2)}</span><div className="bar" style={{ borderRadius: '4px 4px 0 0', background: 'var(--acc)', height: at(lightgbm[key], 0, errorMax) }} /></div>
                  </div>)}
                </div></div>
              <div style={{ display: 'flex', borderTop: '1px solid var(--line2)', paddingTop: 10 }}>{errorGroups.map(([key, label]) => <span key={key} className="nw" style={{ flex: 1, textAlign: 'center', fontSize: 14 }}>{label}</span>)}</div>
            </div>
          </div>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20, paddingTop: 36 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}><span className="cap">AUPRC trung bình, LightGBM</span><span className="t-m1">{fixed(errors.lightgbm_hierarchical.macro_auprc_all, 2)}</span><span className="cap nw">từ {fixed(errors.confidence.macro_auprc_all, 2)} của độ tin cậy YOLO</span></div>
          <p className="note">Giá trị tuyệt đối vẫn thấp. Giao diện dùng kết quả này để xếp hạng box cần xem, không khẳng định box nào sai.</p>
        </div>
      </div>
    </section>

    <section className="sec">
      <div className="sh"><h2 className="h2">Region-level Missing Estimator</h2><span className="cap">vật bị sót nằm trong vùng đã xem, {missing.final_test.split}</span></div>
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0,1fr) minmax(0,1.15fr)', gap: 72, alignItems: 'start' }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 28 }}>
          {([['Diện tích ảnh cần xem', missing.area_budget, 'var(--muted)'], ['Vật bị sót được bao phủ', methods.unified_regions.all_missed, 'var(--acc)']] as [string, number, string][]).map(([label, value, color]) =>
            <div key={label} style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ display: 'flex', alignItems: 'baseline' }}><span style={{ fontSize: 14 }}>{label}</span><span className="t-m1" style={{ marginLeft: 'auto' }}>{fixed(value * 100, 0)}%</span></div>
              <div style={{ height: 28, borderRadius: 4, background: 'var(--raised)', position: 'relative', overflow: 'hidden' }}><div className="bar" style={{ position: 'absolute', left: 0, top: 0, bottom: 0, background: color, width: `${value * 100}%` }} /></div>
            </div>)}
          <p className="note">Một vật được tính là bao phủ khi tâm của nó nằm trong vùng đã xem. Vùng chỉ khoanh nơi cần tìm; người gán nhãn vẫn phải tự xác nhận và vẽ vật.</p>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={{ display: 'flex', gap: 20 }}>{missingMethods.map(([, label, color]) => <span key={label} className="lg"><span className="sw" style={{ background: color }} />{label}</span>)}</div>
          {([['all_missed', 'Mọi vật bị sót'], ['small', 'Vật nhỏ'], ['group_r_region_targets', 'Vật chỉ tìm được qua vùng']] as [string, string][]).map(([key, label]) =>
            <div key={key} style={{ display: 'flex', flexDirection: 'column', gap: 6, paddingBottom: 10 }}>
              <span style={{ fontSize: 14, fontWeight: 500 }}>{label}</span>
              {missingMethods.map(([method, , color]) => <div key={method} style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
                <div style={{ flex: 1, height: 12, position: 'relative' }}><div className="bar" style={{ position: 'absolute', left: 0, top: 0, bottom: 0, borderRadius: '0 3px 3px 0', background: color, width: `${methods[method][key] * 100}%` }} /></div>
                <span className="nw" style={{ flex: '0 0 44px', textAlign: 'right', fontSize: 14, ...(method === 'unified_regions' ? { fontWeight: 600 } : { color: 'var(--t2)' }) }}>{fixed(methods[method][key] * 100, 0)}%</span>
              </div>)}
            </div>)}
        </div>
      </div>
    </section>

    <section className="sec">
      <div className="sh"><h2 className="h2">Effort Estimator</h2><span className="cap">dự đoán so với tham chiếu tính từ nhãn chuẩn, {integer(effort.effort_score.images)} ảnh {effort.split}</span></div>
      <div style={{ display: 'grid', gridTemplateColumns: 'auto minmax(0,1fr)', gap: 72, alignItems: 'start' }}>
        <div style={{ display: 'flex', gap: 20, alignItems: 'flex-start' }}>
          <div style={{ position: 'relative', width: 360, margin: '4px 0 40px 44px' }}>
            <div style={{ display: 'grid', gridTemplateColumns: `repeat(${density[0]?.length ?? 20},minmax(0,1fr))`, gap: 1, aspectRatio: '1' }} role="img" aria-label="Mật độ Effort Score dự đoán so với tham chiếu">
              {cells.map((cell, index) => <span key={index} title={cell.title} style={{ aspectRatio: '1', background: cell.background }} />)}
            </div>
            <svg style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', overflow: 'visible', pointerEvents: 'none' }} viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
              <line x1="0" y1="100" x2="100" y2="0" stroke="var(--t1)" strokeOpacity="0.55" strokeWidth="1.2" strokeDasharray="5 4" vectorEffect="non-scaling-stroke" /></svg>
            {effortTicks.map(value => { const position = at(value, edgeLow, edgeHigh)
              return <span key={value}><span className="ax" style={{ bottom: -22, transform: 'translateX(-50%)', left: position }}>{fixed(value, 2)}</span>
                <span className="ax" style={{ left: -34, width: 28, textAlign: 'right', transform: 'translateY(50%)', bottom: position }}>{fixed(value, 2)}</span></span> })}
            <span className="ax" style={{ left: '50%', bottom: -42, transform: 'translateX(-50%)', color: 'var(--t1)' }}>Effort Score dự đoán</span>
            <span className="ax" style={{ left: -44, top: '50%', transform: 'translate(-50%,-50%) rotate(-90deg)', color: 'var(--t1)' }}>tham chiếu</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 6, marginTop: 4 }}><span className="ax" style={{ position: 'static' }}>nhiều</span>
            <div style={{ width: 10, height: 200, borderRadius: 3, background: 'linear-gradient(to top,var(--acc-faint),var(--acc))' }} /><span className="ax" style={{ position: 'static' }}>ít</span></div>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 28 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}><span className="cap">AUROC tách ảnh tốt và ảnh cần sửa nhiều</span><span className="t-m1">{fixed(effort.good_bad_auroc.auroc, 2)}</span>
            <span className="cap">CI 95% {fixed(effort.good_bad_auroc.ci95[0], 2)} đến {fixed(effort.good_bad_auroc.ci95[1], 2)}, {effort.good_images} ảnh tốt, {effort.bad_images} ảnh cần sửa nhiều</span></div>
          <table className="tbl">
            <thead><tr><th>Đại lượng</th><th>MAE</th><th>Spearman</th><th>Dự đoán TB</th><th>Tham chiếu TB</th></tr></thead>
            <tbody>
              <tr><td>Effort Score</td><td style={{ fontWeight: 600 }}>{fixed(effort.effort_score.mae, 3)}</td><td>{fixed(effort.effort_score.spearman, 2)}</td><td style={{ color: 'var(--t2)' }}>{fixed(effort.effort_score.predicted_mean, 3)}</td><td style={{ color: 'var(--t2)' }}>{fixed(effort.effort_score.observed_mean, 3)}</td></tr>
              <tr><td>Giây sửa</td><td style={{ fontWeight: 600 }}>{fixed(effort.correction_seconds.mae)} s</td><td>{fixed(effort.correction_seconds.spearman, 2)}</td><td style={{ color: 'var(--t2)' }}>{fixed(effort.correction_seconds.predicted_mean)} s</td><td style={{ color: 'var(--t2)' }}>{fixed(effort.correction_seconds.observed_mean)} s</td></tr>
            </tbody>
          </table>
          <p className="note">Effort Score là chi phí sửa tương đối so với vẽ lại, không phải phần trăm thời gian. Đường chéo là dự đoán khớp hoàn toàn.</p>
        </div>
      </div>
    </section>

    <section className="sec">
      <div className="sh"><h2 className="h2">Decision Engine</h2><span className="cap">dự đoán so với kết quả mô phỏng trên nhãn chuẩn, {groups.length} nhóm {groupSize} ảnh</span>
        <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 12 }}><span className="cap nw">Mục tiêu lỗi</span><TargetSeg value={calibrationTarget} onChange={setCalibrationTarget} /></div></div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2,minmax(0,1fr))', gap: 72 }}>
        {plots.map(plot => <div key={plot.title} style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <span style={{ fontSize: 14, fontWeight: 500 }}>{plot.title}</span>
          <div style={{ position: 'relative', height: 280, margin: '18px 8px 44px 48px' }} role="img" aria-label={plot.title}>
            {plot.ticks.map(tick => <span key={tick.label}><div style={{ position: 'absolute', left: 0, right: 0, height: 1, background: 'var(--line)', bottom: tick.position }} />
              <span className="ax" style={{ left: -46, width: 38, textAlign: 'right', transform: 'translateY(50%)', bottom: tick.position }}>{tick.label}</span>
              <span className="ax" style={{ bottom: -22, transform: 'translateX(-50%)', left: tick.position }}>{tick.label}</span></span>)}
            <svg style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', overflow: 'visible' }} viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
              <line x1="0" y1="100" x2="100" y2="0" stroke="var(--t1)" strokeOpacity="0.45" strokeWidth="1.2" strokeDasharray="5 4" vectorEffect="non-scaling-stroke" /></svg>
            {plot.points.map((point, index) => <span key={index} className="dot" title={point.title} style={{ width: 12, height: 12, background: 'var(--acc)', boxShadow: '0 0 0 2px var(--bg)', transition: 'left .3s,bottom .3s', left: point.x, bottom: point.y, transform: 'translate(-50%,50%)' }} />)}
            <span className="ax" style={{ right: 0, bottom: -42 }}>dự đoán</span><span className="ax" style={{ left: -48, top: -26 }}>mô phỏng</span>
          </div>
        </div>)}
      </div>
      <p className="note">Giây dự đoán gần như trùng đường chéo. Lỗi mô phỏng cao hơn dự đoán ở {above}/{groups.length} nhóm, {realizedOverall.meets_target ? 'nhưng tỉ lệ lỗi chung vẫn đạt' : 'và tỉ lệ lỗi chung chưa đạt'} mục tiêu {targetLabel(calibrationTarget)}.</p>
      <table className="tbl" style={{ marginTop: 8 }}>
        <thead><tr><th>Mục tiêu</th><th style={{ textAlign: 'left', paddingLeft: 24 }}>Thu được lợi ích của Oracle</th><th>So với một phương án cho mọi ảnh</th><th>Nhận ra ảnh nên gán từ đầu</th><th>Lỗi từng ảnh, trung vị / p90</th></tr></thead>
        <tbody>{TARGETS.map(key => { const block = research.quality_constrained.targets[key], difference = block.paired_workload_differences[FIXED_DIFFERENCE]
          const share = block.share_of_oracle_saving_captured, manual = block.manual_detection_vs_oracle, quantiles = research.decision_calibration.targets[key].realized_per_image_rate_quantiles, digits = key === '0.02' ? 2 : 1
          return <tr key={key} className={key === calibrationTarget ? 'hl' : ''}>
            <td style={{ fontWeight: 600 }}>{targetLabel(key)}</td>
            <td style={{ textAlign: 'left', paddingLeft: 24 }}><span style={{ display: 'inline-flex', alignItems: 'center', gap: 12 }}><span style={{ width: 140, height: 8, borderRadius: 4, background: 'var(--raised)', position: 'relative' }}>
              <span className="bar" style={{ position: 'absolute', left: 0, top: 0, bottom: 0, borderRadius: 4, background: 'var(--acc)', width: `${share * 100}%` }} /></span><span style={{ fontWeight: 600 }}>{fixed(share * 100, 0)}%</span></span></td>
            <td><span style={{ fontWeight: 600 }}>{signed(difference.difference)} s</span><span className="cap" style={{ marginLeft: 8 }}>{signed(difference.ci95[0])} đến {signed(difference.ci95[1])}</span></td>
            <td>{manual.precision == null ? '—' : `${fixed(manual.precision * 100, 0)}%`} / {manual.recall == null ? '—' : `${fixed(manual.recall * 100, 0)}%`}</td>
            <td>{pc(quantiles['0.5'], digits)} / {pc(quantiles['0.9'], digits)}</td>
          </tr> })}</tbody>
      </table>
      <p className="note">Lợi ích của Oracle là số giây Oracle tiết kiệm so với một phương án cho mọi ảnh. Precision / recall đối chiếu ảnh ALCE chọn gán từ đầu với ảnh Oracle chọn gán từ đầu.</p>
    </section>
  </>
}

export default function Research() {
  const [tab, setTab] = useState<'overview' | 'exp'>('overview')
  const [target, setTarget] = useState<Target>('0.05')
  const research = useQuery({ queryKey: ['research'], queryFn: api.research, staleTime: Infinity })
  const data = research.data as any
  return <main style={{ flex: 1, minWidth: 0, boxSizing: 'border-box', padding: '32px 48px 48px' }}>
    <div style={{ maxWidth: 1200, margin: '0 auto', display: 'flex', flexDirection: 'column' }}>
      <header style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <div style={{ display: 'flex', alignItems: 'baseline', gap: 16 }}><h1 className="t-page">Nghiên cứu</h1><span className="cap nw">BDD100K, đánh giá theo nhãn chuẩn</span></div>
        <div style={{ display: 'flex', alignItems: 'center', borderBottom: '1px solid var(--line)' }}>
          <div role="tablist" style={{ display: 'flex', gap: 28 }}>
            {([['overview', 'Tổng quan'], ['exp', 'Thực nghiệm']] as const).map(([key, label]) => <button key={key} type="button" className="tab" role="tab" aria-selected={tab === key} onClick={() => setTab(key)}>{label}</button>)}
          </div>
          {tab === 'overview' && <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 12 }}><span className="cap nw">Mục tiêu lỗi</span><TargetSeg value={target} onChange={setTarget} /></div>}
        </div>
      </header>
      {research.isPending ? <div style={{ display: 'flex', flexDirection: 'column', gap: 24, paddingTop: 32 }}><Skeleton height={110} /><Skeleton height={260} /><Skeleton height={320} /></div>
        : research.error ? <div style={{ paddingTop: 32 }}><Problem title="Không tải được kết quả nghiên cứu" message={research.error.message} retry={() => void research.refetch()} /></div>
        : !data?.quality_constrained ? <div style={{ paddingTop: 32 }}><Problem title="Chưa có kết quả v5-qc cuối" message="Máy chủ không tìm thấy báo cáo đánh giá v5-qc trên final_test." /></div>
        : tab === 'overview' ? <Overview research={data} target={target} setTarget={setTarget} /> : <Experiments research={data} />}
      <footer style={{ display: 'grid', gridTemplateColumns: 'repeat(5,minmax(0,1fr))', gap: 24, paddingTop: 24, borderTop: '1px solid var(--line)' }}>
        {NOTES.map(([key, value]) => <div key={key} style={{ display: 'flex', flexDirection: 'column', gap: 2 }}><span style={{ fontSize: 13, fontWeight: 500 }}>{key}</span><span className="cap">{value}</span></div>)}
      </footer>
    </div>
  </main>
}
