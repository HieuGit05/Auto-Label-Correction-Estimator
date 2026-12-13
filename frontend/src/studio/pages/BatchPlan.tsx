import { useQuery } from '@tanstack/react-query'
import { AlertTriangle, ArrowLeft } from 'lucide-react'
import { useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { api } from '../api'
import { useStudio } from '../context'
import { decisionName, duration, fixed, percent, targetPercent } from '../format'
import type { BatchView, Decision } from '../types'
import { CountUp, DecisionBar, ImageTile, Problem, Simulated, Skeleton, TargetPicker, Tip } from '../ui'
import { CvatPanel } from './CvatPanel'

const ORDER: Decision[] = ['quick_review', 'correction', 'manual_annotation']

function Comparison({ plan }: { plan: BatchView['plan'] }) {
  const rows = [
    { key: 'proposed', name: 'ALCE', note: 'chọn riêng cho từng ảnh', summary: plan.proposed },
    { key: 'fixed', name: 'Một cách cho mọi ảnh', note: 'cấu hình cố định tốt nhất', summary: plan.fixed_option.predicted },
    { key: 'manual', name: 'Gán từ đầu tất cả', note: 'không dùng nhãn AI', summary: plan.manual_only.predicted },
  ]
  const maximum = Math.max(...rows.map(row => row.summary?.total_workload ?? 0)) || 1
  return <div className="st-compare" role="table" aria-label="So sánh thời gian và lỗi còn lại">
    <div className="st-compare-row st-dim" role="row" style={{ fontSize: 13 }}>
      <span role="columnheader" /><span role="columnheader" /><span role="columnheader" className="value" style={{ fontWeight: 600 }}>Thời gian</span>
      <span role="columnheader" className="quality">Lỗi còn lại</span>
    </div>
    {rows.map(row => <div key={row.key} role="row" className={'st-compare-row' + (row.key === 'proposed' ? ' is-proposed' : '')}>
      <span role="cell" className="name">{row.name}<small>{row.note}</small></span>
      <span role="cell" className="st-compare-track"><i style={{ width: `${((row.summary?.total_workload ?? 0) / maximum) * 100}%` }} /></span>
      <span role="cell" className="value">{duration(row.summary?.total_workload)}</span>
      <span role="cell" className="quality">{percent(row.summary?.weighted_error_rate)}</span>
    </div>)}
  </div>
}

export default function BatchPlan() {
  const { id = '' } = useParams()
  const { target, setTarget } = useStudio()
  const [filter, setFilter] = useState<Decision | 'all'>('all')
  const view = useQuery({ queryKey: ['batch', id, target], queryFn: () => api.batch(id, target), placeholderData: previous => previous })
  if (view.isPending) return <><Skeleton height={60} /><div style={{ height: 20 }} /><Skeleton height={300} /></>
  if (view.error) return <Problem title="Không tải được lô ảnh" message={view.error.message} retry={() => void view.refetch()} />
  const { batch, plan, images } = view.data
  const rate = plan.proposed?.weighted_error_rate ?? NaN
  const above = rate > plan.target_weighted_error_rate
  const shown = filter === 'all' ? images : images.filter(image => image.decision === filter)

  return <div style={{ opacity: view.isPlaceholderData ? .6 : 1, transition: 'opacity .2s' }}>
    <Link to="/" className="st-link" style={{ fontSize: 14 }}><ArrowLeft size={15} /> Lô ảnh</Link>
    <div className="st-page-head" style={{ marginTop: 10 }}>
      <div><h1>{batch.name}</h1><p>{images.length} ảnh</p></div>
      <TargetPicker value={target} onChange={setTarget} />
    </div>

    <div className="st-figures">
      <div className="st-figure">
        <div className="label">Lỗi còn lại sau khi xử lý <Tip text="Tỉ lệ lỗi có trọng số mức nghiêm trọng, ALCE dự đoán không dùng nhãn thật." /></div>
        <div className="value"><span className="st-from" style={{ fontSize: '.5em' }}>{percent(plan.unreviewed_weighted_error_rate)}</span>
          <CountUp value={rate * 100} format={value => `${fixed(value)}%`} /></div>
        <div className="sub">{above ? <span className="st-pill warn"><AlertTriangle size={13} /> trên mục tiêu ≤ {targetPercent(plan.target_weighted_error_rate)}</span>
          : <span className="st-pill good">đạt mục tiêu ≤ {targetPercent(plan.target_weighted_error_rate)}</span>}</div>
      </div>
      <div className="st-figure">
        <div className="label">Thời gian cả lô <Simulated /></div>
        <div className="value"><CountUp value={plan.proposed?.total_workload ?? 0} format={duration} /></div>
        <div className="sub">{duration(plan.proposed?.mean_workload)} mỗi ảnh</div>
      </div>
      <div style={{ flex: '1 1 320px', minWidth: 280 }}><DecisionBar counts={plan.decision_counts} /></div>
    </div>
    {above && <p className="st-note warn" style={{ marginTop: 20 }}><AlertTriangle size={16} />Lô nhỏ có thể lệch mục tiêu: ALCE khóa tham số để một tập lớn đạt mục tiêu trung bình, không bảo đảm cho từng lô hay từng ảnh.</p>}

    <section className="st-section" aria-labelledby="compare"><h2 id="compare">So với cách làm khác</h2><div style={{ maxWidth: 900 }}><Comparison plan={plan} /></div></section>

    <section className="st-section" aria-labelledby="images">
      <h2 id="images">Từng ảnh</h2>
      <div className="st-segmented" role="group" aria-label="Lọc theo quyết định" style={{ marginBottom: 18 }}>
        <button type="button" aria-pressed={filter === 'all'} onClick={() => setFilter('all')}>Tất cả <span className="st-dim">{images.length}</span></button>
        {ORDER.filter(decision => plan.decision_counts[decision]).map(decision => <button key={decision} type="button" aria-pressed={filter === decision} onClick={() => setFilter(decision)}>
          {decisionName[decision]} <span className="st-dim">{plan.decision_counts[decision]}</span></button>)}
      </div>
      <div className="st-image-grid">{shown.map((image, index) => <ImageTile key={image.image_id} imageId={image.image_id} imageUrl={api.imageUrl(image.image_id)} decision={image.decision} delay={index}
        to={`/image/${image.image_id}?batch=${batch.batch_id}`}
        primary={<><span className="st-muted">còn {percent(image.predicted_weighted_error_rate)} lỗi</span><b>{duration(image.predicted_workload)}</b></>}
        secondary={image.option_text} />)}</div>
    </section>

    <section className="st-section" aria-labelledby="cvat"><h2 id="cvat">Đưa sang CVAT</h2><CvatPanel batchId={batch.batch_id} target={target} /></section>
  </div>
}
