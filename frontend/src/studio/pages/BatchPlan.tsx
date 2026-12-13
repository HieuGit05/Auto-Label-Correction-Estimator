import { useQuery } from '@tanstack/react-query'
import { AlertTriangle, ArrowLeft, ArrowRight } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { api } from '../api'
import { useStudio } from '../context'
import { DATASET_TIP, ERROR_RATE_TIP, decisionName, fixed, percent, roughDuration, seconds, secondsValue, targetPercent } from '../format'
import { TradeOffPlot, type TradePoint } from '../TradeOffPlot'
import type { BatchImage, BatchView, Decision } from '../types'
import { CountUp, DecisionBar, ImageTile, Problem, Simulated, Skeleton, TargetPicker, Tip } from '../ui'
import { CvatPanel } from './CvatPanel'

const ORDER: Decision[] = ['quick_review', 'correction', 'manual_annotation']
type Sort = 'workload' | 'rate' | 'original'

function Methods({ plan }: { plan: BatchView['plan'] }) {
  const rows = [
    { key: 'proposed', name: 'ALCE', note: 'chọn riêng cho từng ảnh', summary: plan.proposed },
    { key: 'fixed', name: 'Một cách cho mọi ảnh', note: 'cấu hình cố định tốt nhất', summary: plan.fixed_option.predicted },
    { key: 'manual', name: 'Gán từ đầu tất cả', note: 'không dùng nhãn AI', summary: plan.manual_only.predicted },
  ]
  const points: TradePoint[] = rows.filter(row => row.summary).map(row => ({
    key: row.key, label: row.name, rate: row.summary!.weighted_error_rate, workload: row.summary!.mean_workload,
    role: row.key === 'proposed' ? 'chosen' : row.key === 'manual' ? 'manual' : 'reference', showLabel: true, detail: row.note, labelSide: row.key === 'proposed' ? 'left' : 'right',
  }))
  const ceiling = Math.max(plan.target_weighted_error_rate * 1.6, ...points.map(point => point.rate * 1.15))
  return <div className="st-panel st-chart-wrap" data-decision="correction">
    <div className="st-section-head" style={{ marginBottom: 4 }}>
      <h3 className="st-heading">So với cách làm khác</h3>
      <span className="st-dim" style={{ fontSize: 13 }}>giây trung bình mỗi ảnh <Simulated /></span>
    </div>
    <TradeOffPlot points={points} target={plan.target_weighted_error_rate} height={250} maximumRate={ceiling} />
    <table className="st-table" style={{ marginTop: 4 }}>
      <thead><tr><th /><th className="num">Cả lô</th><th className="num">Mỗi ảnh</th><th className="num">Lỗi còn lại</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.key} className={row.key === 'proposed' ? 'is-highlight' : ''}>
        <td>{row.name}</td><td className="num">{seconds(row.summary?.total_workload)}</td>
        <td className="num">{seconds(row.summary?.mean_workload)}</td><td className="num">{percent(row.summary?.weighted_error_rate)}</td>
      </tr>)}</tbody>
    </table>
  </div>
}

function WhereTimeGoes({ images, batchId, target }: { images: BatchImage[]; batchId: string; target: number }) {
  const sorted = [...images].sort((a, b) => b.predicted_workload - a.predicted_workload)
  const total = sorted.reduce((sum, image) => sum + image.predicted_workload, 0)
  const largest = sorted[0]?.predicted_workload || 1
  let running = 0, half = 0
  for (const image of sorted) { running += image.predicted_workload; half += 1; if (running >= total / 2) break }
  return <div className="st-panel st-chart-wrap">
    <div className="st-section-head" style={{ marginBottom: 10 }}>
      <h3 className="st-heading">Thời gian dồn vào đâu</h3>
      <span className="st-dim" style={{ fontSize: 13 }}>{half}/{images.length} ảnh chiếm nửa thời gian</span>
    </div>
    <ul className="st-rows">{sorted.map(image => <li key={image.image_id} data-decision={image.decision}>
      <Link to={`/image/${image.image_id}?batch=${batchId}`}>
        <span className="id">{image.image_id.slice(0, 8)}</span>
        <span className="bar"><i style={{ width: `${(image.predicted_workload / largest) * 100}%` }} /></span>
        <span className="num">{seconds(image.predicted_workload)}</span>
        <span className={'num rate' + (image.predicted_weighted_error_rate > target ? ' is-over' : '')}>{percent(image.predicted_weighted_error_rate)}</span>
      </Link>
    </li>)}</ul>
    <p className="st-dim" style={{ fontSize: 12.5, marginTop: 10 }}>Cột cuối là lỗi còn lại của từng ảnh. Ảnh cao hơn mục tiêu được bù bởi ảnh thấp hơn; mục tiêu tính cho cả lô.</p>
  </div>
}

export default function BatchPlan() {
  const { id = '' } = useParams()
  const { target, setTarget } = useStudio()
  const [filter, setFilter] = useState<Decision | 'all'>('all')
  const [sort, setSort] = useState<Sort>('workload')
  const view = useQuery({ queryKey: ['batch', id, target], queryFn: () => api.batch(id, target), placeholderData: previous => previous })
  const images = view.data?.images
  const shown = useMemo(() => {
    const list = (images ?? []).filter(image => filter === 'all' || image.decision === filter)
    if (sort === 'workload') return [...list].sort((a, b) => b.predicted_workload - a.predicted_workload)
    if (sort === 'rate') return [...list].sort((a, b) => b.predicted_weighted_error_rate - a.predicted_weighted_error_rate)
    return list
  }, [images, filter, sort])
  if (view.isPending) return <div className="st-page"><Skeleton height={60} /><div style={{ height: 20 }} /><Skeleton height={300} /></div>
  if (view.error) return <div className="st-page"><Problem title="Không tải được lô ảnh" message={view.error.message} retry={() => void view.refetch()} /></div>
  const { batch, plan } = view.data
  const rate = plan.proposed?.weighted_error_rate ?? NaN
  const above = rate > plan.target_weighted_error_rate
  const total = plan.proposed?.total_workload ?? 0

  return <div className="st-page" style={{ opacity: view.isPlaceholderData ? .6 : 1, transition: 'opacity .2s' }}>
    <Link to="/" className="st-link" style={{ fontSize: 14 }}><ArrowLeft size={15} /> Lô ảnh</Link>
    <div className="st-section-head" style={{ marginTop: 8, marginBottom: 20, alignItems: 'center', flexWrap: 'wrap' }}>
      <h1 className="st-title">{batch.name} <span className="st-dim" style={{ fontWeight: 500 }}>{view.data.images.length} ảnh</span></h1>
      <TargetPicker value={target} onChange={setTarget} />
    </div>

    <div className="st-panel st-summary">
      <div>
        <div className="st-label">Lỗi của nhãn <Tip text={`${ERROR_RATE_TIP} ALCE dự đoán, không dùng nhãn chuẩn.`} /></div>
        <div className="st-before-after">
          <span className="from">{percent(plan.unreviewed_weighted_error_rate)}</span><ArrowRight size={22} className="arrow" aria-label="sau kế hoạch" />
          <span className="st-display"><CountUp value={rate * 100} format={value => `${fixed(value)}%`} /></span>
        </div>
        <p style={{ marginTop: 8, fontSize: 14 }}>
          {above ? <span className="st-pill warn"><AlertTriangle size={13} /> trên mục tiêu ≤ {targetPercent(plan.target_weighted_error_rate)}</span>
            : <span className="st-pill good">đạt mục tiêu ≤ {targetPercent(plan.target_weighted_error_rate)}</span>}
          <span className="st-dim" style={{ marginLeft: 8 }}>nhãn AI chưa duyệt → sau kế hoạch</span>
        </p>
      </div>
      <div>
        <div className="st-label">Thời gian cả lô <Simulated /></div>
        <div className="st-display" title={roughDuration(total)}><CountUp value={total} format={secondsValue} /><small>s</small></div>
        <p className="st-muted" style={{ marginTop: 8, fontSize: 14 }}>{seconds(plan.proposed?.mean_workload)} mỗi ảnh · {roughDuration(total)}</p>
      </div>
      <div>
        <div className="st-label" style={{ marginBottom: 12 }}>Cách xử lý từng ảnh</div>
        <DecisionBar counts={plan.decision_counts} />
      </div>
    </div>
    {above && <p className="st-note warn" style={{ marginTop: 14 }}><AlertTriangle size={16} />{DATASET_TIP} Lô nhỏ có thể lệch mục tiêu.</p>}

    <div className="st-split" style={{ marginTop: 20 }}>
      <Methods plan={plan} />
      <WhereTimeGoes images={view.data.images} batchId={batch.batch_id} target={plan.target_weighted_error_rate} />
    </div>

    <section className="st-section" aria-labelledby="images">
      <div className="st-section-head" style={{ flexWrap: 'wrap' }}>
        <h2 id="images" className="st-heading">Từng ảnh</h2>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <div className="st-segmented" role="group" aria-label="Lọc theo quyết định">
            <button type="button" aria-pressed={filter === 'all'} onClick={() => setFilter('all')}>Tất cả</button>
            {ORDER.filter(decision => plan.decision_counts[decision]).map(decision => <button key={decision} type="button" aria-pressed={filter === decision} onClick={() => setFilter(decision)}>
              {decisionName[decision]} <small>{plan.decision_counts[decision]}</small></button>)}
          </div>
          <div className="st-segmented" role="group" aria-label="Sắp xếp">
            <button type="button" aria-pressed={sort === 'workload'} onClick={() => setSort('workload')}>Tốn nhiều giây</button>
            <button type="button" aria-pressed={sort === 'rate'} onClick={() => setSort('rate')}>Nhiều lỗi còn lại</button>
            <button type="button" aria-pressed={sort === 'original'} onClick={() => setSort('original')}>Thứ tự tải lên</button>
          </div>
        </div>
      </div>
      <div className="st-gallery">{shown.map(image => <ImageTile key={image.image_id} imageId={image.image_id} imageUrl={api.imageUrl(image.image_id)} decision={image.decision}
        to={`/image/${image.image_id}?batch=${batch.batch_id}`}
        primary={<><span className="st-muted">còn {percent(image.predicted_weighted_error_rate)} lỗi</span><b>{seconds(image.predicted_workload)}</b></>}
        secondary={image.option_text} />)}</div>
    </section>

    <section className="st-section" aria-labelledby="cvat">
      <h2 id="cvat" className="st-heading" style={{ marginBottom: 14 }}>Đưa sang CVAT</h2>
      <CvatPanel batchId={batch.batch_id} target={target} />
    </section>
  </div>
}
