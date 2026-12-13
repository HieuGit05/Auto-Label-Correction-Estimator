import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { api } from '../api'
import { useStudio } from '../context'
import { decisionName, fixed, secondsValue } from '../format'
import { DECISION_COLOR, DECISION_ORDER, Mark, Problem, Skeleton, Spinner, TargetSeg, signed, targetLabel } from '../kit'
import type { BatchView, Decision } from '../types'

const GRID = '200px minmax(0,1fr) 150px 100px'
/** Upper end of the comparison scale: the next multiple of 500 s above the largest total. */
const scaleTop = (values: number[]) => Math.max(500, Math.ceil(Math.max(...values) * 1.05 / 500) * 500)

/** Header actions: create one CVAT task per decision group (sandbox only, server-side token) and export final labels. */
function useCvatActions({ batchId, target }: { batchId: string; target: string }) {
  const cache = useQueryClient()
  const status = useQuery({ queryKey: ['cvat-status'], queryFn: api.cvatStatus, staleTime: 60_000, retry: false })
  const connected = status.data?.connected === true
  const plan = useQuery({ queryKey: ['cvat-plan', batchId, target], queryFn: () => api.cvatPlan(batchId, target), enabled: connected })
  const refresh = () => { void cache.invalidateQueries({ queryKey: ['cvat-plan', batchId, target] }); void cache.invalidateQueries({ queryKey: ['cvat-group-tasks'] }) }
  const create = useMutation({ mutationFn: () => api.cvatCreate(batchId, target), onSuccess: refresh })
  const exported = useMutation({ mutationFn: () => api.cvatExport(batchId, target) })
  const tasks = plan.data?.tasks ?? []
  const created = tasks.filter(task => task.status.exists)
  const writable = connected && plan.data?.writes_enabled === true
  const pending = tasks.length - created.length
  const sendTitle = !connected ? 'CVAT chưa kết nối' : !writable ? 'CVAT đang ở chế độ chỉ đọc, chưa tạo được task'
    : pending === 0 && tasks.length ? 'Mọi nhóm quyết định đã có task' : `Tạo ${pending} task, mỗi nhóm quyết định một task`
  const exportTitle = !connected ? 'CVAT chưa kết nối' : created.length ? 'Tải nhãn cuối từ các task CVAT' : 'Chưa có task CVAT để xuất nhãn'
  return {
    buttons: <>
      <span title={exportTitle} style={{ display: 'inline-flex' }}>
        <button type="button" className="btn btn-s" disabled={!created.length || exported.isPending} onClick={() => exported.mutate()}>{exported.isPending && <Spinner />}Xuất nhãn</button>
      </span>
      <span title={sendTitle} style={{ display: 'inline-flex' }}>
        <button type="button" className="btn btn-p" disabled={!writable || pending === 0 || create.isPending} onClick={() => create.mutate()}>
          {create.isPending && <Spinner />}{tasks.length && pending === 0 ? 'Đã gửi sang CVAT' : 'Gửi sang CVAT'}</button>
      </span>
    </>,
    feedback: <>
      {created.length > 0 && <p className="t-c" style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 16px' }}>
        <span>Task CVAT</span>
        {created.map(task => <a key={task.task_name} href={task.status.url} target="_blank" rel="noreferrer" style={{ color: 'var(--t1)', display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          <Mark color={DECISION_COLOR[task.decision]} />#{task.status.task_id} {decisionName[task.decision]}, {task.images.length} ảnh</a>)}
      </p>}
      {exported.data && <p className="t-c">Đã xuất {exported.data.tasks.map(task => `${task.boxes} box (${decisionName[task.decision].toLowerCase()}) vào ${task.final_file}`).join('; ')}.</p>}
      {create.error && <Problem title="Không tạo được task CVAT" message={create.error.message} />}
      {exported.error && <Problem title="Không xuất được nhãn" message={exported.error.message} />}
      {plan.error && <Problem title="Không đọc được trạng thái task CVAT" message={plan.error.message} retry={refresh} />}
    </>,
  }
}

function Summary({ view }: { view: BatchView }) {
  const { plan } = view
  const target = plan.target_weighted_error_rate
  const rate = plan.proposed?.weighted_error_rate ?? NaN
  const met = rate <= target + 1e-9
  const total = plan.proposed?.total_workload ?? NaN
  const mix = DECISION_ORDER.map(decision => ({ decision, count: plan.decision_counts[decision] ?? 0 }))
  const statusColor = met ? 'var(--ok)' : 'var(--warn)'
  return <section aria-label="Kết quả" style={{ display: 'grid', gridTemplateColumns: 'minmax(0,1.2fr) minmax(0,1fr) minmax(0,1fr)', gap: 48, paddingBottom: 32, borderBottom: '1px solid var(--line)' }}>
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
      <span className="t-c">Lỗi nhãn</span>
      <span className="nw" style={{ display: 'flex', alignItems: 'baseline', gap: 12 }}>
        <span className="t-m2" style={{ color: 'var(--t2)' }}>{fixed(plan.unreviewed_weighted_error_rate * 100)}%</span>
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--t3)" strokeWidth="2" aria-label="giảm còn" style={{ alignSelf: 'center' }}><path d="M5 12h14M13 6l6 6-6 6" /></svg>
        <span className="t-m1">{fixed(rate * 100)}%</span>
      </span>
      <span className="nw" style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: 14, color: statusColor }}>
        <Mark color={statusColor} radius="50%" />{met ? `Đạt mục tiêu ${targetLabel(target)}` : `Vượt mục tiêu ${fixed((rate - target) * 100)} điểm`}
      </span>
    </div>
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
      <span className="t-c">Công sức dự kiến</span>
      <span className="t-m1">{secondsValue(total)}<span className="unit">s</span></span>
      <span className="t-c nw">{fixed(plan.proposed?.mean_workload, 0)} s mỗi ảnh, {plan.images} ảnh</span>
    </div>
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
      <span className="t-c">Quyết định</span>
      <div style={{ display: 'flex', gap: 2, height: 8, margin: '8px 0 10px' }} role="img" aria-label={mix.map(item => `${decisionName[item.decision]} ${item.count}`).join(', ')}>
        {mix.map(item => <span key={item.decision} className="bar" style={{ borderRadius: 2, background: DECISION_COLOR[item.decision], flex: item.count }} />)}
      </div>
      {mix.filter(item => item.count > 0).map(item => <div key={item.decision} className="nw" style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: 14 }}>
        <Mark color={DECISION_COLOR[item.decision]} /><span style={{ flex: 1 }}>{decisionName[item.decision]}</span><span style={{ fontWeight: 600 }}>{item.count}</span>
      </div>)}
    </div>
  </section>
}

function Comparison({ view }: { view: BatchView }) {
  const { theme } = useStudio()
  const { plan } = view
  const target = plan.target_weighted_error_rate
  const alce = plan.proposed?.total_workload ?? 0
  const rows = [
    { name: 'Một phương án cho mọi ảnh', color: 'var(--fixed)', summary: plan.fixed_option.predicted },
    { name: 'Gán từ đầu toàn bộ', color: 'var(--man)', summary: plan.manual_only.predicted },
  ]
  const top = scaleTop([alce, ...rows.map(row => row.summary?.total_workload ?? 0)])
  const digits = target <= 0.02 ? 2 : 1
  return <section aria-labelledby="cmp" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
    <div style={{ display: 'flex', alignItems: 'baseline', gap: 16 }}><h2 id="cmp" className="t-h">So với cách xử lý khác</h2><span className="t-c nw" style={{ marginLeft: 'auto' }}>{theme === 'dark' ? 'vạch trắng' : 'vạch đậm'}: ALCE</span></div>
    <div className="t-c" style={{ display: 'grid', gridTemplateColumns: GRID, gap: 24 }}><span /><span /><span style={{ textAlign: 'right' }}>Công sức</span><span style={{ textAlign: 'right' }}>Lỗi còn lại</span></div>
    {rows.map(row => {
      const summary = row.summary
      return <div key={row.name} style={{ display: 'grid', gridTemplateColumns: GRID, alignItems: 'center', gap: 24, height: 40, borderTop: '1px solid var(--line)' }}>
        <span className="nw" style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: 14, fontWeight: 500 }}><Mark color={row.color} />{row.name}</span>
        <div style={{ position: 'relative', height: 10 }} role="img" aria-label={`${row.name}: ${secondsValue(summary?.total_workload)} s, ALCE ${secondsValue(alce)} s`}>
          <div className="bar" style={{ position: 'absolute', left: 0, top: 0, height: 10, borderRadius: '0 3px 3px 0', background: row.color, opacity: 0.85, width: `${Math.min(100, (summary?.total_workload ?? 0) / top * 100)}%` }} />
          <div style={{ position: 'absolute', top: -5, bottom: -5, width: 2, borderRadius: 1, background: 'var(--t1)', left: `${alce / top * 100}%`, transition: 'left .25s ease' }} />
        </div>
        {summary ? <>
          <span className="nw" style={{ textAlign: 'right', fontSize: 16, fontWeight: 600 }}>{fixed(summary.total_workload, 0)} s<span style={{ marginLeft: 8, fontSize: 13, fontWeight: 500, color: 'var(--t2)' }}>{signed(summary.total_workload - alce, 0)} s</span></span>
          <span className="nw" style={{ textAlign: 'right', fontSize: 16, fontWeight: 600, color: summary.weighted_error_rate <= target + 1e-9 ? undefined : 'var(--warn)' }}>{fixed(summary.weighted_error_rate * 100, digits)}%</span>
        </> : <span className="t-c" style={{ gridColumn: 'span 2', textAlign: 'right' }}>chưa có</span>}
      </div>
    })}
  </section>
}

function Gallery({ view }: { view: BatchView }) {
  const [filter, setFilter] = useState<Decision | 'all'>('all')
  const counts = view.plan.decision_counts
  // A filter whose group is empty at the new target falls back to all images.
  const active = filter !== 'all' && !counts[filter] ? 'all' : filter
  const shown = useMemo(() => [...view.images].sort((a, b) => b.predicted_workload - a.predicted_workload)
    .filter(image => active === 'all' || image.decision === active), [view.images, active])
  const filters: [Decision | 'all', string, number][] = [['all', 'Tất cả', view.images.length], ...DECISION_ORDER.map(decision => [decision, decisionName[decision], counts[decision] ?? 0] as [Decision, string, number])]
  return <section aria-labelledby="gal" style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
    <div style={{ display: 'flex', alignItems: 'flex-end', gap: 24, borderBottom: '1px solid var(--line)' }}>
      <h2 id="gal" className="t-h" style={{ paddingBottom: 9 }}>Ảnh</h2>
      <div role="tablist" style={{ display: 'flex', gap: 24, flex: 1 }}>
        {filters.filter(([, , count]) => count > 0).map(([key, label, count]) =>
          <button key={key} type="button" className="tab" role="tab" aria-selected={active === key} onClick={() => setFilter(key)}>{label} {count}</button>)}
      </div>
      <span className="t-c nw" style={{ paddingBottom: 10 }}>Công sức giảm dần</span>
    </div>
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4,minmax(0,1fr))', gap: '28px 20px' }}>
      {shown.map(image => {
        const order = view.images.indexOf(image) + 1
        return <Link key={image.image_id} className="tile" to={`/image/${image.image_id}?batch=${view.batch.batch_id}`} aria-label={`Ảnh ${order}: ${decisionName[image.decision]}, ${fixed(image.predicted_workload, 0)} s`}>
          <img src={api.imageUrl(image.image_id)} alt="" loading="lazy" style={{ width: '100%', aspectRatio: '16/9', objectFit: 'cover', borderRadius: 6, display: 'block', background: 'var(--panel)' }} />
          <span className="nw" style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 14 }}>
            <Mark color={DECISION_COLOR[image.decision]} /><span style={{ fontWeight: 600 }}>{fixed(image.predicted_workload, 0)} s</span>
            <span style={{ marginLeft: 'auto', color: 'var(--t2)' }}>còn {fixed(image.predicted_weighted_error_rate * 100)}%</span>
          </span>
        </Link>
      })}
    </div>
    <p className="t-c">Mục tiêu lỗi tính trung bình cho cả lô. Giây là công sức mô phỏng.</p>
  </section>
}

export default function BatchPlan() {
  const { id = '' } = useParams()
  const { target, setTarget } = useStudio()
  const view = useQuery({ queryKey: ['batch', id, target], queryFn: () => api.batch(id, target), placeholderData: previous => previous })
  const cvat = useCvatActions({ batchId: id, target })
  return <main style={{ flex: 1, minWidth: 0, boxSizing: 'border-box', padding: '32px 48px 56px' }}>
    <div style={{ maxWidth: 1120, margin: '0 auto', display: 'flex', flexDirection: 'column', gap: 40 }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <header style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
          <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', gap: 2 }}>
            <Link to="/" className="t-c nw" style={{ alignSelf: 'flex-start' }}>Lô ảnh</Link>
            <h1 className="t-page nw" style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{view.data?.batch.name ?? ' '}</h1>
          </div>
          <TargetSeg value={target} onChange={setTarget} />
          <span style={{ width: 1, height: 24, background: 'var(--line)', margin: '0 4px' }} />
          {cvat.buttons}
        </header>
        {cvat.feedback}
      </div>
      {view.isPending ? <><Skeleton height={130} /><Skeleton height={120} /><Skeleton height={320} /></>
        : view.error ? <Problem title="Không tải được lô ảnh" message={view.error.message} retry={() => void view.refetch()} />
        : <div style={{ display: 'flex', flexDirection: 'column', gap: 40, opacity: view.isPlaceholderData ? 0.6 : 1, transition: 'opacity .2s' }}>
          <Summary view={view.data} />
          <Comparison view={view.data} />
          <Gallery view={view.data} />
        </div>}
    </div>
  </main>
}
