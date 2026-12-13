import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { useStudio } from '../context'
import { decisionName } from '../format'
import { DECISION_COLOR, DECISION_ORDER, Mark, Problem, Skeleton, Spinner, targetLabel } from '../kit'
import type { CvatGroupTask, Target } from '../types'

/** Task-level state derived only from the CVAT job states the API returns. */
type WorkState = 'new' | 'in progress' | 'rejected' | 'completed'
const STATE_NAME: Record<WorkState, string> = { new: 'Chưa bắt đầu', 'in progress': 'Đang làm', rejected: 'Bị trả lại', completed: 'Hoàn tất' }
const STATE_COLOR: Record<WorkState, string> = { new: 'var(--t3)', 'in progress': 'var(--acc)', rejected: 'var(--warn)', completed: 'var(--ok)' }
const STAGE_NAME: Record<string, string> = { annotation: 'Gán nhãn', validation: 'Kiểm tra', acceptance: 'Nghiệm thu' }
const FILTERS: (WorkState | 'all')[] = ['all', 'new', 'in progress', 'rejected', 'completed']
const COLUMNS = 'minmax(0, 1fr) 56px 168px 148px 120px 112px 132px'

function workState(task: CvatGroupTask): WorkState {
  const states = task.jobs.map(job => job.state)
  if (states.length && states.every(state => state === 'completed')) return 'completed'
  if (states.includes('rejected')) return 'rejected'
  if (states.some(state => state === 'in progress' || state === 'completed')) return 'in progress'
  return 'new'
}

const relative = new Intl.RelativeTimeFormat('vi', { numeric: 'auto' })
const fullDate = new Intl.DateTimeFormat('vi-VN', { dateStyle: 'medium', timeStyle: 'short' })
const clock = new Intl.DateTimeFormat('vi-VN', { timeStyle: 'medium' })

function ago(value: string | null): string {
  if (!value) return '—'
  const minutes = (new Date(value).getTime() - Date.now()) / 60_000
  if (Math.abs(minutes) < 60) return relative.format(Math.round(minutes), 'minute')
  if (Math.abs(minutes) < 60 * 24) return relative.format(Math.round(minutes / 60), 'hour')
  return relative.format(Math.round(minutes / 60 / 24), 'day')
}

function Connection() {
  const status = useQuery({ queryKey: ['cvat-status'], queryFn: api.cvatStatus, staleTime: 60_000, retry: false })
  const data = status.data
  const [color, text] = status.isPending ? ['var(--line2)', 'Đang kiểm tra CVAT']
    : !data?.connected ? ['var(--t3)', 'Chưa kết nối CVAT']
    : data.writes_enabled ? ['var(--ok)', 'CVAT đã kết nối, có quyền ghi']
    : ['var(--warn)', 'CVAT đã kết nối, chỉ đọc']
  return <span className="nw" style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: 13, color: 'var(--t2)' }} title={data?.error}>
    <span style={{ width: 8, height: 8, borderRadius: '50%', background: color }} />{text}
  </span>
}

function TaskRow({ task }: { task: CvatGroupTask }) {
  const state = workState(task)
  const stages = [...new Set(task.jobs.map(job => job.stage))].filter(stage => stage !== 'annotation')
  const total = task.jobs.length
  const assignees = [...new Set([task.assignee, ...task.jobs.map(job => job.assignee)].filter(Boolean))]
  return <div role="row" style={{ display: 'grid', gridTemplateColumns: COLUMNS, alignItems: 'center', gap: 16, minHeight: 56, padding: '0 12px', borderBottom: '1px solid var(--line)' }}>
    <span role="cell" style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
      <Mark color={DECISION_COLOR[task.decision]} />
      <span style={{ fontWeight: 500 }}>{decisionName[task.decision]}</span>
      <span className="t-c nw" title={task.task_name}>#{task.task_id}</span>
    </span>
    <span role="cell" style={{ textAlign: 'right' }}>{task.frames}</span>
    <span role="cell" style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
      <span className="nw" style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}><span style={{ width: 8, height: 8, borderRadius: '50%', background: STATE_COLOR[state] }} />{STATE_NAME[state]}</span>
      {stages.length > 0 && <span className="t-c nw">{stages.map(stage => STAGE_NAME[stage] ?? stage).join(', ')}</span>}
    </span>
    <span role="cell" style={{ display: 'flex', flexDirection: 'column', gap: 6 }} title="Số job CVAT đã hoàn tất">
      <span className="nw" style={{ fontSize: 13 }}>{task.jobs_completed}/{total} job</span>
      <span style={{ height: 4, borderRadius: 2, background: 'var(--base)' }}><span style={{ display: 'block', height: 4, borderRadius: 2, background: 'var(--ok)', width: total ? `${task.jobs_completed / total * 100}%` : 0 }} /></span>
    </span>
    <span role="cell" className="nw" style={{ overflow: 'hidden', textOverflow: 'ellipsis', color: assignees.length ? 'var(--t1)' : 'var(--t3)' }}>{assignees.length ? assignees.join(', ') : 'Chưa giao'}</span>
    <span role="cell" className="t-c nw" title={task.updated_date ? fullDate.format(new Date(task.updated_date)) : undefined}>{ago(task.updated_date)}</span>
    <span role="cell" style={{ textAlign: 'right' }}>
      <a className="btn btn-s" href={task.url} target="_blank" rel="noreferrer" style={{ display: 'inline-flex', alignItems: 'center', gap: 6, height: 32, padding: '0 12px', fontSize: 13 }}>
        Mở trong CVAT
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5" /></svg>
      </a>
    </span>
  </div>
}

export default function Work() {
  const { setTarget } = useStudio()
  const cache = useQueryClient()
  const tasks = useQuery({ queryKey: ['cvat-group-tasks'], queryFn: api.cvatGroupTasks, retry: false })
  const [filter, setFilter] = useState<WorkState | 'all'>('all')
  const items = useMemo(() => tasks.data?.items ?? [], [tasks.data])
  const counts = useMemo(() => {
    const result: Record<string, number> = { all: items.length }
    for (const task of items) result[workState(task)] = (result[workState(task)] ?? 0) + 1
    return result
  }, [items])
  const groups = useMemo(() => {
    const map = new Map<string, CvatGroupTask[]>()
    for (const task of items) {
      if (filter !== 'all' && workState(task) !== filter) continue
      const key = `${task.batch_key}|${task.target}`
      map.set(key, [...(map.get(key) ?? []), task])
    }
    return [...map.values()].map(group => group.sort((a, b) => DECISION_ORDER.indexOf(a.decision) - DECISION_ORDER.indexOf(b.decision)))
  }, [items, filter])
  const sync = () => { void tasks.refetch(); void cache.invalidateQueries({ queryKey: ['cvat-status'] }) }

  return <main style={{ flex: 1, minWidth: 0, boxSizing: 'border-box', padding: '32px 48px 56px' }}>
    <div style={{ maxWidth: 1120, margin: '0 auto', display: 'flex', flexDirection: 'column', gap: 28 }}>
      <header style={{ display: 'flex', alignItems: 'flex-end', gap: 24 }}>
        <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', gap: 4 }}>
          <h1 className="t-page">Công việc</h1>
          <span className="t-c">Task gán nhãn ALCE đã tạo trong project {tasks.data?.sandbox_project ?? 'sandbox'} của CVAT</span>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: 8 }}>
          <Connection />
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            {tasks.data && <span className="t-c nw">Đồng bộ lúc {clock.format(new Date(tasks.data.synced_at))}</span>}
            <button type="button" className="btn btn-s" onClick={sync} disabled={tasks.isFetching} style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
              {tasks.isFetching ? <Spinner size={14} /> : <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M20 11a8 8 0 0 0-14.9-3M4 4v4h4M4 13a8 8 0 0 0 14.9 3M20 20v-4h-4" /></svg>}
              Đồng bộ từ CVAT
            </button>
          </div>
        </div>
      </header>

      {tasks.isPending ? <Skeleton height={280} />
        : tasks.error ? <Problem title="Không đọc được task từ CVAT" message={tasks.error.message} retry={sync} />
        : items.length === 0 ? <div style={{ padding: '48px 0', display: 'flex', flexDirection: 'column', gap: 8 }}>
          <h2 className="t-h">Chưa có task nào</h2>
          <p className="t-c">Mở một lô ảnh và bấm Gửi sang CVAT để tạo task theo từng phương án xử lý. <Link to="/" style={{ color: 'var(--acc)' }}>Đến lô ảnh</Link></p>
        </div>
        : <section aria-label="Task CVAT" style={{ display: 'flex', flexDirection: 'column', gap: 16, opacity: tasks.isFetching ? 0.7 : 1, transition: 'opacity .2s' }}>
          <div role="tablist" aria-label="Lọc theo trạng thái" style={{ display: 'flex', gap: 24, borderBottom: '1px solid var(--line)' }}>
            {FILTERS.filter(key => key === 'all' || key !== 'rejected' || counts.rejected).map(key =>
              <button key={key} type="button" role="tab" className="tab" aria-selected={filter === key} onClick={() => setFilter(key)}>
                {key === 'all' ? 'Tất cả' : STATE_NAME[key]} <span style={{ color: 'var(--t3)', fontWeight: 400 }}>{counts[key] ?? 0}</span>
              </button>)}
          </div>
          <div role="table" aria-label="Task gán nhãn">
            <div role="row" style={{ display: 'grid', gridTemplateColumns: COLUMNS, gap: 16, padding: '0 12px 8px', fontSize: 12, fontWeight: 500, color: 'var(--t2)', borderBottom: '1px solid var(--line2)' }}>
              <span role="columnheader">Phương án</span><span role="columnheader" style={{ textAlign: 'right' }}>Ảnh</span>
              <span role="columnheader">Trạng thái</span><span role="columnheader">Tiến độ</span>
              <span role="columnheader">Người gán</span><span role="columnheader">Cập nhật</span><span role="columnheader" />
            </div>
            {groups.length === 0 && <p className="t-c" style={{ padding: '24px 12px' }}>Không có task ở trạng thái này.</p>}
            {groups.map(group => { const first = group[0], images = group.reduce((sum, task) => sum + task.frames, 0)
              return <div key={`${first.batch_key}|${first.target}`} role="rowgroup">
                <div role="row" style={{ display: 'flex', alignItems: 'baseline', gap: 12, padding: '20px 12px 8px' }}>
                  {first.batch_id
                    ? <Link to={`/batch/${first.batch_id}`} onClick={() => setTarget(String(first.target) as Target)} className="t-h" style={{ textDecoration: 'none' }}>{first.batch_name}</Link>
                    : <span className="t-h" style={{ color: 'var(--t3)' }} title={`Mã lô ${first.batch_key}`}>Lô không còn trên máy chủ ALCE</span>}
                  <span className="t-c nw">Mục tiêu {targetLabel(first.target)}</span>
                  <span className="t-c nw">{images} ảnh</span>
                </div>
                {group.map(task => <TaskRow key={task.task_id} task={task} />)}
              </div> })}
          </div>
          <p className="t-c">Trạng thái và tiến độ đọc trực tiếp từ job CVAT. Chỉ hiển thị task do ALCE tạo trong project sandbox.</p>
        </section>}
    </div>
  </main>
}
