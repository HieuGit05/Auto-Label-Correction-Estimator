import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, ChevronRight, Download, ExternalLink, Loader2, Lock, Send } from 'lucide-react'
import { api } from '../api'
import { duration, percent } from '../format'
import { DecisionChip, Problem, Skeleton } from '../ui'

const stateName: Record<string, string> = { new: 'chưa mở', 'in progress': 'đang làm', completed: 'xong', rejected: 'bị trả lại' }

/** One CVAT task per decision group; every frame keeps its own guidance tag. */
export function CvatPanel({ batchId, target }: { batchId: string; target: string }) {
  const cache = useQueryClient()
  const status = useQuery({ queryKey: ['cvat-status'], queryFn: api.cvatStatus, staleTime: 60_000 })
  const connected = status.data?.connected === true
  const plan = useQuery({ queryKey: ['cvat-plan', batchId, target], queryFn: () => api.cvatPlan(batchId, target), enabled: connected })
  const refresh = () => void cache.invalidateQueries({ queryKey: ['cvat-plan', batchId, target] })
  const create = useMutation({ mutationFn: () => api.cvatCreate(batchId, target), onSuccess: refresh })
  const exported = useMutation({ mutationFn: () => api.cvatExport(batchId, target) })

  if (status.isPending) return <Skeleton height={120} />
  if (!connected) return <p className="st-muted">CVAT chưa kết nối{status.data?.error ? `: ${status.data.error}` : status.error ? `: ${status.error.message}` : '.'}</p>
  if (plan.isPending) return <Skeleton height={160} />
  if (plan.error) return <Problem title="Không lập được kế hoạch task" message={plan.error.message} retry={refresh} />
  const tasks = plan.data.tasks
  const created = tasks.filter(task => task.status.exists).length
  const writable = plan.data.writes_enabled

  return <div className="st-panel" style={{ overflow: 'hidden' }}>
    <table className="st-table">
      <thead><tr><th>Nhóm</th><th className="num">Ảnh</th><th className="num">Nhãn AI đưa vào</th><th>Task</th></tr></thead>
      <tbody>{tasks.map(task => <tr key={task.task_name}>
        <td><DecisionChip decision={task.decision} size="sm" /></td>
        <td className="num">{task.images.length}</td>
        <td className="num">{task.empty_prelabels ? <span className="st-dim">không, vẽ mới</span> : task.images.reduce((sum, image) => sum + image.prelabels, 0)}</td>
        <td>{task.status.exists
          ? <span className="st-row" style={{ gap: 8 }}>
            <a className="st-link" href={task.status.url} target="_blank" rel="noreferrer">#{task.status.task_id} <ExternalLink size={14} /></a>
            <span className="st-dim" style={{ fontSize: 13 }}>{task.status.jobs?.map(job => stateName[job.state] ?? job.state).join(', ')}</span>
          </span>
          : <span className="st-dim">chưa tạo</span>}</td>
      </tr>)}</tbody>
    </table>

    <details className="st-details" style={{ padding: '0 16px' }}>
      <summary><ChevronRight size={17} /> Hướng dẫn gắn vào từng ảnh</summary>
      <div><table className="st-table">
        <thead><tr><th>Ảnh</th><th>Cách xử lý</th><th className="num">Thời gian</th><th className="num">Lỗi còn lại</th></tr></thead>
        <tbody>{tasks.flatMap(task => task.images.map(image => <tr key={image.frame_name}>
          <td style={{ fontFamily: 'ui-monospace, monospace', fontSize: 13 }}>{image.image_id}</td>
          <td>{image.guidance.alce_option}</td>
          <td className="num">{duration(Number(image.guidance.alce_predicted_seconds))}</td>
          <td className="num">{percent(Number(image.guidance.alce_predicted_error_rate))}</td>
        </tr>))}</tbody>
      </table></div>
    </details>

    <div className="st-row" style={{ padding: 16, borderTop: '1px solid var(--st-line)' }}>
      {writable
        ? <button type="button" className="st-button" onClick={() => create.mutate()} disabled={create.isPending || created === tasks.length}>
          {create.isPending ? <Loader2 size={16} className="st-spin" /> : created === tasks.length ? <Check size={16} /> : <Send size={16} />}
          {created === tasks.length ? 'Đã tạo đủ task' : `Tạo ${tasks.length - created} task`}
        </button>
        : <span className="st-pill"><Lock size={13} /> Chỉ đọc: máy chủ chưa bật quyền ghi</span>}
      <button type="button" className="st-button ghost" onClick={() => exported.mutate()} disabled={!created || exported.isPending}>
        {exported.isPending ? <Loader2 size={16} className="st-spin" /> : <Download size={16} />} Xuất nhãn cuối
      </button>
      <span className="st-spacer" />
      <span className="st-dim" style={{ fontSize: 13 }}>{status.data?.sandbox_project}</span>
    </div>
    {create.error && <div style={{ padding: '0 16px 16px' }}><Problem title="Tạo task thất bại" message={create.error.message} /></div>}
    {exported.error && <div style={{ padding: '0 16px 16px' }}><Problem title="Xuất nhãn thất bại" message={exported.error.message} /></div>}
    {exported.data && <ul style={{ margin: 0, padding: '0 16px 16px 34px', fontSize: 14 }} className="st-muted">
      {exported.data.tasks.map(task => <li key={task.task_name}>{task.boxes} box, {task.alce_metadata_removed ? 'đã gỡ dữ liệu ALCE' : 'còn dữ liệu ALCE'} → <code>{task.final_file}</code></li>)}
    </ul>}
  </div>
}
