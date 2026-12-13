import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { CheckCircle2, CircleAlert, Download, ExternalLink, Plus, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { Badge, Button, Loading, PageHeader, State } from '../../components/ui'
import { v5Api } from '../api'
import { decisionLabel, number, subModeLabel, workflowName } from '../format'
import type { CvatStatus } from '../types'

const workflowContent: Record<string, string> = {
  quick_review: 'Chỉ có nhãn AI (pre-label)',
  targeted_model: 'Nhãn AI + box được đánh dấu + vùng cần kiểm tra',
  full_review: 'Nhãn AI + gợi ý cho từng box + mọi vùng cần kiểm tra',
  manual: 'Task trống, không có nhãn AI',
}

function Check({ ok, label, detail }: { ok: boolean | undefined; label: string; detail?: string }) {
  return <li className={ok ? 'ok' : 'fail'}>{ok ? <CheckCircle2 size={15} /> : <CircleAlert size={15} />}<span>{label}</span>{detail && <small className="muted">{detail}</small>}</li>
}

function Connection({ status }: { status: CvatStatus }) {
  const changes = status.schema_changes as { box_attributes_to_add?: Record<string, string[]>; region_label_to_add?: boolean; missing_bdd_classes?: string[] } | undefined
  const pending = [...(changes?.missing_bdd_classes ?? []).map(name => 'label ' + name), ...(changes?.region_label_to_add ? ['label alce_check_region'] : []),
    ...(Object.keys(changes?.box_attributes_to_add ?? {}).length ? [`thuộc tính alce_* cho ${Object.keys(changes?.box_attributes_to_add ?? {}).length} label`] : [])]
  return <section className="v5-card">
    <div className="v5-card-head"><h3>Kết nối CVAT</h3><Badge tone={status.connected ? 'green' : 'red'}>{status.connected ? 'Đã kết nối' : 'Không kết nối'}</Badge></div>
    {status.error && <p className="v5-footnote bad">{status.error}</p>}
    <ul className="v5-checks">
      <Check ok={status.connected} label="Kết nối server" />
      <Check ok={status.authenticated} label="Xác thực bằng token phía máy chủ" detail={status.user_is_admin ? 'quyền quản trị' : undefined} />
      <Check ok={status.versions_compatible} label="Phiên bản máy chủ và SDK tương thích" detail={`server ${status.server_version ?? '—'} · SDK ${status.sdk_version ?? '—'}`} />
      <Check ok={status.sandbox_exists} label={`Project sandbox ${status.sandbox_project ?? ''}`} detail={status.sandbox_id != null ? `id ${status.sandbox_id}` : undefined} />
      <Check ok={status.can_write_sandbox} label="Quyền ghi trên project sandbox" />
      <Check ok={status.schema_ready} label="Nhãn BDD100K và thuộc tính cảnh báo của ALCE" detail={status.schema_ready ? undefined : `cần thêm: ${pending.join('; ')}`} />
      <Check ok={status.import_format_available} label="Định dạng nhập" />
      <Check ok={status.export_format_available} label="Định dạng xuất" />
      <Check ok={status.writes_enabled} label="Cho phép tạo task" detail={status.writes_enabled ? undefined : 'API đang ở chế độ chỉ đọc (bật bằng alce v5-serve --cvat-write)'} />
    </ul>
    <p className="v5-footnote">Chỉ dùng project sandbox SIMULATED, không đụng tới project và task khác. Thông tin xác thực nằm ở máy chủ, không bao giờ gửi xuống trình duyệt.
      {status.sandbox_tasks && ` Task hiện có trong sandbox: ${status.sandbox_tasks.length}.`}</p>
  </section>
}

export default function CvatTasks() {
  const [params, setParams] = useSearchParams()
  const [draft, setDraft] = useState(params.get('image') ?? '')
  const imageId = params.get('image') ?? ''
  const cache = useQueryClient()
  const status = useQuery({ queryKey: ['v5', 'cvat', 'status'], queryFn: v5Api.cvatStatus, staleTime: 60_000 })
  const preview = useQuery({ queryKey: ['v5', 'cvat', 'preview', imageId], queryFn: () => v5Api.cvatPreview(imageId), enabled: !!imageId })
  const catalog = useQuery({ queryKey: ['v5', 'catalog', '', 0], queryFn: () => v5Api.catalog(0, 50) })
  const refresh = () => { void cache.invalidateQueries({ queryKey: ['v5', 'cvat'] }) }
  const create = useMutation({ mutationFn: () => v5Api.cvatCreate(imageId), onSuccess: refresh })
  const sync = useMutation({ mutationFn: () => v5Api.cvatSync(imageId) })
  const exportFinal = useMutation({ mutationFn: () => v5Api.cvatExportFinal(imageId) })
  const task = sync.data ?? preview.data?.task
  const canCreate = !!status.data?.writes_enabled && !!status.data?.schema_ready && !!preview.data && !task?.exists
  const createBlocker = !status.data?.writes_enabled ? 'API đang ở chế độ chỉ đọc' : !status.data?.schema_ready ? 'Schema sandbox chưa sẵn sàng' : task?.exists ? 'Task đã tồn tại (idempotent)' : ''
  const taskUrl = create.data?.url ?? task?.url
  return <div className="v5-page">
    <PageHeader title="Công việc gán nhãn" subtitle="Tạo task CVAT theo phương án đề xuất trong project sandbox, theo dõi trạng thái và xuất nhãn cuối cùng (đã bỏ thông tin cảnh báo của ALCE)." />
    <div className="v5-workspace">
      <div className="v5-left v5-stack">
        <section className="v5-card">
          <div className="v5-card-head"><h3>Chọn ảnh</h3></div>
          <form className="v5-filters" onSubmit={event => { event.preventDefault(); setParams(draft ? { image: draft.trim() } : {}) }}>
            <input value={draft} onChange={event => setDraft(event.target.value)} placeholder="Mã ảnh" aria-label="Mã ảnh" list="v5-cvat-images" />
            <datalist id="v5-cvat-images">{catalog.data?.items.map(item => <option key={item.image_id} value={item.image_id}>{decisionLabel[item.decision]}</option>)}</datalist>
            <Button type="submit">Xem trước</Button>
          </form>
        </section>
        {!imageId ? <State title="Chưa chọn ảnh" description="Nhập mã ảnh (ảnh kiểm thử hoặc ảnh tải lên) để xem nội dung task sẽ tạo." /> :
          preview.isPending ? <Loading /> : preview.isError ? <State title="Không tạo được bản xem trước" description={preview.error.message} retry={() => void preview.refetch()} /> :
          <section className="v5-card">
            <div className="v5-card-head"><h3>Xem trước task · <span className="mono">{preview.data.task_name}</span></h3>
              <Badge tone="blue">{workflowName(preview.data.workflow)}</Badge></div>
            <div className="v5-operations">
              <div><small>Phương án</small><b>{decisionLabel[preview.data.decision]}{preview.data.correction_sub_mode ? ` · ${subModeLabel[preview.data.correction_sub_mode]}` : ''}</b></div>
              <div><small>Box AI</small><b className="tabular">{preview.data.prelabel_count}</b></div>
              <div><small>Box được đánh dấu</small><b className="tabular">{preview.data.flagged_objects}</b></div>
              <div><small>Vùng cần kiểm tra</small><b className="tabular">{preview.data.missing_regions}</b></div>
            </div>
            <p className="v5-text">Nội dung task: <b>{workflowContent[preview.data.workflow]}</b>{preview.data.empty_task && ' — task trống.'}</p>
            {preview.data.workflow === 'targeted_model' && preview.data.flagged_objects === 0 && <p className="v5-footnote">Chính sách Chỉnh sửa có trọng tâm đã khóa không đánh dấu box nào trên ảnh này, vì kiểm tra một box tốn hơn sửa nó; phần đánh dấu chủ yếu là vùng cần kiểm tra.</p>}
            <div className="v5-split">
              <div className="v5-table-wrap v5-scroll"><table className="v5-table">
                <thead><tr><th>#</th><th>Lớp</th><th>Cảnh báo</th><th>Xác suất lỗi</th></tr></thead>
                <tbody>{preview.data.boxes.map(box => <tr key={box.pred_id}><td>{box.pred_id}</td><td>{box.class_name}</td><td>{box.flag}</td><td>{number(box.error_probability)}</td></tr>)}</tbody>
              </table></div>
              <div className="v5-table-wrap v5-scroll"><table className="v5-table">
                <thead><tr><th>Vùng</th><th>Nguồn</th><th>Số vật kỳ vọng</th></tr></thead>
                <tbody>{preview.data.regions.map(region => <tr key={region.source + region.key}><td>{region.key}</td><td>{region.source}</td><td>{number(region.expected_objects)}</td></tr>)}</tbody>
              </table>{!preview.data.regions.length && <p className="v5-footnote">Task không có vùng cần kiểm tra.</p>}</div>
            </div>
            <div className="v5-actions">
              <Button variant="default" disabled={!canCreate || create.isPending} title={createBlocker} onClick={() => create.mutate()}><Plus size={14} /> {create.isPending ? 'Đang tạo…' : 'Tạo task'}</Button>
              <Button asChild={!!taskUrl} disabled={!taskUrl}>{taskUrl ? <a href={taskUrl} target="_blank" rel="noreferrer"><ExternalLink size={14} /> Mở trong CVAT</a> : <span><ExternalLink size={14} /> Mở trong CVAT</span>}</Button>
              <Button disabled={sync.isPending} onClick={() => sync.mutate()}><RefreshCw size={14} /> Cập nhật trạng thái</Button>
              <Button disabled={!task?.exists || exportFinal.isPending} onClick={() => exportFinal.mutate()}><Download size={14} /> Xuất nhãn cuối cùng</Button>
            </div>
            {createBlocker && !task?.exists && <p className="v5-footnote">Chưa thể tạo task: {createBlocker}.</p>}
            {create.isError && <p className="v5-footnote bad">{create.error.message}</p>}
            {create.data && <p className="v5-footnote">{create.data.created ? 'Đã tạo' : 'Đã có sẵn'} task #{create.data.task_id} · {create.data.shapes_imported} đối tượng.</p>}
            {task && <p className="v5-footnote">Trạng thái: {task.exists ? `task #${task.task_id} · ${task.status} · ${task.shapes} đối tượng · ${task.jobs?.map(job => `job ${job.job_id} ${job.stage}/${job.state}`).join(', ')}` : 'chưa có task trong sandbox'}.</p>}
            {sync.isError && <p className="v5-footnote bad">{sync.error.message}</p>}
            {exportFinal.isError && <p className="v5-footnote bad">{exportFinal.error.message}</p>}
            {exportFinal.data && <p className="v5-footnote">Đã xuất {exportFinal.data.boxes} box ({exportFinal.data.classes.join(', ')}) → {exportFinal.data.final_file}. Thông tin cảnh báo của ALCE {exportFinal.data.alce_metadata_removed ? 'đã được loại bỏ' : 'VẪN CÒN'}.</p>}
          </section>}
      </div>
      <aside className="v5-right">
        {status.isPending ? <Loading /> : status.isError ? <State title="Không kiểm tra được CVAT" description={status.error.message} retry={() => void status.refetch()} /> : <Connection status={status.data} />}
        <section className="v5-card">
          <div className="v5-card-head"><h3>Nội dung task theo phương án</h3></div>
          <ul className="v5-plain">{Object.entries(workflowContent).map(([name, text]) => <li key={name}><b>{workflowName(name)}:</b> {text}</li>)}</ul>
        </section>
      </aside>
    </div>
  </div>
}
