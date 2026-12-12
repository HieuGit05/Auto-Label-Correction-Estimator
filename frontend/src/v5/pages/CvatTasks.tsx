import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { CheckCircle2, CircleAlert, Download, ExternalLink, Plus, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { Badge, Button, Loading, PageHeader, State } from '../../components/ui'
import { v5Api } from '../api'
import { decisionLabel, number, subModeLabel, workflowName } from '../format'
import type { CvatStatus } from '../types'

const workflowContent: Record<string, string> = {
  quick_review: 'Chỉ pre-label',
  targeted_model: 'Pre-label + box flags + missing regions',
  full_review: 'Pre-label + cảnh báo hỗ trợ (gợi ý box, mọi vùng sót)',
  manual: 'Task trống (không pre-label)',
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
      <Check ok={status.authenticated} label="Xác thực (Personal Access Token phía server)" detail={status.user_is_admin ? 'user admin' : undefined} />
      <Check ok={status.versions_compatible} label="Tương thích server / SDK" detail={`server ${status.server_version ?? '—'} · SDK ${status.sdk_version ?? '—'}`} />
      <Check ok={status.sandbox_exists} label={`Project sandbox ${status.sandbox_project ?? ''}`} detail={status.sandbox_id != null ? `id ${status.sandbox_id}` : undefined} />
      <Check ok={status.can_write_sandbox} label="Quyền ghi trên sandbox" />
      <Check ok={status.schema_ready} label="Label schema BDD100K + thuộc tính alce_*" detail={status.schema_ready ? undefined : `cần thêm: ${pending.join('; ')}`} />
      <Check ok={status.import_format_available} label="Import format" />
      <Check ok={status.export_format_available} label="Export format" />
      <Check ok={status.writes_enabled} label="Ghi được bật trên API" detail={status.writes_enabled ? undefined : 'khởi động alce v5-serve --cvat-write để bật'} />
    </ul>
    <p className="v5-footnote">Chỉ dùng project sandbox SIMULATED; không đụng tới project và task khác. Credential nằm ở biến môi trường phía server, không bao giờ gửi xuống trình duyệt.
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
    <PageHeader title="CVAT Tasks" subtitle="Tạo task theo workflow được đề xuất trong project sandbox, đồng bộ trạng thái và export annotation cuối (đã bỏ metadata alce_*)." />
    <div className="v5-workspace">
      <div className="v5-left v5-stack">
        <section className="v5-card">
          <div className="v5-card-head"><h3>Chọn ảnh</h3></div>
          <form className="v5-filters" onSubmit={event => { event.preventDefault(); setParams(draft ? { image: draft.trim() } : {}) }}>
            <input value={draft} onChange={event => setDraft(event.target.value)} placeholder="image_id" aria-label="image_id" list="v5-cvat-images" />
            <datalist id="v5-cvat-images">{catalog.data?.items.map(item => <option key={item.image_id} value={item.image_id}>{decisionLabel[item.decision]}</option>)}</datalist>
            <Button type="submit">Xem preview</Button>
          </form>
        </section>
        {!imageId ? <State title="Chưa chọn ảnh" description="Nhập image_id (final_test hoặc ảnh tải lên) để xem nội dung task sẽ tạo." /> :
          preview.isPending ? <Loading /> : preview.isError ? <State title="Không tạo được preview" description={preview.error.message} retry={() => void preview.refetch()} /> :
          <section className="v5-card">
            <div className="v5-card-head"><h3>Task preview · <span className="mono">{preview.data.task_name}</span></h3>
              <Badge tone="blue">{workflowName(preview.data.workflow)}</Badge></div>
            <div className="v5-operations">
              <div><small>Quyết định</small><b>{decisionLabel[preview.data.decision]}{preview.data.correction_sub_mode ? ` · ${subModeLabel[preview.data.correction_sub_mode]}` : ''}</b></div>
              <div><small>Pre-label</small><b className="tabular">{preview.data.prelabel_count}</b></div>
              <div><small>Box gắn cờ</small><b className="tabular">{preview.data.flagged_objects}</b></div>
              <div><small>Vùng sót</small><b className="tabular">{preview.data.missing_regions}</b></div>
            </div>
            <p className="v5-text">Nội dung task: <b>{workflowContent[preview.data.workflow]}</b>{preview.data.empty_task && ' — task trống.'}</p>
            {preview.data.workflow === 'targeted_model' && preview.data.flagged_objects === 0 && <p className="v5-footnote">Policy Targeted đã khóa không gắn cờ box nào trên ảnh này (trên final_test trung bình 0 cờ pre-label/ảnh); cờ chủ yếu là vùng sót.</p>}
            <div className="v5-split">
              <div className="v5-table-wrap v5-scroll"><table className="v5-table">
                <thead><tr><th>#</th><th>Class</th><th>alce_flag</th><th>p lỗi</th></tr></thead>
                <tbody>{preview.data.boxes.map(box => <tr key={box.pred_id}><td>{box.pred_id}</td><td>{box.class_name}</td><td>{box.flag}</td><td>{number(box.error_probability)}</td></tr>)}</tbody>
              </table></div>
              <div className="v5-table-wrap v5-scroll"><table className="v5-table">
                <thead><tr><th>Vùng</th><th>Nguồn</th><th>Expected</th></tr></thead>
                <tbody>{preview.data.regions.map(region => <tr key={region.source + region.key}><td>{region.key}</td><td>{region.source}</td><td>{number(region.expected_objects)}</td></tr>)}</tbody>
              </table>{!preview.data.regions.length && <p className="v5-footnote">Không có vùng sót trong task.</p>}</div>
            </div>
            <div className="v5-actions">
              <Button variant="default" disabled={!canCreate || create.isPending} title={createBlocker} onClick={() => create.mutate()}><Plus size={14} /> {create.isPending ? 'Đang tạo…' : 'Create Task'}</Button>
              <Button asChild={!!taskUrl} disabled={!taskUrl}>{taskUrl ? <a href={taskUrl} target="_blank" rel="noreferrer"><ExternalLink size={14} /> Open in CVAT</a> : <span><ExternalLink size={14} /> Open in CVAT</span>}</Button>
              <Button disabled={sync.isPending} onClick={() => sync.mutate()}><RefreshCw size={14} /> Sync Status</Button>
              <Button disabled={!task?.exists || exportFinal.isPending} onClick={() => exportFinal.mutate()}><Download size={14} /> Export Final Annotations</Button>
            </div>
            {createBlocker && !task?.exists && <p className="v5-footnote">Create Task bị khóa: {createBlocker}.</p>}
            {create.isError && <p className="v5-footnote bad">{create.error.message}</p>}
            {create.data && <p className="v5-footnote">{create.data.created ? 'Đã tạo' : 'Đã có sẵn'} task #{create.data.task_id} · {create.data.shapes_imported} shape.</p>}
            {task && <p className="v5-footnote">Trạng thái: {task.exists ? `task #${task.task_id} · ${task.status} · ${task.shapes} shape · ${task.jobs?.map(job => `job ${job.job_id} ${job.stage}/${job.state}`).join(', ')}` : 'chưa có task trong sandbox'}.</p>}
            {sync.isError && <p className="v5-footnote bad">{sync.error.message}</p>}
            {exportFinal.isError && <p className="v5-footnote bad">{exportFinal.error.message}</p>}
            {exportFinal.data && <p className="v5-footnote">Đã export {exportFinal.data.boxes} box ({exportFinal.data.classes.join(', ')}) → {exportFinal.data.final_file}. Metadata alce_* {exportFinal.data.alce_metadata_removed ? 'đã được loại bỏ' : 'VẪN CÒN'}.</p>}
          </section>}
      </div>
      <aside className="v5-right">
        {status.isPending ? <Loading /> : status.isError ? <State title="Không kiểm tra được CVAT" description={status.error.message} retry={() => void status.refetch()} /> : <Connection status={status.data} />}
        <section className="v5-card">
          <div className="v5-card-head"><h3>Nội dung task theo workflow</h3></div>
          <ul className="v5-plain">{Object.entries(workflowContent).map(([name, text]) => <li key={name}><b>{workflowName(name)}:</b> {text}</li>)}</ul>
        </section>
      </aside>
    </div>
  </div>
}
