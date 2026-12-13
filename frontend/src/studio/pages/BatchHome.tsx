import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ChevronRight, Loader2, Sparkles, X } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api'
import { useStudio } from '../context'
import { percent, seconds } from '../format'
import type { BatchView } from '../types'
import { Dropzone, ImageTile, Problem, Skeleton } from '../ui'

// Demo scope only; the server enforces the configured limit (configs/v5/product.yaml).
const DEMO_BATCH_LIMIT = 10
const date = new Intl.DateTimeFormat('vi-VN', { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit' })

export default function BatchHome() {
  const { target } = useStudio()
  const navigate = useNavigate()
  const cache = useQueryClient()
  const [files, setFiles] = useState<File[]>([])
  const previews = useMemo(() => files.map(file => URL.createObjectURL(file)), [files])
  useEffect(() => () => previews.forEach(URL.revokeObjectURL), [previews])
  const batches = useQuery({ queryKey: ['batches'], queryFn: api.batches })
  const cases = useQuery({ queryKey: ['cases', true], queryFn: () => api.cases(true) })
  const open = (view: BatchView) => {
    cache.setQueryData(['batch', view.batch.batch_id, target], view)
    void cache.invalidateQueries({ queryKey: ['batches'] })
    navigate(`/batch/${view.batch.batch_id}`)
  }
  const upload = useMutation({ mutationFn: () => api.uploadBatch(files, `Lô ${files.length} ảnh`), onSuccess: open })
  const sample = useMutation({ mutationFn: () => api.sampleBatch(undefined, 'Lô mẫu BDD100K'), onSuccess: open })
  const busy = upload.isPending || sample.isPending
  const error = upload.error ?? sample.error

  return <div className="st-page">
    <h1 className="st-title" style={{ marginBottom: 6 }}>Lập kế hoạch gán nhãn cho một lô ảnh</h1>
    <p className="st-muted" style={{ marginBottom: 24, maxWidth: 640 }}>ALCE ước tính lỗi của nhãn AI trên từng ảnh, rồi chọn cách xử lý rẻ nhất để cả lô đạt mục tiêu lỗi.</p>

    <div className="st-split">
      <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
        {files.length === 0
          ? <Dropzone multiple disabled={busy} onFiles={picked => setFiles(picked.slice(0, DEMO_BATCH_LIMIT))} title="Thả ảnh vào đây" hint={`Tối đa ${DEMO_BATCH_LIMIT} ảnh JPG/PNG trong bản demo`} />
          : <div className="st-panel" style={{ padding: 20 }}>
            <div className="st-row" style={{ marginBottom: 14 }}>
              <strong style={{ fontSize: 18 }}>{files.length} ảnh</strong>
              <span className="st-spacer" />
              <button type="button" className="st-button ghost small" onClick={() => setFiles([])} disabled={busy}><X size={15} /> Bỏ chọn</button>
            </div>
            <div className="st-files">{previews.map((url, index) => <img key={url} src={url} alt={files[index].name} className="st-thumb-mini" />)}</div>
            <button type="button" className="st-button" style={{ marginTop: 18, width: '100%' }} onClick={() => upload.mutate()} disabled={busy}>
              {upload.isPending ? <><Loader2 size={17} className="st-spin" /> Đang phân tích…</> : `Lập kế hoạch cho ${files.length} ảnh`}
            </button>
          </div>}
        <div className="st-row">
          <span className="st-muted">Chưa có ảnh?</span>
          <button type="button" className="st-button ghost small" onClick={() => sample.mutate()} disabled={busy}>
            {sample.isPending ? <Loader2 size={15} className="st-spin" /> : <Sparkles size={15} />} Dùng {DEMO_BATCH_LIMIT} ảnh mẫu BDD100K
          </button>
        </div>
        {error && <Problem title="Không lập được kế hoạch" message={error.message} />}
      </div>

      <section aria-labelledby="recent" className="st-panel" style={{ padding: '18px 20px' }}>
        <h2 id="recent" className="st-heading" style={{ marginBottom: 8 }}>Lô gần đây</h2>
        {batches.isPending ? <Skeleton height={180} /> : batches.error ? <Problem title="Không tải được danh sách lô" message={batches.error.message} retry={() => void batches.refetch()} />
          : batches.data.items.length === 0 ? <p className="st-muted" style={{ paddingTop: 12 }}>Chưa có lô nào.</p>
          : <nav className="st-list">{[...batches.data.items].sort((a, b) => b.created_at - a.created_at).map(batch => <Link key={batch.batch_id} to={`/batch/${batch.batch_id}`}>
            <div style={{ flex: 1, minWidth: 0 }}><div className="title">{batch.name}</div><div className="meta">{batch.image_ids.length} ảnh · {date.format(batch.created_at * 1000)}</div></div>
            <ChevronRight size={18} className="st-dim" />
          </Link>)}</nav>}
      </section>
    </div>

    <section className="st-section" aria-labelledby="cases">
      <h2 id="cases" className="st-heading" style={{ marginBottom: 14 }}>Ảnh tiêu biểu theo quyết định</h2>
      {cases.isPending ? <Skeleton height={220} /> : cases.error ? <Problem title="Không tải được ảnh tiêu biểu" message={cases.error.message} /> : <>
        <div className="st-gallery">{cases.data.representative.map(item => <ImageTile key={item.image_id} imageId={item.image_id} imageUrl={api.imageUrl(item.image_id)}
          decision={item.decision} to={`/image/${item.image_id}`}
          primary={<><span className="st-muted">{item.rule.includes('0.9') ? 'Ca nặng (phân vị 90)' : 'Ca điển hình (trung vị)'}</span><b>{seconds(item.predicted_workload)}</b></>} />)}</div>
        {cases.data.mispredicted && cases.data.mispredicted.length > 0 && <details className="st-details" style={{ marginTop: 24 }}>
          <summary><ChevronRight size={17} /> Ca ALCE đoán sai <span className="st-pill truth">theo nhãn chuẩn, chỉ để đánh giá</span></summary>
          <div className="st-gallery">{cases.data.mispredicted.map(item => <ImageTile key={item.image_id} imageId={item.image_id} imageUrl={api.imageUrl(item.image_id)}
            decision={item.decision} to={`/image/${item.image_id}?evaluation=1`}
            primary={<><span className="st-muted">Dự đoán {percent(item.predicted_weighted_error_rate)}</span><b>Thực tế {percent(item.realized_weighted_error_rate)}</b></>} />)}</div>
        </details>}
      </>}
    </section>
  </div>
}
