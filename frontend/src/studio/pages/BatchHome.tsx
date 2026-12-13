import { useMutation, useQueries, useQuery, useQueryClient } from '@tanstack/react-query'
import { useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api'
import { useStudio } from '../context'
import { decisionName, fixed, secondsValue } from '../format'
import { DECISION_COLOR, DECISION_ORDER, DropZone, Mark, Problem, Skeleton, Spinner, TargetBlock, imageFiles } from '../kit'
import type { BatchView } from '../types'

// Demo scope; the server enforces the configured limit (configs/v5/product.yaml) and returns a readable error.
const BATCH_LIMIT = 10

export default function BatchHome() {
  const { target, setTarget } = useStudio()
  const navigate = useNavigate()
  const cache = useQueryClient()
  const fileInput = useRef<HTMLInputElement>(null)
  const folderInput = useRef<HTMLInputElement>(null)
  const [tooMany, setTooMany] = useState(0)
  const open = (view: BatchView) => {
    cache.setQueryData(['batch', view.batch.batch_id, target], view)
    void cache.invalidateQueries({ queryKey: ['batches'] })
    navigate(`/batch/${view.batch.batch_id}`)
  }
  const upload = useMutation({ mutationFn: (files: File[]) => api.uploadBatch(files, `Lô ${files.length} ảnh`), onSuccess: open })
  const sample = useMutation({ mutationFn: () => api.sampleBatch(undefined, 'Lô mẫu BDD100K'), onSuccess: open })
  const busy = upload.isPending || sample.isPending
  const error = upload.error ?? sample.error
  const send = (files: File[]) => {
    setTooMany(0)
    if (!files.length) return
    if (files.length > BATCH_LIMIT) { setTooMany(files.length); return }
    upload.mutate(files)
  }

  const batches = useQuery({ queryKey: ['batches'], queryFn: api.batches })
  const recent = [...(batches.data?.items ?? [])].sort((a, b) => b.created_at - a.created_at)
  const plans = useQueries({ queries: recent.map(batch => ({ queryKey: ['batch', batch.batch_id, target], queryFn: () => api.batch(batch.batch_id, target) })) })

  return <main style={{ flex: 1, minWidth: 0, boxSizing: 'border-box', padding: '40px 48px 56px' }}>
    <div style={{ maxWidth: 1040, margin: '0 auto', display: 'flex', flexDirection: 'column', gap: 40 }}>
      <h1 className="t-page">Lô ảnh</h1>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <DropZone label="Tạo lô mới" title="Kéo ảnh hoặc thư mục vào đây" hint={`JPG hoặc PNG, tối đa ${BATCH_LIMIT} ảnh mỗi lô`} onFiles={send} disabled={busy}
          side={<TargetBlock value={target} onChange={setTarget} />}>
          <button type="button" className="btn btn-p" disabled={busy} onClick={() => fileInput.current?.click()}>
            {upload.isPending && <Spinner />}{upload.isPending ? 'Đang phân tích…' : 'Chọn ảnh'}</button>
          <button type="button" className="btn btn-s" disabled={busy} onClick={() => folderInput.current?.click()}>Chọn thư mục</button>
          <button type="button" className="btn" disabled={busy} style={{ color: 'var(--t2)' }} onClick={() => sample.mutate()}>
            {sample.isPending && <Spinner />}Dùng {BATCH_LIMIT} ảnh mẫu</button>
          <input ref={fileInput} type="file" accept="image/jpeg,image/png" multiple hidden onChange={event => { send(imageFiles(event.target.files)); event.target.value = '' }} />
          <input ref={folderInput} type="file" hidden multiple onChange={event => { send(imageFiles(event.target.files)); event.target.value = '' }}
            {...{ webkitdirectory: '' }} />
        </DropZone>
        {tooMany > 0 && <Problem title={`Đã chọn ${tooMany} ảnh`} message={`Mỗi lô tối đa ${BATCH_LIMIT} ảnh. Hãy chọn ít ảnh hơn.`} />}
        {error && <Problem title="Không lập được kế hoạch" message={error.message} />}
      </div>

      <section aria-labelledby="recent" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        <h2 id="recent" className="t-h" style={{ marginBottom: 4 }}>Gần đây</h2>
        {batches.isPending ? <Skeleton height={136} />
          : batches.error ? <Problem title="Không tải được danh sách lô" message={batches.error.message} retry={() => void batches.refetch()} />
          : recent.length === 0 ? <p className="t-c">Chưa có lô nào. Kéo ảnh vào ô phía trên để tạo lô đầu tiên.</p>
          : <>
            <div className="row t-c" style={{ height: 32 }}><span>Lô</span><span style={{ textAlign: 'right' }}>Ảnh</span><span style={{ textAlign: 'right' }}>Công sức</span><span>Lỗi nhãn</span><span>Quyết định</span></div>
            {recent.map((batch, index) => {
              const plan = plans[index]?.data?.plan
              return <Link key={batch.batch_id} className="row" to={`/batch/${batch.batch_id}`} style={{ borderTop: '1px solid var(--line)' }}>
                <span style={{ display: 'flex', alignItems: 'center', gap: 12, minWidth: 0 }}>
                  {batch.image_ids[0] ? <img src={api.imageUrl(batch.image_ids[0])} alt="" style={{ width: 64, height: 36, objectFit: 'cover', borderRadius: 4, flex: 'none' }} /> : <span style={{ width: 64, height: 36, borderRadius: 4, background: 'var(--raised)', flex: 'none' }} />}
                  <span className="nw" style={{ fontSize: 14, fontWeight: 500, overflow: 'hidden', textOverflow: 'ellipsis' }} title={batch.name}>{batch.name}</span>
                </span>
                <span className="nw" style={{ textAlign: 'right' }}>{batch.image_ids.length}</span>
                {plan ? <>
                  <span className="nw" style={{ textAlign: 'right', fontWeight: 500 }}>{secondsValue(plan.proposed?.total_workload)} s</span>
                  <span className="nw"><span style={{ color: 'var(--t2)' }}>{fixed(plan.unreviewed_weighted_error_rate * 100)}% →</span> <strong>{fixed((plan.proposed?.weighted_error_rate ?? NaN) * 100)}%</strong></span>
                  <span className="nw" style={{ display: 'flex', gap: 16 }}>{DECISION_ORDER.filter(decision => plan.decision_counts[decision]).map(decision =>
                    <span key={decision} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}><Mark color={DECISION_COLOR[decision]} />{decisionName[decision]} {plan.decision_counts[decision]}</span>)}</span>
                </> : plans[index]?.error ? <span className="t-c" style={{ gridColumn: 'span 3' }}>Không tải được kế hoạch</span>
                  : <><Skeleton height={14} /><Skeleton height={14} /><Skeleton height={14} /></>}
              </Link>
            })}
          </>}
      </section>
    </div>
  </main>
}
