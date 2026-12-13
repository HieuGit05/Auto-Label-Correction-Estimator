import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useRef } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api'
import { useStudio } from '../context'
import { decisionName } from '../format'
import { DECISION_COLOR, DropZone, Mark, Problem, Skeleton, Spinner, TargetBlock, imageFiles } from '../kit'

export default function ImageUpload() {
  const { target, setTarget } = useStudio()
  const navigate = useNavigate()
  const cache = useQueryClient()
  const input = useRef<HTMLInputElement>(null)
  const predict = useMutation({
    mutationFn: api.predict,
    onSuccess: result => { cache.setQueryData(['image', result.image_id, false], result); navigate(`/image/${result.image_id}`) },
  })
  const cases = useQuery({ queryKey: ['cases', false], queryFn: () => api.cases(false) })
  const send = (files: File[]) => { if (files[0]) predict.mutate(files[0]) }

  return <main style={{ flex: 1, minWidth: 0, boxSizing: 'border-box', padding: '40px 48px 56px' }}>
    <div style={{ maxWidth: 1040, margin: '0 auto', display: 'flex', flexDirection: 'column', gap: 40 }}>
      <h1 className="t-page">Phân tích ảnh</h1>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <DropZone label="Tải một ảnh" title="Kéo một ảnh vào đây" hint="JPG hoặc PNG, ảnh đường phố 1280 × 720" onFiles={send} disabled={predict.isPending}
          side={<TargetBlock value={target} onChange={setTarget} />}>
          <button type="button" className="btn btn-p" disabled={predict.isPending} onClick={() => input.current?.click()}>
            {predict.isPending && <Spinner />}{predict.isPending ? 'Đang phân tích…' : 'Chọn ảnh'}</button>
          <input ref={input} type="file" accept="image/jpeg,image/png" hidden onChange={event => { send(imageFiles(event.target.files)); event.target.value = '' }} />
        </DropZone>
        {predict.error && <Problem title="Không phân tích được ảnh" message={predict.error.message} />}
      </div>

      <section aria-labelledby="samples" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <h2 id="samples" className="t-h">Ảnh mẫu BDD100K</h2>
        {cases.isPending ? <Skeleton height={150} />
          : cases.error ? <Problem title="Không tải được ảnh mẫu" message={cases.error.message} retry={() => void cases.refetch()} />
          : <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4,minmax(0,1fr))', gap: 20 }}>
            {cases.data.representative.map((item, index) => <Link key={item.image_id} className="pick" to={`/image/${item.image_id}`} aria-label={`Phân tích ảnh mẫu ${index + 1}`}
              style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <img src={api.imageUrl(item.image_id)} alt="" loading="lazy" style={{ width: '100%', aspectRatio: '16/9', objectFit: 'cover', borderRadius: 8, display: 'block', background: 'var(--panel)' }} />
              <span className="nw" style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 14 }}><Mark color={DECISION_COLOR[item.decision]} />{decisionName[item.decision]}</span>
            </Link>)}
          </div>}
      </section>
    </div>
  </main>
}
