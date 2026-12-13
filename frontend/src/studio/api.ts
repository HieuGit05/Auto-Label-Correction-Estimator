// Studio API client: every number on screen comes from these calls (no fixture data).
import { request } from '../services/api'
import type { Analysis, BatchView, Batch, Cases, CvatCreated, CvatExported, CvatGroupTasks, CvatPlan, CvatStatus, Health, Research } from './types'

const id = (value: string) => encodeURIComponent(value)
const base = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')
const slow = () => AbortSignal.timeout(600_000)
const json = (body: unknown): RequestInit => ({ method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), signal: slow() })

export const api = {
  health: () => request<Health>('/v5/health', { signal: AbortSignal.timeout(10_000) }),
  image: (imageId: string, evaluation: boolean) => request<Analysis>(`/v5/images/${id(imageId)}${evaluation ? '?evaluation=true' : ''}`),
  imageUrl: (imageId: string) => `${base}/v5/images/${id(imageId)}/file`,
  predict: (file: File) => {
    const body = new FormData()
    body.append('image', file)
    return request<Analysis>('/v5/predict', { method: 'POST', body, signal: slow() })
  },
  batches: () => request<{ items: Batch[] }>('/v5/batches'),
  batch: (batchId: string, target: string) => request<BatchView>(`/v5/batches/${id(batchId)}?target=${target}`, { signal: slow() }),
  uploadBatch: (files: File[], name: string) => {
    const body = new FormData()
    files.forEach(file => body.append('images', file))
    return request<BatchView>(`/v5/batches?name=${id(name)}`, { method: 'POST', body, signal: slow() })
  },
  sampleBatch: (imageIds?: string[], name?: string) => request<BatchView>('/v5/batches/sample', json({ image_ids: imageIds ?? [], name: name ?? '' })),
  cvatGroupTasks: () => request<CvatGroupTasks>('/v5/cvat/group-tasks', { signal: AbortSignal.timeout(60_000) }),
  cvatStatus: () => request<CvatStatus>('/v5/cvat/status', { signal: AbortSignal.timeout(30_000) }),
  cvatPlan: (batchId: string, target: string) => request<CvatPlan>(`/v5/batches/${id(batchId)}/cvat?target=${target}`, { signal: slow() }),
  cvatCreate: (batchId: string, target: string) => request<CvatCreated>(`/v5/batches/${id(batchId)}/cvat?target=${target}`, { method: 'POST', signal: slow() }),
  cvatExport: (batchId: string, target: string) => request<CvatExported>(`/v5/batches/${id(batchId)}/cvat/export?target=${target}`, { method: 'POST', signal: slow() }),
  cases: (evaluation: boolean) => request<Cases>(`/v5/cases${evaluation ? '?evaluation=true' : ''}`),
  research: () => request<Research>('/v5/research'),
}
