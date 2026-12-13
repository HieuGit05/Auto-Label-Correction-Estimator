// V5 API client. Every value shown in the workspace comes from these calls (no fixture data).
import { request } from '../services/api'
import type { Analysis, Catalog, CvatCreated, CvatExport, CvatPreview, CvatStatus, CvatTaskStatus, DemoCases, Report, Research, V5Health } from './types'

const id = (value: string) => encodeURIComponent(value)
const base = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')

export const v5Api = {
  health: () => request<V5Health>('/v5/health', { signal: AbortSignal.timeout(10_000) }),
  image: (imageId: string, evaluation: boolean) =>
    request<Analysis>(`/v5/images/${id(imageId)}${evaluation ? '?evaluation=true' : ''}`),
  imageUrl: (imageId: string) => `${base}/v5/images/${id(imageId)}/file`,
  catalog: (offset = 0, limit = 100, decision?: string) =>
    request<Catalog>(`/v5/images?offset=${offset}&limit=${limit}${decision ? `&decision=${decision}` : ''}`),
  predict: (file: File) => {
    const body = new FormData()
    body.append('image', file)
    return request<Analysis>('/v5/predict', { method: 'POST', body, signal: AbortSignal.timeout(300_000) })
  },
  demoCases: () => request<DemoCases>('/v5/demo-cases'),
  report: () => request<Report>('/v5/report'),
  research: () => request<Research>('/v5/research'),
  cvatStatus: () => request<CvatStatus>('/v5/cvat/status', { signal: AbortSignal.timeout(30_000) }),
  cvatPreview: (imageId: string) => request<CvatPreview>(`/v5/cvat/preview/${id(imageId)}`),
  cvatCreate: (imageId: string) => request<CvatCreated>(`/v5/cvat/tasks/${id(imageId)}`, { method: 'POST', signal: AbortSignal.timeout(300_000) }),
  cvatSync: (imageId: string) => request<CvatTaskStatus>(`/v5/cvat/tasks/${id(imageId)}/status`),
  cvatExportFinal: (imageId: string) => request<CvatExport>(`/v5/cvat/tasks/${id(imageId)}/export-final`, { method: 'POST', signal: AbortSignal.timeout(300_000) }),
}
