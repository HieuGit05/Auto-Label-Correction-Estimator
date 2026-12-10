import { request } from './api'
import type { BinaryRoute, Route } from '../types/domain'

export type JevSignal = 'p_missing' | 'p_many_missing' | 'p_delete' | 'p_resize' | 'p_relabel' | 'p_bad'
export type JevOperation = 'add' | 'delete' | 'resize' | 'relabel'

// Historical three-route workflow (alce serve --legacy).
export type LegacyJevReview = {
  templateVersion?: undefined
  scores: Record<JevSignal, number | null>
  routeScores: Record<Route, number | null>
  proposedRoute: Route | null
  reviewId: string
  model: string
  latencyMs: number | null
  fromCache: boolean
  sentImage: boolean
  manyMissingThreshold: number
}

type CostView = { assisted: number | null; manual: number | null; difference: number | null; route: BinaryRoute }

// V3: Jev counts the corrections; the server turns them into seconds with the V3 formula.
// The route of the image never changes.
export type V3JevReview = {
  templateVersion: 'v3'
  expectedOperations: Record<JevOperation, number>
  jevCost: CostView
  modelCost: CostView
  agreesWithModel: boolean
  routeScores: Record<BinaryRoute, number | null>
  recommended: boolean
  recommendationReason: string | null
  routeUnchanged: true
  reviewId: string
  model: string
  latencyMs: number | null
  tokenUsage: { input_tokens?: number; output_tokens?: number } | null
  fromCache: boolean
  sentImage: boolean
  remainingToday: number | null
}

export type JevReview = LegacyJevReview | V3JevReview

export const reviewWithJev = (imageId: string) => request<JevReview>('/web/jev/' + encodeURIComponent(imageId), {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ confirmed: true }),
})

export const chooseJevRoute = (imageId: string, reviewId: string | null) =>
  request<{ route: Route; routingSource: 'jev' | 'base' }>('/web/jev/' + encodeURIComponent(imageId) + '/route', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ review_id: reviewId }),
  })
