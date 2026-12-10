export const routes = ['ACCEPT', 'CORRECTION', 'MANUAL'] as const
export const binaryRoutes = ['AI_ASSISTED', 'MANUAL'] as const
export type Route = typeof routes[number] | typeof binaryRoutes[number]
export type BinaryRoute = typeof binaryRoutes[number]
export const levels = ['EASY', 'MEDIUM', 'HARD'] as const
export type Level = typeof levels[number]
export const operations = ['add', 'delete', 'resize', 'relabel'] as const
export type Operations = Record<typeof operations[number], number | null>
export type Box = { label: string; xyxy: [number, number, number, number]; confidence?: number }
export type ErrorKind = 'correct' | 'false positive' | 'localization' | 'classification' | 'missing'
export type Estimate = { quality: number | null; correction: number | null; manual: number | null; risk: number | null; route: Route }
export type Cvat = { status: 'NOT_SYNCED' | 'SYNCED'; taskId?: number; jobId?: number; url?: string; jobState?: string; workflowStatus?: string }
export type ImageResult = {
  id: string; url: string; thumbnail?: string; width: number; height: number
  weather: string; time: string; scene: string; model: string; latency: number | null
  predictedBoxCount: number; estimatedObjectCount: number | null
  difficulty: number | null; level: Level | null; effort: number | null
  source?: 'bdd100k' | 'upload'; effortRatio?: number | null
  experimentVersion?: string | null; costProfile?: string | null
  estimate: Estimate; operations: Operations; interval?: [number, number]; intervalKind?: 'correction' | 'delta'
  baseRoute?: Route; routingSource?: 'base' | 'jev'
  predictions: Box[]; groundTruth?: Box[]
  errors?: { box: Box; kind: ErrorKind }[]; proxy?: { operations: Operations; correction: number; manual: number; route: Route }
  reasonCodes: string[]; explanation: string
  uncertainty: string; jev: { triggered: boolean; reason: string; before?: Estimate; recommended?: boolean; recommendationReason?: string | null }
  trace: { step: string; state: 'Completed' | 'Processing' | 'Skipped' | 'Failed'; detail?: string }[]
  cvat: Cvat
}
export type MetricRow = {
  method: string; label: string; count: number; cost: number; saved: number; accuracy: number | null
  risk: number | null; coverage: number | null; jev: number | null; regret: number | null
  qualityMae: number | null; costMae: number | null; opMae: number | null; latency: number | null
  shares?: number[]; matrix?: number[][]
  additional?: number
}
export type Summary = {
  methods: MetricRow[]; active: string; baseline: string; disclaimer: string
  difficulty: { level: Level; count: number }[]; scatter: ImageResult[]
}
export type Segment = { group: string; count: number; mae: number | null; saved: number | null; accuracy: number | null; risk: number | null }
export type Profile = { profile: string; add: number; delete: number; resize: number; relabel: number; stability: number | null; saved: number | null }
export type Report = {
  summary: Summary
  ablation: { name: string; mae: number | null; saved: number | null }[]
  proxy: { id: string; actual: number; predicted: number }[]
  fit: { mae: number | null; rmse: number | null; spearman: number | null }
  segments: Segment[]; domains: Segment[]
  riskCoverage: { coverage: number; risk: number; threshold?: number }[]
  profiles: Profile[]
}
export const defaultFilters = {
  search: '', level: '', route: '', weather: '', time: '', scene: '', jev: '', cvat: '',
  qualityMin: '0', qualityMax: '1', effortMin: '0', effortMax: '1',
}
export type Filters = typeof defaultFilters
export type Browse = { filters: Filters; page: number; size: number; sort: string; desc: boolean }
export type DatasetPage = { items: ImageResult[]; total: number; options: Record<'weather' | 'time' | 'scene', string[]> }
