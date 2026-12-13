import { createContext, useContext, useLayoutEffect, useState, type ReactNode } from 'react'
import { useQuery } from '@tanstack/react-query'
import { v5Api } from './api'
import type { V5Health } from './types'

type Theme = 'light' | 'dark'
export type CutPoints = 'original' | 'cal_b_tuned'
// Display preferences only: they never change the estimator, region merging, policy or CVAT data.
export type Layers = { prelabels: boolean; errors: boolean; regions: boolean; allRegions: boolean; candidates: boolean; heatmap: boolean; groundTruth: boolean; labels: boolean; confidence: boolean }
export const defaultLayers: Layers = { prelabels: true, errors: true, regions: false, allRegions: false, candidates: false, heatmap: false, groundTruth: true, labels: false, confidence: false }
export const REGION_DISPLAY_CHOICES = [3, 4, 5] as const
const LAYERS_KEY = 'alce-v5-layers-2'

type Workspace = {
  theme: Theme; setTheme: (theme: Theme) => void
  health?: V5Health; healthState: 'connected' | 'offline' | 'checking'
  retryHealth: () => void; healthRefreshing: boolean
  layers: Layers; setLayers: (layers: Layers) => void
  cutPoints: CutPoints; setCutPoints: (value: CutPoints) => void
  regionLimit: number; setRegionLimit: (value: number) => void
}
const Context = createContext<Workspace | null>(null)

function stored<T>(key: string, fallback: T): T {
  try { return { ...fallback, ...JSON.parse(localStorage.getItem(key) ?? '{}') } } catch { return fallback }
}

export function V5WorkspaceProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<Theme>(() => localStorage.getItem('alce-theme') === 'light' ? 'light' : 'dark')
  const [layers, setLayersState] = useState<Layers>(() => stored(LAYERS_KEY, defaultLayers))
  const [regionLimit, setRegionLimitState] = useState(() => Number(localStorage.getItem('alce-v5-region-limit')) || 5)
  const [cutPoints, setCutPointsState] = useState<CutPoints>(() => localStorage.getItem('alce-v5-cut-points') === 'cal_b_tuned' ? 'cal_b_tuned' : 'original')
  const health = useQuery({ queryKey: ['v5', 'health'], queryFn: v5Api.health, retry: false, refetchInterval: 15_000 })
  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'light' ? '#f2f4fa' : '#0c0f17')
    localStorage.setItem('alce-theme', theme)
  }, [theme])
  const state = health.data?.status === 'ok' ? 'connected' : health.isPending ? 'checking' : 'offline'
  return <Context.Provider value={{
    theme, setTheme,
    health: health.data, healthState: state,
    retryHealth: () => { void health.refetch() }, healthRefreshing: health.isFetching,
    layers, setLayers: value => { localStorage.setItem(LAYERS_KEY, JSON.stringify(value)); setLayersState(value) },
    cutPoints, setCutPoints: value => { localStorage.setItem('alce-v5-cut-points', value); setCutPointsState(value) },
    regionLimit, setRegionLimit: value => { localStorage.setItem('alce-v5-region-limit', String(value)); setRegionLimitState(value) },
  }}>{children}</Context.Provider>
}

export function useV5() {
  const workspace = useContext(Context)
  if (!workspace) throw new Error('V5 workspace provider missing')
  return workspace
}
