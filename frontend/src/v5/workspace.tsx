import { createContext, useContext, useLayoutEffect, useState, type ReactNode } from 'react'
import { useQuery } from '@tanstack/react-query'
import { v5Api } from './api'
import type { V5Health } from './types'

type Theme = 'light' | 'dark'
export type CutPoints = 'original' | 'cal_b_tuned'
export type Layers = { prelabels: boolean; errors: boolean; missing: boolean; heatmap: boolean; groundTruth: boolean; labels: boolean; confidence: boolean; flags: boolean }
export const defaultLayers: Layers = { prelabels: true, errors: true, missing: true, heatmap: false, groundTruth: true, labels: true, confidence: false, flags: true }

type Workspace = {
  theme: Theme; setTheme: (theme: Theme) => void
  health?: V5Health; healthState: 'connected' | 'offline' | 'checking'
  retryHealth: () => void; healthRefreshing: boolean
  layers: Layers; setLayers: (layers: Layers) => void
  cutPoints: CutPoints; setCutPoints: (value: CutPoints) => void
}
const Context = createContext<Workspace | null>(null)

function stored<T>(key: string, fallback: T): T {
  try { return { ...fallback, ...JSON.parse(localStorage.getItem(key) ?? '{}') } } catch { return fallback }
}

export function V5WorkspaceProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<Theme>(() => localStorage.getItem('alce-theme') === 'light' ? 'light' : 'dark')
  const [layers, setLayersState] = useState<Layers>(() => stored('alce-v5-layers', defaultLayers))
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
    layers, setLayers: value => { localStorage.setItem('alce-v5-layers', JSON.stringify(value)); setLayersState(value) },
    cutPoints, setCutPoints: value => { localStorage.setItem('alce-v5-cut-points', value); setCutPointsState(value) },
  }}>{children}</Context.Provider>
}

export function useV5() {
  const workspace = useContext(Context)
  if (!workspace) throw new Error('V5 workspace provider missing')
  return workspace
}
