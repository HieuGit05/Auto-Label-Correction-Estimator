import { createContext, useContext, useLayoutEffect, useState, type ReactNode } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from './api'
import type { Health, Target } from './types'

type Theme = 'light' | 'dark'
type Studio = {
  theme: Theme; setTheme: (theme: Theme) => void
  target: Target; setTarget: (target: Target) => void
  health?: Health; online: 'connected' | 'checking' | 'offline'; retry: () => void
}
const Context = createContext<Studio | null>(null)

export function StudioProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<Theme>(() => localStorage.getItem('alce-studio-theme') === 'light' ? 'light' : 'dark')
  const [target, setTargetState] = useState<Target>(() => (['0.1', '0.05', '0.02'].includes(localStorage.getItem('alce-studio-target') ?? '') ? localStorage.getItem('alce-studio-target') : '0.05') as Target)
  const health = useQuery({ queryKey: ['health'], queryFn: api.health, retry: false, refetchInterval: 20_000 })
  useLayoutEffect(() => {
    document.documentElement.dataset.studioTheme = theme
    document.documentElement.dataset.theme = theme
    localStorage.setItem('alce-studio-theme', theme)
  }, [theme])
  const online = health.data?.status === 'ok' ? 'connected' : health.isPending ? 'checking' : 'offline'
  return <Context.Provider value={{
    theme, setTheme: setThemeState,
    target, setTarget: value => { localStorage.setItem('alce-studio-target', value); setTargetState(value) },
    health: health.data, online, retry: () => { void health.refetch() },
  }}>{children}</Context.Provider>
}

export function useStudio() {
  const value = useContext(Context)
  if (!value) throw new Error('StudioProvider missing')
  return value
}
