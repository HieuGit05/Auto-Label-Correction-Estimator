import { lazy, Suspense } from 'react'
import { BrowserRouter, Link, Navigate, Route, Routes } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { Button, Loading, State } from './components/ui'
import { V5Shell } from './v5/Shell'
import { V5WorkspaceProvider } from './v5/workspace'
import './v5/v5.css'
// V3 pages (src/pages) stay in the code base but are no longer routed (approved P6 design).
const AnnotationAnalysis = lazy(() => import('./v5/pages/AnnotationAnalysis'))
const DemoCases = lazy(() => import('./v5/pages/DemoCases'))
const Experiments = lazy(() => import('./v5/pages/Experiments'))
const CvatTasks = lazy(() => import('./v5/pages/CvatTasks'))
const Architecture = lazy(() => import('./v5/pages/Architecture'))
const Settings = lazy(() => import('./v5/pages/Settings'))
const client = new QueryClient({ defaultOptions: { queries: { staleTime: 30_000, retry: false, refetchOnWindowFocus: false } } })
export default function App() {
  return <QueryClientProvider client={client}><V5WorkspaceProvider><BrowserRouter><Suspense fallback={<Loading />}><Routes>
    <Route element={<V5Shell />}>
      <Route index element={<Navigate to="/analysis" replace />} />
      <Route path="analysis/:id?" element={<AnnotationAnalysis />} />
      <Route path="demo-cases" element={<DemoCases />} />
      <Route path="experiments" element={<Experiments />} />
      <Route path="cvat" element={<CvatTasks />} />
      <Route path="architecture" element={<Architecture />} />
      <Route path="settings" element={<Settings />} />
      <Route path="*" element={<><State title="Không tìm thấy trang" /><Button asChild><Link to="/analysis">Về Annotation Analysis</Link></Button></>} />
    </Route>
  </Routes></Suspense></BrowserRouter></V5WorkspaceProvider></QueryClientProvider>
}
