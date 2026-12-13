import { lazy, Suspense } from 'react'
import { BrowserRouter, Link, Route, Routes } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { StudioProvider } from './studio/context'
import { StudioShell } from './studio/Shell'
// Batch-first product UI (v5-qc), approved Claude Design handoff 1797138609-3730. Earlier pages stay in src/v5 and
// src/studio (ImageStudio, HowItWorks, CvatPanel) for reference but are not routed.
const BatchHome = lazy(() => import('./studio/pages/BatchHome'))
const BatchPlan = lazy(() => import('./studio/pages/BatchPlan'))
const ImageUpload = lazy(() => import('./studio/pages/ImageUpload'))
const Workspace = lazy(() => import('./studio/pages/Workspace'))
const Work = lazy(() => import('./studio/pages/Work'))
const Research = lazy(() => import('./studio/pages/Research'))
const client = new QueryClient({ defaultOptions: { queries: { staleTime: 30_000, retry: false, refetchOnWindowFocus: false } } })
const page = (element: React.ReactNode) => <Suspense fallback={null}>{element}</Suspense>

export default function App() {
  return <QueryClientProvider client={client}><StudioProvider><BrowserRouter><Routes>
    <Route element={<StudioShell />}>
      <Route index element={page(<BatchHome />)} />
      <Route path="batch/:id" element={page(<BatchPlan />)} />
      <Route path="image" element={page(<ImageUpload />)} />
      <Route path="image/:id" element={page(<Workspace />)} />
      <Route path="work" element={page(<Work />)} />
      <Route path="research" element={page(<Research />)} />
      <Route path="*" element={<main style={{ padding: '40px 48px' }}><p className="t-c">Không tìm thấy trang. <Link to="/" style={{ color: 'var(--acc)' }}>Về lô ảnh</Link></p></main>} />
    </Route>
  </Routes></BrowserRouter></StudioProvider></QueryClientProvider>
}
