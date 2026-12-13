import { lazy, Suspense } from 'react'
import { BrowserRouter, Link, Route, Routes } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { StudioProvider } from './studio/context'
import { StudioShell } from './studio/Shell'
import { Skeleton } from './studio/ui'
// Batch-first product UI (v5-qc). The earlier v5 pages stay in src/v5 for reference but are not routed.
const BatchHome = lazy(() => import('./studio/pages/BatchHome'))
const BatchPlan = lazy(() => import('./studio/pages/BatchPlan'))
const ImageStudio = lazy(() => import('./studio/pages/ImageStudio'))
const Research = lazy(() => import('./studio/pages/Research'))
const HowItWorks = lazy(() => import('./studio/pages/HowItWorks'))
const client = new QueryClient({ defaultOptions: { queries: { staleTime: 30_000, retry: false, refetchOnWindowFocus: false } } })
const page = (element: React.ReactNode) => <Suspense fallback={<Skeleton />}>{element}</Suspense>

export default function App() {
  return <QueryClientProvider client={client}><StudioProvider><BrowserRouter><Routes>
    <Route element={<StudioShell />}>
      <Route index element={page(<BatchHome />)} />
      <Route path="batch/:id" element={page(<BatchPlan />)} />
      <Route path="image/:id?" element={page(<ImageStudio />)} />
      <Route path="research" element={page(<Research />)} />
      <Route path="how" element={page(<HowItWorks />)} />
      <Route path="*" element={<p>Không tìm thấy trang. <Link className="st-link" to="/">Về lô ảnh</Link></p>} />
    </Route>
  </Routes></BrowserRouter></StudioProvider></QueryClientProvider>
}
