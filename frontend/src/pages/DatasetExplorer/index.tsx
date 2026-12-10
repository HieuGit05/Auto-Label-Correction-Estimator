import { levelLabel, metadataLabel, routeLabel } from '../../utils/labels'
import { useMemo, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { type ColumnDef, flexRender, getCoreRowModel, useReactTable } from '@tanstack/react-table'
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, Download, Grid2X2, List, Plug, Search, SlidersHorizontal } from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import { Badge, Button, Loading, PageHeader, State } from '../../components/ui'
import { useDataApi, useWorkspace } from '../../hooks/workspace'
import { cvatApi } from '../../services/cvat'
import { binaryRoutes, defaultFilters, levels, type Filters, type ImageResult } from '../../types/domain'
import { csvDownload, number, percent, savings } from '../../utils/format'

const open = (id: string) => '/analysis/' + encodeURIComponent(id)
const money = (value: number | null) => value == null ? '—' : number(value, 1) + ' s'
function datasetCsv(items: ImageResult[], mode: string) {
  csvDownload('alce-dataset-' + mode + '.csv', [
    ['data_mode', 'image_id', 'difficulty', 'level', 'quality', 'effort', 'correction_sim_s', 'manual_sim_s', 'expected_savings_fraction', 'decision', 'jev', 'cvat'],
    ...items.map(image => [mode, image.id, image.difficulty, image.level, image.estimate.quality, image.effort,
      image.estimate.correction, image.estimate.manual, savings(image.estimate.correction, image.estimate.manual), image.estimate.route, image.jev.recommended ? 'Recommended' : image.jev.triggered ? 'Triggered' : 'Skipped', image.cvat.status]),
  ])
}
const csvKeys = ['id', 'difficulty', 'quality', 'effort', 'correction', 'manual', 'savings', 'route']
const sizes = [8, 12, 24, 48]
const explorerKey = 'alce-explorer'
const remembered = () => new URLSearchParams(sessionStorage.getItem(explorerKey) ?? '')

export default function DatasetExplorer() {
  const [params, setParams] = useSearchParams()
  const [retained, setRetained] = useState(remembered)
  const [advanced, setAdvanced] = useState(false)
  const [selected, setSelected] = useState<Record<string, ImageResult>>({})
  const [selectedMode, setSelectedMode] = useState('')
  const { mode, health, sync, setSync } = useWorkspace()
  const api = useDataApi()
  const cache = useQueryClient()
  const actual = params.size ? params : retained
  const filters = Object.fromEntries(Object.entries(defaultFilters).map(([key, val]) => [key, actual.get(key) ?? val])) as Filters
  if (filters.route && !binaryRoutes.some(route => route === filters.route)) filters.route = ''
  const page = Math.max(0, Number(actual.get('page')) || 0)
  const rawSize = Number(actual.get('size'))
  const size = sizes.includes(rawSize) ? rawSize : 12
  const view = actual.get('view') === 'table' ? 'table' : 'grid'
  const sort = actual.get('sort') ?? ''
  const desc = actual.get('desc') === 'true'
  const update = (patch: Record<string, string | number>, resetPage = true) => {
    const next = new URLSearchParams(actual)
    if (resetPage) next.delete('page')
    for (const [key, value] of Object.entries(patch)) next.set(key, String(value))
    sessionStorage.setItem(explorerKey, next.toString())
    setRetained(next)
    setParams(next, { replace: true })
  }
  const query = useQuery({ queryKey: [mode, 'dataset', filters, page, size, sort, desc], queryFn: () => api.browse({ filters, page, size, sort, desc }) })
  const total = query.data?.total ?? 0
  const items = useMemo(() => (query.data?.items ?? []).map(image => ({ ...image, cvat: sync[image.id] ?? image.cvat })), [query.data, sync])
  const selection = selectedMode === mode ? selected : {}
  const selectedItems = Object.values(selection).map(image => ({ ...image, cvat: sync[image.id] ?? image.cvat }))
  const pendingIds = selectedItems.filter(image => image.cvat.status !== 'SYNCED').map(image => image.id)
  const all = items.length > 0 && items.every(image => selection[image.id])
  const selectRows = (rows: ImageResult[], checked: boolean) => {
    setSelectedMode(mode)
    const next = { ...selection }
    for (const image of rows) if (checked) next[image.id] = image; else delete next[image.id]
    setSelected(next)
  }
  const send = useMutation({ mutationFn: () => cvatApi.send(pendingIds), onSuccess: result => {
    setSync(result)
    void cache.invalidateQueries({ queryKey: ['live', 'dataset'] })
  } })
  const exportRows = useMutation({ mutationFn: async () => {
    if (selectedItems.length) return datasetCsv(selectedItems, mode)
    const rows: ImageResult[] = []
    for (let index = 0; index < Math.ceil(total / 100); index++) {
      const result = await api.browse({ filters, size: 100, page: index, sort, desc })
      rows.push(...result.items)
    }
    datasetCsv(rows, mode)
  } })
  const columns: ColumnDef<ImageResult>[] = [
    { id: 'select', header: () => <input type="checkbox" aria-label="Chọn tất cả ảnh trên trang" checked={all} onChange={e => selectRows(items, e.target.checked)} />, cell: ({ row }) => <input type="checkbox" aria-label={'Chọn ảnh ' + row.original.id} checked={Boolean(selection[row.original.id])} onChange={e => selectRows([row.original], e.target.checked)} /> },
    { id: 'id', header: 'Ảnh', cell: ({ row: { original: image } }) => <Link className="table-image-link" to={open(image.id)}><img src={image.thumbnail ?? image.url} alt="" loading="lazy" />{image.id}</Link> },
    { id: 'difficulty', header: 'Độ khó', cell: ({ row: { original: image } }) => <>{number(image.difficulty, 2)} {image.level && <Badge tone={image.level}>{levelLabel[image.level]}</Badge>}</> },
    { id: 'quality', header: 'Chất lượng', cell: ({ row }) => number(row.original.estimate.quality, 2) },
    { id: 'effort', header: 'Công sửa', cell: ({ row }) => number(row.original.effort, 2) },
    { id: 'correction', header: 'AI hỗ trợ', cell: ({ row }) => money(row.original.estimate.correction) },
    { id: 'manual', header: 'Gán từ đầu', cell: ({ row }) => money(row.original.estimate.manual) },
    { id: 'savings', header: 'Tiết kiệm', cell: ({ row }) => percent(savings(row.original.estimate.correction, row.original.estimate.manual)) },
    { id: 'route', header: 'Quyết định', cell: ({ row }) => <><Badge tone={row.original.estimate.route}>{routeLabel[row.original.estimate.route]}</Badge>{row.original.jev.recommended && <> <Badge tone="purple">Nên hỏi Jev</Badge></>}</> },
    { id: 'source', header: 'Nguồn', cell: ({ row }) => row.original.source === 'upload' ? 'Ảnh tải lên' : 'BDD100K' },
    { id: 'cvat', header: 'CVAT', cell: ({ row }) => row.original.cvat.status === 'SYNCED' ? 'Đã đồng bộ' : 'Chưa đồng bộ' },
  ]
  const table = useReactTable({ data: items, columns, getCoreRowModel: getCoreRowModel(), getRowId: image => image.id, manualSorting: true, manualPagination: true })
  const select = (key: keyof Filters, label: string, values: readonly string[], labels?: string[]) => <select aria-label={label} value={filters[key]} onChange={e => update({ [key]: e.target.value })}><option value="">{label}</option>{values.map((option, i) => <option key={option} value={option}>{labels?.[i] ?? metadataLabel(option)}</option>)}</select>
  const pageCount = Math.max(1, Math.ceil(total / size))

  return <>
    <PageHeader title="Kho dữ liệu" subtitle="Duyệt ảnh đã phân tích, so sánh điểm và chọn ảnh để gửi sang CVAT." action={<Button onClick={() => exportRows.mutate()} disabled={exportRows.isPending || (!total && !selectedItems.length)}><Download size={16} />{exportRows.isPending ? 'Đang xuất…' : 'Xuất CSV'}</Button>} />
    <section className="panel filter-panel">
      <div className="filters"><label className="search"><Search size={16} /><input aria-label="Tìm theo mã ảnh" placeholder="Tìm theo mã ảnh…" value={filters.search} onChange={e => update({ search: e.target.value })} /></label>
        <div className="quick-routes" role="group" aria-label="Lọc theo phân luồng">
          {(['', ...binaryRoutes] as const).map(route => <Button key={route} size="sm" variant={filters.route === route ? 'default' : 'outline'} aria-pressed={filters.route === route} onClick={() => update({ route })}>{route ? routeLabel[route] : 'Tất cả'}</Button>)}
        </div>
        <Button aria-expanded={advanced} onClick={() => setAdvanced(!advanced)}><SlidersHorizontal size={16} /> Bộ lọc</Button>
        <Button variant="ghost" onClick={() => update(defaultFilters)}>Đặt lại</Button>
        <div className="view-toggle"><Button size="icon" variant={view === 'grid' ? 'outline' : 'ghost'} aria-label="Dạng lưới" aria-pressed={view === 'grid'} onClick={() => update({ view: 'grid' }, false)}><Grid2X2 size={16} /></Button><Button size="icon" variant={view === 'table' ? 'outline' : 'ghost'} aria-label="Dạng bảng" aria-pressed={view === 'table'} onClick={() => update({ view: 'table' }, false)}><List size={17} /></Button></div>
      </div>
      {advanced && <div className="advanced-filters">
        {select('weather', 'Thời tiết', query.data?.options.weather ?? [])}{select('time', 'Thời điểm', query.data?.options.time ?? [])}{select('scene', 'Bối cảnh', query.data?.options.scene ?? [])}
        {select('level', 'Độ khó', levels, levels.map(level => levelLabel[level]))}{select('cvat', 'Trạng thái CVAT', ['NOT_SYNCED', 'SYNCED'], ['Chưa chuyển', 'Đã chuyển'])}
        {select('jev', 'Jev', ['Recommended'], ['Nên hỏi Jev (chi phí sát nhau)'])}
        <div className="filter-range">{(['qualityMin', 'qualityMax', 'effortMin', 'effortMax'] as const).map(key => <label key={key}>{{ qualityMin: 'Chất lượng tối thiểu', qualityMax: 'Chất lượng tối đa', effortMin: 'Công sửa tối thiểu', effortMax: 'Công sửa tối đa' }[key]}<input type="number" min={0} max={1} step={.05} value={filters[key]} onChange={e => update({ [key]: e.target.value })} /></label>)}</div>
      </div>}
    </section>
    <div className="dataset-toolbar"><div>{mode === 'demo' && <Badge tone="purple">Dữ liệu minh họa</Badge>}<span>{number(total)} ảnh</span>
      {items.length > 0 && <label className="check-label"><input type="checkbox" checked={all} onChange={e => selectRows(items, e.target.checked)} /> Chọn cả trang</label>}
      {selectedItems.length > 0 && <><strong>Đã chọn {selectedItems.length} ảnh</strong><Button size="sm" variant="ghost" onClick={() => setSelected({})}>Bỏ chọn tất cả</Button></>}</div>
      <div><select aria-label="Sắp xếp kết quả" value={sort ? sort + ':' + desc : ''} onChange={e => { const [key, descending] = e.target.value.split(':'); update({ sort: key, desc: descending ?? 'false' }) }}><option value="">Thứ tự mặc định</option>{[['id', 'Mã ảnh'], ['difficulty', 'Độ khó'], ['quality', 'Chất lượng'], ['effort', 'Công sửa'], ['correction', 'Chi phí sửa'], ['manual', 'Chi phí gán lại'], ['savings', 'Tiết kiệm dự kiến'], ['route', 'Quyết định']].flatMap(([key, label]) => [false, true].map(direction => <option key={key + direction} value={key + ':' + direction}>{label} {direction ? '↓' : '↑'}</option>))}</select>
        <Button disabled={mode !== 'live' || health?.cvat !== 'Configured' || !pendingIds.length || pendingIds.length > 100 || send.isPending} title={mode === 'demo' ? 'Cần kết nối CVAT để gửi ảnh' : pendingIds.length > 100 ? 'Mỗi lô chỉ gửi tối đa 100 ảnh' : 'Gửi ảnh đã chọn sang CVAT'} onClick={() => send.mutate()}><Plug size={15} /> {send.isPending ? 'Đang gửi…' : 'Gửi sang CVAT'}</Button></div>
    </div>
    {send.isError && <p className="field-error" role="alert">{send.error.message}</p>}{exportRows.isError && <p className="field-error" role="alert">{exportRows.error.message}</p>}
    {query.isPending ? <Loading /> : query.isError ? <State title="Không tải được kho dữ liệu" description={query.error.message} retry={() => query.refetch()} /> : !items.length ? <State title="Không có ảnh phù hợp" description="Hãy đổi từ khóa hoặc điều chỉnh bộ lọc." /> : view === 'table' ?
      <section className="panel table-scroll"><table className="data-table dataset-table"><thead>{table.getHeaderGroups().map(group => <tr key={group.id}>{group.headers.map(header => <th key={header.id}>{csvKeys.includes(header.id) ? <button onClick={() => update({ sort: header.id, desc: sort === header.id ? String(!desc) : 'false' })}>{flexRender(header.column.columnDef.header, header.getContext())}{sort === header.id && (desc ? <ArrowDown size={13} /> : <ArrowUp size={13} />)}</button> : flexRender(header.column.columnDef.header, header.getContext())}</th>)}</tr>)}</thead><tbody>{table.getRowModel().rows.map(row => <tr key={row.id}>{row.getVisibleCells().map(cell => <td key={cell.id}>{flexRender(cell.column.columnDef.cell, cell.getContext())}</td>)}</tr>)}</tbody></table></section> :
      <div className="dataset-grid">{items.map(image => {
        const delta = savings(image.estimate.correction, image.estimate.manual)
        return <article className="panel dataset-card" key={image.id}><div className="dataset-photo"><Link to={open(image.id)}><img alt={'Cảnh giao thông ' + image.id} src={image.thumbnail ?? image.url} loading="lazy" /></Link><label className="select-card"><input type="checkbox" aria-label={'Chọn ảnh ' + image.id} checked={Boolean(selection[image.id])} onChange={e => selectRows([image], e.target.checked)} /></label><Badge tone={image.estimate.route}>{routeLabel[image.estimate.route]}</Badge></div>
          <div className="dataset-body"><div className="dataset-card-heading"><Link to={open(image.id)} title={image.id}>{image.id.startsWith('upload-') ? image.id.slice(7, 19) : image.id}</Link><small>{image.source === 'upload' ? 'Ảnh tải lên' : 'BDD100K'}</small></div>
            <div className="mini-stats">{[['Độ khó', image.difficulty], ['Chất lượng', image.estimate.quality], ['Công sửa', image.effort]].map(([label, value]) => <div key={label}><small>{label}</small><b>{number(value as number | null, 2)}</b></div>)}</div>
            <div className="dataset-status"><span>{delta != null && delta < 0 ? 'AI tốn thêm' : 'AI tiết kiệm dự kiến'}</span><strong>{percent(delta == null ? null : Math.abs(delta))}</strong></div>
          </div></article>
      })}</div>}
    <div className="pagination"><label>Số ảnh mỗi trang <select value={size} onChange={e => update({ size: e.target.value })}>{sizes.map(item => <option key={item}>{item}</option>)}</select></label><div><span>Trang {page + 1} / {pageCount}</span><Button size="icon" aria-label="Trang trước" disabled={page <= 0} onClick={() => update({ page: page - 1 }, false)}><ChevronLeft size={17} /></Button><Button size="icon" aria-label="Trang sau" disabled={page + 1 >= pageCount} onClick={() => update({ page: page + 1 }, false)}><ChevronRight size={17} /></Button></div></div>
  </>
}
