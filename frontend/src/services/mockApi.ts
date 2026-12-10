import { demoImages } from '../mocks/dataset'
import { report } from '../mocks/report'
import type { Browse, DatasetPage } from '../types/domain'
import { savings } from '../utils/format'

export const mockApi = {
  summary: async () => report.summary,
  report: async () => report,
  image: async (id: string) => {
    const item = demoImages.find(image => image.id === id)
    if (!item) throw new Error('Không tìm thấy ảnh trong dữ liệu minh họa.')
    return item
  },
  browse: async ({ filters: f, page, size, sort, desc }: Browse): Promise<DatasetPage> => {
    const filtered = demoImages.filter(image =>
      image.id.toLowerCase().includes(f.search.trim().toLowerCase()) &&
      (!f.level || f.level === image.level) && (!f.route || f.route === image.estimate.route) &&
      (!f.weather || f.weather === image.weather) && (!f.time || f.time === image.time) &&
      (!f.scene || f.scene === image.scene) && (!f.jev || (f.jev === 'Recommended' ? Boolean(image.jev.recommended) : (f.jev === 'Triggered') === image.jev.triggered)) &&
      (!f.cvat || f.cvat === image.cvat.status) &&
      (image.estimate.quality ?? 0) >= Number(f.qualityMin) && (image.estimate.quality ?? 0) <= Number(f.qualityMax) &&
      (image.effort ?? 0) >= Number(f.effortMin) && (image.effort ?? 0) <= Number(f.effortMax),
    )
    const sortable = (image: typeof demoImages[number]) => ({
      id: image.id, difficulty: image.difficulty!, quality: image.estimate.quality!, effort: image.effort!,
      correction: image.estimate.correction!, manual: image.estimate.manual!,
      savings: savings(image.estimate.correction, image.estimate.manual) ?? 0, route: image.estimate.route,
    } as Record<string, number | string>)[sort] ?? ''
    if (sort) filtered.sort((a, b) => {
      const x = sortable(a), y = sortable(b)
      return (x < y ? -1 : x > y ? 1 : 0) * (desc ? -1 : 1)
    })
    const options = Object.fromEntries((['weather', 'time', 'scene'] as const).map(key => [key, [...new Set(demoImages.map(image => image[key]))].sort()])) as DatasetPage['options']
    return { items: filtered.slice(page * size, (page + 1) * size), total: filtered.length, options }
  },
}
