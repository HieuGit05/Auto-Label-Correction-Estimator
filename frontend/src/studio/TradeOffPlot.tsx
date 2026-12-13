/* eslint-disable @typescript-eslint/no-explicit-any */
import { CartesianGrid, LabelList, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { fixed, seconds, targetPercent } from './format'

/** One evaluated option or method: x = weighted error rate left (0–1), y = simulated seconds. */
export type TradePoint = {
  key: string; label: string; rate: number; workload: number
  role: 'chosen' | 'assisted' | 'manual' | 'reference' | 'baseline' | 'oracle'
  detail?: string; showLabel?: boolean; labelSide?: 'left' | 'right' | 'above' | 'below'
}

const style: Record<TradePoint['role'], { fill: string; stroke: string; r: number; dash?: string }> = {
  chosen: { fill: 'var(--decision, var(--accent))', stroke: 'var(--surface)', r: 7 },
  assisted: { fill: 'var(--text)', stroke: 'none', r: 3 },
  manual: { fill: 'var(--manual)', stroke: 'none', r: 3 },
  reference: { fill: 'var(--surface)', stroke: 'var(--muted)', r: 5.5 },
  baseline: { fill: 'var(--dim)', stroke: 'none', r: 4.5 },
  oracle: { fill: 'transparent', stroke: 'var(--muted)', r: 5.5, dash: '2 2' },
}

function Mark(props: any) {
  const { cx, cy, payload } = props
  if (cx == null || cy == null) return null
  const look = style[payload.role as TradePoint['role']]
  const faint = (payload.role === 'assisted' || payload.role === 'manual') && !payload.showLabel
  const radius = payload.showLabel && payload.role !== 'chosen' ? Math.max(look.r, 5.5) : look.r
  return <g>
    {payload.role === 'chosen' && <circle cx={cx} cy={cy} r={13} fill="var(--decision, var(--accent))" opacity={0.18} />}
    <circle cx={cx} cy={cy} r={radius} fill={look.fill} stroke={look.stroke} strokeWidth={look.stroke === 'none' ? 0 : 2} strokeDasharray={look.dash} opacity={faint ? 0.55 : 1} />
  </g>
}

function Hover({ active, payload }: any) {
  const point: TradePoint | undefined = active && payload?.[0]?.payload
  if (!point) return null
  return <div className="st-chart-tooltip"><b>{point.label}</b>{seconds(point.workload)} · còn {fixed(point.rate * 100)}% lỗi{point.detail && <div className="st-muted">{point.detail}</div>}</div>
}

/** The effort–quality plane used on every level (image, batch, research). Points only: the
 *  menu is discrete, so nothing is drawn between two evaluated options. */
export function TradeOffPlot({ points, target, height = 260, maximumRate, labelRoom = 92 }: { points: TradePoint[]; target?: number; height?: number; maximumRate?: number; labelRoom?: number }) {
  const shown = points.filter(point => Number.isFinite(point.rate) && Number.isFinite(point.workload))
  const top = maximumRate ?? Math.min(1, Math.max(0.06, ...shown.map(point => point.rate)) * 1.08)
  const data = shown.map(point => ({ ...point, x: point.rate * 100, y: point.workload }))
  const order: TradePoint['role'][] = ['assisted', 'manual', 'baseline', 'reference', 'oracle', 'chosen']
  return <div className="st-chart" style={{ height }} role="img"
    aria-label={shown.filter(p => p.showLabel || p.role === 'chosen').map(p => `${p.label}: ${seconds(p.workload)}, ${fixed(p.rate * 100)}% lỗi`).join('; ')}>
    <ResponsiveContainer>
      <ScatterChart margin={{ top: 24, right: labelRoom, bottom: 22, left: 4 }}>
        <CartesianGrid vertical={false} />
        <XAxis type="number" dataKey="x" domain={[0, Math.ceil(top * 100)]} tickFormatter={value => `${value}%`} axisLine={false} tickLine={false} allowDecimals={false}
          label={{ value: 'lỗi còn lại', position: 'insideBottomRight', offset: -12, fontSize: 12 }} />
        <YAxis type="number" dataKey="y" tickFormatter={value => `${value} s`} axisLine={false} tickLine={false} width={52}
          />
        {target !== undefined && <ReferenceLine x={target * 100} stroke="var(--signal)" strokeDasharray="4 4" ifOverflow="extendDomain"
          label={{ value: `mục tiêu ${targetPercent(target)}`, position: 'insideBottomLeft', fill: 'var(--signal)', fontSize: 12 }} />}
        <Tooltip content={<Hover />} cursor={false} isAnimationActive={false} />
        {order.map(role => {
          const series = data.filter(point => point.role === role)
          return series.length > 0 && <Scatter key={role} data={series} shape={Mark} isAnimationActive={false}>
            <LabelList dataKey="label" content={(props: any) => {
              const point = series[props.index]
              if (!point || !(point.showLabel || role === 'chosen')) return null
              const side = point.labelSide ?? 'right'
              const x = side === 'left' ? props.x - 12 : side === 'right' ? props.x + 12 : props.x
              const y = side === 'above' ? props.y - 12 : side === 'below' ? props.y + 20 : props.y + 4
              return <text x={x} y={y} textAnchor={side === 'left' ? 'end' : side === 'right' ? 'start' : 'middle'} fill="var(--text)" fontSize={12.5} fontWeight={role === 'chosen' ? 700 : 500}>{point.label}</text>
            }} />
          </Scatter>
        })}
      </ScatterChart>
    </ResponsiveContainer>
  </div>
}
