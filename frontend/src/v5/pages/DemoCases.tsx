import { useQuery } from '@tanstack/react-query'
import { Columns2, ExternalLink, X } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Badge, Button, Loading, PageHeader, State } from '../../components/ui'
import { DecisionSummary } from '../AnalysisPanel'
import { AnnotationViewer } from '../AnnotationViewer'
import { v5Api } from '../api'
import { decisionLabel, decisionTone, groupLabel, number, seconds, workflowName } from '../format'
import type { DemoCase } from '../types'

const groupOrder = ['dense_good', 'sparse_good', 'dense_bad', 'sparse_bad', 'natural_good', 'natural_bad', 'empty_predictions']

function CaseCard({ item, outcome, compareIds, toggleCompare }: { item: DemoCase; outcome: 'success' | 'failure' | 'regret'; compareIds: string[]; toggleCompare: (id: string) => void }) {
  const gap = item.predicted_effort_score - item.observed_effort_score
  const chosen = compareIds.includes(item.image_id)
  return <article className={'v5-case ' + outcome}>
    <div className="v5-case-thumb" style={{ backgroundImage: `url(${v5Api.imageUrl(item.image_id)})` }} />
    <div className="v5-case-body">
      <div className="v5-case-head">
        <Badge tone={outcome === 'success' ? 'green' : 'red'}>{outcome === 'success' ? 'Success' : outcome === 'failure' ? 'Failure' : 'Route regret'}</Badge>
        <span className="mono muted">{item.image_id}</span>
      </div>
      <dl className="v5-mini-grid">
        <div><dt>Effort dự đoán / thực</dt><dd className="tabular">{number(item.predicted_effort_score)} / {number(item.observed_effort_score)} <small className={Math.abs(gap) > .2 ? 'bad' : ''}>({gap > 0 ? '+' : ''}{gap.toFixed(2)})</small></dd></div>
        <div><dt>CC dự đoán / thực</dt><dd className="tabular">{seconds(item.predicted_correction_cost, 0)} / {seconds(item.realized__correction_cost, 0)}</dd></div>
        <div><dt>Pre-label / GT</dt><dd className="tabular">{item.prelabel_count} / {item.observed__ground_truth_count}</dd></div>
        <div><dt>Quyết định / oracle</dt><dd><Badge tone={decisionTone[item.decision]}>{decisionLabel[item.decision]}</Badge> <small>{workflowName(item.route__oracle)}</small></dd></div>
        {item.regret_seconds != null && <div><dt>Regret J</dt><dd className="tabular bad">{seconds(item.regret_seconds)}</dd></div>}
      </dl>
      <div className="v5-case-actions">
        <Button size="sm" asChild><Link to={`/analysis/${item.image_id}?mode=evaluation`}><ExternalLink size={13} /> Mở phân tích</Link></Button>
        <Button size="sm" variant={chosen ? 'default' : 'outline'} onClick={() => toggleCompare(item.image_id)} disabled={!chosen && compareIds.length >= 2}><Columns2 size={13} /> {chosen ? 'Bỏ so sánh' : 'So sánh'}</Button>
      </div>
    </div>
  </article>
}

function CompareColumn({ imageId }: { imageId: string }) {
  const analysis = useQuery({ queryKey: ['v5', 'image', imageId, true], queryFn: () => v5Api.image(imageId, true) })
  if (analysis.isPending) return <Loading />
  if (analysis.isError) return <State title="Không tải được ảnh" description={analysis.error.message} />
  const data = analysis.data
  const evaluation = data.evaluation
  return <div className="v5-compare-column">
    <h3 className="mono">{imageId}</h3>
    <AnnotationViewer analysis={data} imageUrl={v5Api.imageUrl(imageId)} selection={null} onSelect={() => undefined} evaluation compact />
    <DecisionSummary analysis={data} />
    <table className="v5-table"><tbody>
      <tr><td>Effort dự đoán / thực</td><td>{number(data.effort.effort_score)} / {number(evaluation?.effort.effort_score)}</td></tr>
      <tr><td>Correction Cost dự đoán / thực</td><td>{seconds(data.costs.estimated_correction_cost)} / {seconds(evaluation?.correction_cost)}</td></tr>
      <tr><td>E[ADD] / ADD thực</td><td>{number(data.expected_operations.add)} / {number(evaluation?.operations.add)}</td></tr>
      <tr><td>Workflow đề xuất / oracle</td><td>{workflowName(data.decision.internal_workflow)} / {workflowName(evaluation?.decision.oracle_workflow ?? '—')}</td></tr>
      <tr><td>Regret</td><td>{seconds(evaluation?.decision.regret, 2)}</td></tr>
    </tbody></table>
  </div>
}

export default function DemoCases() {
  const demo = useQuery({ queryKey: ['v5', 'demo'], queryFn: v5Api.demoCases, staleTime: Infinity })
  const [compareIds, setCompareIds] = useState<string[]>([])
  const toggleCompare = (id: string) => setCompareIds(old => old.includes(id) ? old.filter(item => item !== id) : [...old, id].slice(-2))
  if (demo.isPending) return <Loading />
  if (demo.isError) return <State title="Không tải được demo cases" description={demo.error.message} retry={() => void demo.refetch()} />
  const groups = groupOrder.filter(name => demo.data.groups[name])
  return <div className="v5-page">
    <PageHeader title="Demo Cases" subtitle="Ca thành công và thất bại theo nhóm, chọn bằng luật cố định từ kết quả P5; không lọc bỏ failure." />
    <div className="v5-banner"><p>
      <b>Luật chọn:</b> success = |effort dự đoán − thực| nhỏ nhất trong nhóm; failure = lớn nhất; thêm {demo.data.largest_route_regret.length} ảnh có regret route lớn nhất.
      {' '}{demo.data.added_in_p6.note}
    </p></div>
    {compareIds.length > 0 && <section className="v5-card v5-compare">
      <div className="v5-card-head"><h3>So sánh cạnh nhau ({compareIds.length}/2)</h3><Button size="sm" variant="ghost" onClick={() => setCompareIds([])}><X size={14} /> Xóa</Button></div>
      <div className="v5-compare-grid">{compareIds.map(id => <CompareColumn key={id} imageId={id} />)}</div>
    </section>}
    {groups.map(name => {
      const group = demo.data.groups[name]
      return <section key={name} className="v5-group">
        <div className="section-title"><div><h2>{groupLabel[name] ?? name}</h2>{name in demo.data.added_in_p6.groups && <Badge tone="purple">thêm ở P6</Badge>}</div>
          <span>{group.success.length} success · {group.failure.length} failure</span></div>
        <div className="v5-case-grid">
          {group.success.map(item => <CaseCard key={'s' + item.image_id} item={item} outcome="success" compareIds={compareIds} toggleCompare={toggleCompare} />)}
          {group.failure.map(item => <CaseCard key={'f' + item.image_id} item={item} outcome="failure" compareIds={compareIds} toggleCompare={toggleCompare} />)}
        </div>
      </section>
    })}
    <section className="v5-group">
      <div className="section-title"><div><h2>Regret route lớn nhất</h2></div><span>Cost-sensitive policy so với oracle</span></div>
      <div className="v5-case-grid">{demo.data.largest_route_regret.map(item => <CaseCard key={'r' + item.image_id} item={item} outcome="regret" compareIds={compareIds} toggleCompare={toggleCompare} />)}</div>
    </section>
    <p className="v5-footnote">{demo.data.note}</p>
  </div>
}
