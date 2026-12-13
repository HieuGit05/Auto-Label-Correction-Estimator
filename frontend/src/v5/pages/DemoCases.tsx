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
        <Badge tone={outcome === 'success' ? 'green' : 'red'}>{outcome === 'success' ? 'Dự đoán sát' : outcome === 'failure' ? 'Dự đoán lệch' : 'Chọn sai phương án'}</Badge>
        <span className="mono muted">{item.image_id}</span>
      </div>
      <dl className="v5-mini-grid">
        <div><dt>Công sửa dự đoán / thực</dt><dd className="tabular">{number(item.predicted_effort_score)} / {number(item.observed_effort_score)} <small className={Math.abs(gap) > .2 ? 'bad' : ''}>({gap > 0 ? '+' : ''}{gap.toFixed(2)})</small></dd></div>
        <div><dt>Thời gian sửa dự đoán / thực</dt><dd className="tabular">{seconds(item.predicted_correction_cost, 0)} / {seconds(item.realized__correction_cost, 0)}</dd></div>
        <div><dt>Box AI / vật thật</dt><dd className="tabular">{item.prelabel_count} / {item.observed__ground_truth_count}</dd></div>
        <div><dt>Đề xuất / tốt nhất</dt><dd><Badge tone={decisionTone[item.decision]}>{decisionLabel[item.decision]}</Badge> <small>{workflowName(item.route__oracle)}</small></dd></div>
        {item.regret_seconds != null && <div><dt>Mức thiệt (J)</dt><dd className="tabular bad">{seconds(item.regret_seconds)}</dd></div>}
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
      <tr><td>Công sửa dự đoán / thực</td><td>{number(data.effort.effort_score)} / {number(evaluation?.effort.effort_score)}</td></tr>
      <tr><td>Chi phí sửa dự đoán / thực</td><td>{seconds(data.costs.estimated_correction_cost)} / {seconds(evaluation?.correction_cost)}</td></tr>
      <tr><td>Vật bị sót dự đoán / thực</td><td>{number(data.expected_operations.add)} / {number(evaluation?.operations.add)}</td></tr>
      <tr><td>Phương án đề xuất / tốt nhất</td><td>{workflowName(data.decision.internal_workflow)} / {workflowName(evaluation?.decision.oracle_workflow ?? '—')}</td></tr>
      <tr><td>Mức thiệt</td><td>{seconds(evaluation?.decision.regret, 2)}</td></tr>
    </tbody></table>
  </div>
}

export default function DemoCases() {
  const demo = useQuery({ queryKey: ['v5', 'demo'], queryFn: v5Api.demoCases, staleTime: Infinity })
  const [compareIds, setCompareIds] = useState<string[]>([])
  const toggleCompare = (id: string) => setCompareIds(old => old.includes(id) ? old.filter(item => item !== id) : [...old, id].slice(-2))
  if (demo.isPending) return <Loading />
  if (demo.isError) return <State title="Không tải được ảnh thử nghiệm" description={demo.error.message} retry={() => void demo.refetch()} />
  const groups = groupOrder.filter(name => demo.data.groups[name])
  return <div className="v5-page">
    <PageHeader title="Ảnh thử nghiệm" subtitle="Ca dự đoán sát và lệch theo từng nhóm ảnh, chọn bằng luật cố định từ kết quả P5; không lọc bỏ ca thất bại." />
    <div className="v5-banner"><p>
      <b>Luật chọn:</b> dự đoán sát = chênh lệch công sửa dự đoán và thực nhỏ nhất trong nhóm; dự đoán lệch = lớn nhất; thêm {demo.data.largest_route_regret.length} ảnh mà phương án đề xuất thiệt nhiều nhất so với lựa chọn tốt nhất.
    </p></div>
    {compareIds.length > 0 && <section className="v5-card v5-compare">
      <div className="v5-card-head"><h3>So sánh cạnh nhau ({compareIds.length}/2)</h3><Button size="sm" variant="ghost" onClick={() => setCompareIds([])}><X size={14} /> Xóa</Button></div>
      <div className="v5-compare-grid">{compareIds.map(id => <CompareColumn key={id} imageId={id} />)}</div>
    </section>}
    {groups.map(name => {
      const group = demo.data.groups[name]
      return <section key={name} className="v5-group">
        <div className="section-title"><div><h2>{groupLabel[name] ?? name}</h2>{name in demo.data.added_in_p6.groups && <Badge tone="purple">bổ sung ở P6</Badge>}</div>
          <span>{group.success.length} dự đoán sát · {group.failure.length} dự đoán lệch</span></div>
        <div className="v5-case-grid">
          {group.success.map(item => <CaseCard key={'s' + item.image_id} item={item} outcome="success" compareIds={compareIds} toggleCompare={toggleCompare} />)}
          {group.failure.map(item => <CaseCard key={'f' + item.image_id} item={item} outcome="failure" compareIds={compareIds} toggleCompare={toggleCompare} />)}
        </div>
      </section>
    })}
    <section className="v5-group">
      <div className="section-title"><div><h2>Phương án đề xuất thiệt nhiều nhất</h2></div><span>So với lựa chọn tốt nhất theo nhãn thật</span></div>
      <div className="v5-case-grid">{demo.data.largest_route_regret.map(item => <CaseCard key={'r' + item.image_id} item={item} outcome="regret" compareIds={compareIds} toggleCompare={toggleCompare} />)}</div>
    </section>
    <p className="v5-footnote">Ảnh mở ở chế độ so với nhãn thật. Mọi số giây là ước lượng mô phỏng.</p>
  </div>
}
