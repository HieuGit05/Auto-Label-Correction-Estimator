import { ExternalLink } from 'lucide-react'
import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { Badge, Button, Info } from '../components/ui'
import { SIMULATED, SIMULATED_NOTE, decisionLabel, decisionTone, levelLabel, levelTone, number, percent, seconds, signedSeconds, subModeLabel, workflowName } from './format'
import type { Analysis, Level } from './types'
import { useV5 } from './workspace'

function Row({ label, value, hint, children }: { label: string; value: ReactNode; hint?: string; children?: ReactNode }) {
  return <div className="v5-row">
    <dt>{label}{hint && <Info text={hint} />}</dt>
    <dd className="tabular">{value}</dd>
    {children && <div className="v5-row-extra">{children}</div>}
  </div>
}

function Meter({ value, level }: { value: number | null; level: Level }) {
  const colour = { low: 'var(--green)', medium: 'var(--amber)', high: 'var(--red)' }[level]
  return <span className="v5-meter" aria-hidden="true"><i style={{ width: `${Math.min(1, Math.max(0, value ?? 0)) * 100}%`, background: colour }} /></span>
}

function totalOperations(analysis: Analysis) {
  const { add, delete: remove, resize, relabel } = analysis.expected_operations
  const parts = [add, remove, resize, relabel]
  return parts.some(value => value == null) ? null : parts.reduce<number>((sum, value) => sum + (value ?? 0), 0)
}

/** The recommended workflow in plain words (used on the analysis page and in comparisons). */
export function DecisionSummary({ analysis }: { analysis: Analysis }) {
  const { decision } = analysis
  const reason = decision.reason
  return <section className="v5-card v5-decision" aria-label="Phương án xử lý đề xuất">
    <p className="v5-kicker">Phương án xử lý đề xuất</p>
    <div className="v5-decision-head">
      <Badge tone={decisionTone[decision.decision]}>{decisionLabel[decision.decision]}</Badge>
      {decision.correction_sub_mode && <Badge tone="blue">{subModeLabel[decision.correction_sub_mode]}</Badge>}
    </div>
    <p className="v5-reason">
      ALCE ước lượng khoảng <b>{number(reason.expected_prelabel_errors, 1)}</b> lỗi trên {reason.prelabel_count} box AI
      và <b>{number(reason.expected_add, 1)}</b> vật bị sót. Trong bốn phương án, <b>{workflowName(decision.internal_workflow)}</b> có
      tổng chi phí thấp nhất (thời gian xử lý cộng mức phạt cho lỗi còn lại); phương án kế tiếp là {workflowName(reason.runner_up_workflow)}.
    </p>
  </section>
}

export function AnalysisPanel({ analysis }: { analysis: Analysis }) {
  const { cutPoints } = useV5()
  const { effort, quality, costs, risk, expected_operations: operations } = analysis
  const shownLevel: Level = effort.level_details[cutPoints]?.level ?? effort.level
  const operationsTotal = totalOperations(analysis)
  return <div className="v5-analysis">
    <DecisionSummary analysis={analysis} />
    <section className="v5-card" aria-label="Kết quả chính">
      <dl className="v5-rows">
        <Row label="Mức độ cần chỉnh sửa" value={<Badge tone={levelTone[shownLevel]}>{levelLabel[shownLevel]}</Badge>}
          hint="Tỷ lệ công sửa ước lượng so với gán nhãn từ đầu (thang 0–1). Ngưỡng: Trung bình từ 0,2, Cao từ 0,6.">
          <Meter value={effort.effort_score} level={shownLevel} />
          <small className="muted tabular">Điểm công sửa {number(effort.effort_score)} / 1</small>
        </Row>
        <Row label="Điểm chất lượng nhãn" value={number(quality.prediction_quality_score)} hint="1 trừ tỷ lệ lỗi ước lượng của nhãn AI (1 = không lỗi)." />
        <Row label={costs.recommended_workload_is_ai_assisted ? 'Thời gian xử lý với nhãn AI' : 'Thời gian theo phương án đề xuất'} value={seconds(costs.estimated_recommended_workload)}
          hint="Thời gian của phương án đề xuất: tìm kiếm, kiểm tra và sửa. Ước lượng mô phỏng." />
        <Row label="Thời gian gán nhãn từ đầu" value={seconds(costs.estimated_manual_workload)} hint="Vẽ toàn bộ box trên ảnh trống. Ước lượng mô phỏng." />
        <Row label="Tỷ lệ tiết kiệm dự kiến" value={percent(costs.estimated_saving_rate)} hint="Phần tiết kiệm so với gán nhãn từ đầu chủ yếu đến từ việc có sẵn nhãn AI của YOLO26s. Đóng góp riêng của ALCE là lợi ích của việc chọn phương án so với luôn duyệt nhanh (xem Phân tích chuyên sâu).">
          <small className="muted tabular">Tiết kiệm {seconds(costs.estimated_saving)} so với gán nhãn từ đầu</small>
        </Row>
        <Row label="Lỗi dự kiến còn lại" value={number(risk.residual_errors, 1)} hint="Số lỗi ước lượng vẫn còn sau khi làm theo phương án đề xuất." />
        <Row label="Số thao tác chỉnh sửa dự kiến" value={number(operationsTotal, 1)} hint="Tổng số lần thêm, xóa, chỉnh khung và đổi lớp ước lượng nếu sửa hết lỗi.">
          <small className="muted tabular">Thêm {number(operations.add, 1)} · Xóa {number(operations.delete, 1)} · Chỉnh khung {number(operations.resize, 1)} · Đổi lớp {number(operations.relabel, 1)}</small>
        </Row>
      </dl>
      <Button asChild variant="default"><Link to={`/cvat?image=${encodeURIComponent(analysis.image_id)}`}><ExternalLink size={15} /> Chuyển sang CVAT</Link></Button>
      <p className="v5-footnote">{SIMULATED_NOTE}</p>
    </section>
    <DeepAnalysis analysis={analysis} />
  </div>
}

function DeepAnalysis({ analysis }: { analysis: Analysis }) {
  const { health } = useV5()
  const { decision, effort, quality, costs, risk } = analysis
  const reason = decision.reason
  const quickReview = analysis.workflows.find(row => row.workflow === 'quick_review')
  return <details className="v5-card v5-deep">
    <summary><b>Phân tích chuyên sâu</b><small>tổng chi phí J, λ, chi phí sửa, bảng phương án, ngưỡng mức</small></summary>
    <div className="v5-explain">
      <p><b>Chi phí sửa toàn bộ lỗi</b> ({seconds(costs.estimated_correction_cost)}) là thời gian nếu sửa hết mọi lỗi ước lượng: thêm vật bị sót, xóa box thừa, chỉnh khung, đổi lớp.</p>
      <p><b>Thời gian của phương án được chọn</b> ({seconds(costs.estimated_recommended_workload)}) gồm thời gian tìm kiếm, kiểm tra và sửa những lỗi mà phương án đó phát hiện được. Lỗi không được phát hiện vẫn còn lại ({number(risk.residual_errors, 1)} lỗi) và được tính vào J như một khoản phạt.</p>
    </div>
    <dl className="v5-rows">
      <Row label="J của phương án được chọn" value={seconds(reason.chosen_objective)} hint="J = thời gian xử lý + λ × chi phí lỗi còn lại." />
      <Row label={`Phương án kế tiếp (${workflowName(reason.runner_up_workflow)})`} value={seconds(reason.runner_up_objective)}>
        <small className="muted">Chênh {seconds(reason.margin_to_runner_up, 2)}</small>
      </Row>
      <Row label="Hệ số phạt lỗi còn lại λ" value={number(health?.penalty_factor_lambda, 1)} hint={`Cố định khi khóa protocol; hồ sơ chi phí ${health?.cost_profile ?? '—'}.`} />
      <Row label="ΔJ so với luôn duyệt nhanh" value={signedSeconds(costs.expected_decision_benefit_vs_quick_review == null ? null : -costs.expected_decision_benefit_vs_quick_review)}
        hint="Âm nghĩa là phương án được chọn tốt hơn duyệt nhanh trên ảnh này.">
        {quickReview && <small className="muted">J duyệt nhanh {seconds(quickReview.decision_objective)}</small>}
      </Row>
      <Row label="Chi phí sửa toàn bộ lỗi" value={seconds(costs.estimated_correction_cost)} />
      <Row label="Điểm chất lượng có trọng số mức nghiêm trọng (SQS)" value={number(quality.severity_quality_score)} />
      <Row label="Lỗi còn lại ở lớp quan trọng" value={risk.residual_critical_errors == null ? 'không dự đoán' : number(risk.residual_critical_errors)} hint="Pipeline đã khóa không dự đoán đại lượng này; giá trị thực chỉ có khi so với nhãn thật." />
      <Row label="Ngưỡng mức (gốc / cal-B)" value={<>{Object.entries(effort.level_details).map(([name, detail]) =>
        <Badge key={name} tone={levelTone[detail.level]}>{name === 'original' ? 'Gốc' : 'cal-B'}: {levelLabel[detail.level]}</Badge>)}</>}
        hint="Gốc: 0,2 / 0,6 (chính). cal-B: ngưỡng chọn trên cal-B theo macro-F1, chỉ để tham khảo." />
    </dl>
    <WorkflowComparison analysis={analysis} />
    <p className="v5-footnote">Chính sách: chọn phương án có J nhỏ nhất (đã khóa ở P5). Mọi số giây là {SIMULATED}.</p>
  </details>
}

export function WorkflowComparison({ analysis }: { analysis: Analysis }) {
  const evaluation = analysis.evaluation
  return <div className="v5-table-wrap"><table className="v5-table">
    <thead><tr><th>Phương án</th><th>Tìm kiếm</th><th>Kiểm tra</th><th>Sửa</th><th>Thời gian</th><th>Lỗi còn lại</th><th>J</th>{evaluation && <th>J thực</th>}</tr></thead>
    <tbody>{analysis.workflows.map(row => {
      const realized = evaluation?.workflows.find(item => item.workflow === row.workflow)
      return <tr key={row.workflow} className={row.is_recommended ? 'selected' : ''}>
        <td>{workflowName(row.workflow)}{row.is_recommended && <Badge tone="blue">Đề xuất</Badge>}</td>
        <td>{seconds(row.search_seconds)}</td><td>{seconds(row.verification_seconds)}</td><td>{seconds(row.correction_seconds)}</td>
        <td><b>{seconds(row.annotation_workload)}</b></td><td>{number(row.residual_errors, 1)}</td><td><b>{seconds(row.decision_objective)}</b></td>
        {evaluation && <td>{seconds(realized?.decision_objective)}</td>}
      </tr>
    })}</tbody>
  </table></div>
}

export function EvaluationComparison({ analysis }: { analysis: Analysis }) {
  const evaluation = analysis.evaluation
  if (!evaluation) return null
  const operations = analysis.expected_operations
  const rows: [string, number | null, number | null, (value: number | null) => string][] = [
    ['Thêm vật bị sót', operations.add, evaluation.operations.add, value => number(value, 1)],
    ['Xóa box thừa', operations.delete, evaluation.operations.delete, value => number(value, 1)],
    ['Chỉnh khung', operations.resize, evaluation.operations.resize, value => number(value, 1)],
    ['Đổi lớp', operations.relabel, evaluation.operations.relabel, value => number(value, 1)],
    ['Điểm công sửa', analysis.effort.effort_score, evaluation.effort.effort_score, value => number(value)],
    ['Chi phí sửa toàn bộ lỗi', analysis.costs.estimated_correction_cost, evaluation.correction_cost, value => seconds(value)],
    ['Điểm chất lượng nhãn', analysis.quality.prediction_quality_score, evaluation.prediction_quality_score, value => number(value)],
  ]
  const decision = evaluation.decision
  const sameDecision = decision.oracle_decision === analysis.decision.decision
  return <section className="v5-card v5-evaluation">
    <div className="v5-card-head"><h3>So với nhãn thật</h3><Badge tone="purple">Chỉ gắn sau khi đã dự đoán</Badge></div>
    <div className="v5-table-wrap"><table className="v5-table">
      <thead><tr><th></th><th>Dự đoán</th><th>Thực tế</th></tr></thead>
      <tbody>{rows.map(([name, predicted, observed, format]) => <tr key={name}><td>{name}</td><td>{format(predicted)}</td><td>{format(observed)}</td></tr>)}</tbody>
    </table></div>
    <dl className="v5-rows">
      <Row label="Đề xuất / tốt nhất theo nhãn thật" value={<>{workflowName(decision.recommended_workflow)} / {workflowName(decision.oracle_workflow)}</>}>
        <Badge tone={sameDecision ? 'green' : 'amber'}>{sameDecision ? 'Cùng quyết định' : 'Khác quyết định'}</Badge>
      </Row>
      <Row label="Mức thiệt so với lựa chọn tốt nhất" value={seconds(decision.regret, 2)} hint="J thực của phương án đề xuất trừ J thực của oracle (oracle dùng nhãn thật nên là cận dưới)." />
    </dl>
  </section>
}
