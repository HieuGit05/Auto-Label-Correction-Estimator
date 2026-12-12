import type { ReactNode } from 'react'
import { Badge, Info } from '../components/ui'
import { SIMULATED, decisionLabel, decisionTone, levelLabel, levelTone, number, percent, seconds, signedSeconds, subModeLabel, workflowName } from './format'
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

export function DecisionSummary({ analysis }: { analysis: Analysis }) {
  const { decision } = analysis
  const reason = decision.reason
  return <section className="v5-card v5-decision" aria-label="Recommended Workflow">
    <p className="v5-kicker">1 · Recommended Workflow</p>
    <div className="v5-decision-head">
      <Badge tone={decisionTone[decision.decision]}>{decisionLabel[decision.decision]}</Badge>
      {decision.correction_sub_mode && <Badge tone="blue">{subModeLabel[decision.correction_sub_mode]}</Badge>}
    </div>
    <p className="v5-reason">
      J thấp nhất trong 4 workflow ({seconds(reason.chosen_objective)}); thứ hai là {workflowName(reason.runner_up_workflow)} ({seconds(reason.runner_up_objective)}),
      chênh {seconds(reason.margin_to_runner_up, 2)}. Ước tính {number(reason.expected_prelabel_errors, 1)} lỗi pre-label trên {reason.prelabel_count} box và {number(reason.expected_add, 1)} vật bị sót.
    </p>
    <p className="v5-footnote">Policy: {decision.policy}. J = workload + λ × residual error cost.</p>
  </section>
}

export function AnalysisPanel({ analysis }: { analysis: Analysis }) {
  const { cutPoints } = useV5()
  const { effort, quality, costs, risk, expected_operations: operations } = analysis
  const isManual = analysis.decision.decision === 'manual_annotation'
  const quickReview = analysis.workflows.find(row => row.workflow === 'quick_review')
  const aiOptions = analysis.workflows.filter(row => row.workflow !== 'manual')
  const bestAi = [...aiOptions].sort((a, b) => (a.decision_objective ?? Infinity) - (b.decision_objective ?? Infinity))[0]
  const shownLevel: Level = effort.level_details[cutPoints]?.level ?? effort.level
  return <div className="v5-analysis">
    <DecisionSummary analysis={analysis} />
    <section className="v5-card">
      <dl className="v5-rows">
        <Row label="2 · Effort Score" value={<><b>{number(effort.effort_score)}</b> <Badge tone={levelTone[shownLevel]}>{levelLabel[shownLevel]}</Badge></>}
          hint="Tỷ lệ công sửa ước tính so với gán từ đầu (0–1). Level dùng ngưỡng gốc 0,2 / 0,6; ngưỡng cal-B nằm trong phần chi tiết.">
          <Meter value={effort.effort_score} level={shownLevel} />
          <details className="v5-details"><summary>Ngưỡng level</summary>
            <ul>{Object.entries(effort.level_details).map(([name, detail]) => <li key={name}>
              <span>{name === 'original' ? 'Gốc (chính)' : 'cal-B tuned'}: Medium từ {detail.medium_from}, High từ {detail.high_from}</span>
              <Badge tone={levelTone[detail.level]}>{levelLabel[detail.level]}</Badge>
              {detail.cal_b_macro_f1 != null && <small>macro-F1 cal-B {detail.cal_b_macro_f1}</small>}
            </li>)}</ul>
          </details>
        </Row>
        <Row label="3 · PQS" value={number(quality.prediction_quality_score)} hint="Prediction Quality Score dự đoán: 1 − lỗi chuẩn hóa ước tính.">
          <small className="muted">Severity-weighted: {number(quality.severity_quality_score)}</small>
        </Row>
        <Row label="4 · Correction Cost" value={seconds(costs.estimated_correction_cost)} hint="Số giây của các thao tác sửa ước tính (thêm, xóa, chỉnh khung, đổi lớp)." />
        <Row label={isManual ? '5 · Recommended Workflow Time' : '5 · AI-assisted Workload'} value={seconds(costs.estimated_recommended_workload)}
          hint="Workload của workflow được đề xuất: tìm kiếm + xác minh + sửa.">
          {isManual && bestAi && <small className="muted">Lựa chọn AI-assisted tốt nhất: {workflowName(bestAi.workflow)} · {seconds(bestAi.annotation_workload)} · J {seconds(bestAi.decision_objective)}</small>}
        </Row>
        <Row label="6 · Manual Workload" value={seconds(costs.estimated_manual_workload)} hint="Workload khi vẽ toàn bộ từ ảnh trống." />
        <Row label="7 · Saving / Saving Rate" value={<>{seconds(costs.estimated_saving)} · {percent(costs.estimated_saving_rate)}</>} hint={analysis.disclaimers.saving} />
        <Row label="8 · Residual / Critical Residual" value={<>{number(risk.residual_errors)} · {risk.residual_critical_errors == null ? 'không dự đoán' : number(risk.residual_critical_errors)}</>}
          hint={'Số lỗi còn lại sau workflow được chọn. Critical residual: ' + risk.residual_critical_errors_note} />
        <Row label="9 · ΔJ so với Always Quick Review" value={signedSeconds(costs.expected_decision_benefit_vs_quick_review == null ? null : -costs.expected_decision_benefit_vs_quick_review)}
          hint="J của workflow được chọn trừ J của Quick Review trên ảnh này (âm = tốt hơn Quick Review)." >
          {quickReview && <small className="muted">J Quick Review {seconds(quickReview.decision_objective)}</small>}
        </Row>
      </dl>
      <p className="v5-kicker">10 · Expected operations</p>
      <div className="v5-operations">
        {([['ADD', operations.add], ['DEL', operations.delete], ['RSZ', operations.resize], ['RLB', operations.relabel], ['DUP', operations.duplicate]] as const).map(([name, value]) =>
          <div key={name}><small>{name}</small><b className="tabular">{number(value, 2)}</b></div>)}
      </div>
      <p className="v5-footnote">Số giây: {SIMULATED}. {analysis.disclaimers.cost}</p>
    </section>
  </div>
}

export function WorkflowComparison({ analysis }: { analysis: Analysis }) {
  const evaluation = analysis.evaluation
  return <section className="v5-card">
    <div className="v5-card-head"><h3>Workflow Comparison</h3><small>4 workflow nội bộ → 3 quyết định đầu ra</small></div>
    <div className="v5-table-wrap"><table className="v5-table">
      <thead><tr><th>Workflow</th><th>Quyết định</th><th>Search</th><th>Verify</th><th>Correct</th><th>Workload</th><th>Residual</th><th>J</th>{evaluation && <th>J thực (GT)</th>}</tr></thead>
      <tbody>{analysis.workflows.map(row => {
        const realized = evaluation?.workflows.find(item => item.workflow === row.workflow)
        return <tr key={row.workflow} className={row.is_recommended ? 'selected' : ''}>
          <td>{row.display_name}{row.is_recommended && <Badge tone="blue">Đề xuất</Badge>}</td>
          <td>{decisionLabel[row.decision]}</td>
          <td>{seconds(row.search_seconds)}</td><td>{seconds(row.verification_seconds)}</td><td>{seconds(row.correction_seconds)}</td>
          <td><b>{seconds(row.annotation_workload)}</b></td><td>{number(row.residual_errors)}</td><td><b>{seconds(row.decision_objective)}</b></td>
          {evaluation && <td>{seconds(realized?.decision_objective)}</td>}
        </tr>
      })}</tbody>
    </table></div>
    <p className="v5-footnote">Mọi cột thời gian là {SIMULATED}. Manual được giữ trong bảng dù hiếm khi được chọn.</p>
  </section>
}

export function EvaluationComparison({ analysis }: { analysis: Analysis }) {
  const evaluation = analysis.evaluation
  if (!evaluation) return null
  const operations = analysis.expected_operations
  const rows: [string, number | null, number | null, (value: number | null) => string][] = [
    ['ADD', operations.add, evaluation.operations.add, value => number(value, 2)],
    ['DEL', operations.delete, evaluation.operations.delete, value => number(value, 2)],
    ['RSZ', operations.resize, evaluation.operations.resize, value => number(value, 2)],
    ['RLB', operations.relabel, evaluation.operations.relabel, value => number(value, 2)],
    ['DUP', operations.duplicate, evaluation.operations.duplicate, value => number(value, 2)],
    ['GT objects', operations.ground_truth_objects, evaluation.operations.ground_truth_objects, value => number(value, 1)],
    ['Effort Score', analysis.effort.effort_score, evaluation.effort.effort_score, value => number(value)],
    ['Correction Cost', analysis.costs.estimated_correction_cost, evaluation.correction_cost, value => seconds(value)],
    ['PQS', analysis.quality.prediction_quality_score, evaluation.prediction_quality_score, value => number(value)],
  ]
  const decision = evaluation.decision
  const sameDecision = decision.oracle_decision === analysis.decision.decision
  return <section className="v5-card v5-evaluation">
    <div className="v5-card-head"><h3>Evaluation Mode · so với GT</h3><Badge tone="purple">GT gắn sau inference</Badge></div>
    <div className="v5-table-wrap"><table className="v5-table">
      <thead><tr><th></th><th>Dự đoán</th><th>Thực tế (GT)</th><th>Chênh</th></tr></thead>
      <tbody>{rows.map(([name, predicted, observed, format]) => <tr key={name}>
        <td>{name}</td><td>{format(predicted)}</td><td>{format(observed)}</td>
        <td>{predicted == null || observed == null ? '—' : (predicted - observed > 0 ? '+' : '') + (predicted - observed).toFixed(2)}</td>
      </tr>)}</tbody>
    </table></div>
    <dl className="v5-rows">
      <Row label="Workflow đề xuất / oracle" value={<>{workflowName(decision.recommended_workflow)} / {workflowName(decision.oracle_workflow)}</>}>
        <Badge tone={sameDecision ? 'green' : 'amber'}>{sameDecision ? 'Cùng quyết định' : 'Khác quyết định'}</Badge>
      </Row>
      <Row label="Regret (J thực)" value={seconds(decision.regret, 2)} hint="J thực của workflow đề xuất trừ J thực của oracle (oracle dùng cờ hoàn hảo nên là cận dưới)." />
      <Row label="Critical residual thực" value={number(decision.realized_residual_critical_errors_recommended)} />
      <Row label="Nhóm challenge" value={evaluation.challenge_groups.length ? evaluation.challenge_groups.join(', ') : '—'} />
    </dl>
    <p className="v5-footnote">Nguồn: {evaluation.source}. Phần inference ở trên không đổi khi bật Evaluation.</p>
  </section>
}
