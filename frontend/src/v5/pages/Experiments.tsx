/* eslint-disable @typescript-eslint/no-explicit-any */
// Every number on this page is read from the locked P5 report (GET /v5/report).
import { useQuery } from '@tanstack/react-query'
import { useState, type ReactNode } from 'react'
import { Badge, Loading, PageHeader, State } from '../../components/ui'
import { v5Api } from '../api'
import { SIMULATED, groupLabel, number, percent, workflowName } from '../format'

const tabs = ['Overview', 'Effort Estimation', 'Object & Region Analysis', 'Decision Utility', 'Ablation', 'Robustness / Controlled Corruption'] as const
type Tab = typeof tabs[number]

const fixed = (value: unknown, digits = 3) => typeof value === 'number' ? value.toFixed(digits) : value == null ? '—' : String(value)
const interval = (value: unknown, digits = 3) => Array.isArray(value) ? `[${fixed(value[0], digits)}; ${fixed(value[1], digits)}]` : '—'
const status = (value: string) => <Badge tone={value === 'met' ? 'green' : 'red'}>{value === 'met' ? 'Đạt' : 'Không đạt'}</Badge>

function Card({ title, note, children }: { title: string; note?: ReactNode; children: ReactNode }) {
  return <section className="v5-card"><div className="v5-card-head"><h3>{title}</h3></div>{children}{note && <p className="v5-footnote">{note}</p>}</section>
}
function Table({ head, rows }: { head: ReactNode[]; rows: ReactNode[][] }) {
  return <div className="v5-table-wrap"><table className="v5-table">
    <thead><tr>{head.map((cell, index) => <th key={index}>{cell}</th>)}</tr></thead>
    <tbody>{rows.map((row, index) => <tr key={index}>{row.map((cell, column) => <td key={column}>{cell}</td>)}</tr>)}</tbody>
  </table></div>
}
const metricRow = (name: string, metric: any, digits = 3) => [name, fixed(metric?.observed_mean, digits), fixed(metric?.predicted_mean, digits), fixed(metric?.mae, digits), interval(metric?.mae_ci95, digits), fixed(metric?.bias, digits), fixed(metric?.spearman, 3)]
const metricHead = ['Đại lượng', 'Thực (mean)', 'Dự đoán (mean)', 'MAE', 'MAE CI95', 'Bias', 'Spearman']

function Overview({ report }: { report: any }) {
  const acceptance = report.acceptance_final_test
  const criteria = Object.entries(acceptance.criteria) as [string, any][]
  const counts = acceptance.status_counts
  const comparisons = report.decision.comparisons
  const main = comparisons['cost_sensitive - always_quick_review decision_objective']
  return <>
    <div className="v5-kpis">
      <div className="v5-kpi"><small>Acceptance final_test</small><b>{counts.met}/{counts.met + counts['not met']}</b><span>tiêu chí đạt</span></div>
      <div className="v5-kpi"><small>Primary (mục tiêu retake gốc)</small><b>{acceptance.primary_all_met ? 'Đạt hết' : 'Chưa đạt hết'}</b><span>ngưỡng 0,9 không hạ</span></div>
      <div className="v5-kpi"><small>AUROC Natural Good / Bad</small><b>{fixed(acceptance.criteria.natural_good_bad_auroc?.value)}</b><span>CI {interval(acceptance.criteria.natural_good_bad_auroc?.ci95)}</span></div>
      <div className="v5-kpi"><small>ΔJ cost-sensitive − Always QR</small><b>{fixed(main?.difference, 2)} s</b><span>CI {interval(main?.ci95, 2)}</span></div>
    </div>
    <Card title="Acceptance criteria (final_test, một lần chạy khóa)" note={acceptance.note}>
      <Table head={['Tiêu chí', 'Nhóm', 'Ngưỡng', 'Giá trị', 'CI95', 'Trạng thái']} rows={criteria.map(([name, item]) => [
        <span className="mono">{name}</span>, <small>{item.group}</small>, `${item.comparison} ${typeof item.threshold === 'object' ? JSON.stringify(item.threshold) : item.threshold}`,
        typeof item.value === 'object' && item.value ? Object.entries(item.value).map(([key, value]) => `${key}: ${fixed(value)}`).join(', ') : fixed(item.value),
        interval(item.ci95), status(item.status)])} />
    </Card>
    <Card title="Bản chất tập final_test" note={report.note}>
      <p className="v5-text">{typeof report.final_test_nature === 'string' ? report.final_test_nature : JSON.stringify(report.final_test_nature)}</p>
    </Card>
  </>
}

function EffortEstimation({ report }: { report: any }) {
  const estimation = report.estimation
  const groups = Object.entries(report.effort_score.groups) as [string, any][]
  const overall = report.effort_score.groups.overall
  const confusion: number[][] = overall.levels.confusion_observed_rows_predicted_columns
  const order: string[] = overall.levels.level_order
  return <>
    <Card title="Ước lượng cấp ảnh (final_test)" note={`Correction effort tính bằng ${SIMULATED}.`}>
      <Table head={metricHead} rows={[
        metricRow('PQS', estimation.pqs), metricRow('Normalized error', estimation.normalized_error),
        metricRow('Correction effort (s)', estimation.correction_effort_seconds, 2),
        ...Object.entries(estimation.expected_counts ?? {}).map(([name, metric]) => metricRow(name, metric)),
      ]} />
    </Card>
    <Card title="Effort Score theo nhóm challenge" note={report.effort_score.definition}>
      <Table head={['Nhóm', 'Ảnh', 'Thực', 'Dự đoán', 'MAE', 'Bias', 'Bias CI95', 'Recall Low / Med / High']} rows={groups.map(([name, group]) => [
        groupLabel[name] ?? name, group.images, fixed(group.effort_score.observed_mean), fixed(group.effort_score.predicted_mean), fixed(group.effort_score.mae),
        <span className={Math.abs(group.effort_score.bias) > .1 ? 'bad' : ''}>{fixed(group.effort_score.bias)}</span>, interval(group.effort_score.bias_ci95),
        order.map(level => fixed(group.levels.recall?.[level], 2)).join(' / ')])} />
    </Card>
    <div className="v5-two">
      <Card title="Ma trận level (toàn bộ, ngưỡng gốc)" note="Hàng = level thực, cột = level dự đoán.">
        <Table head={['Thực \\ Dự đoán', ...order]} rows={confusion.map((row, index) => [order[index], ...row.map(value => value.toLocaleString('vi-VN'))])} />
      </Card>
      <Card title="Ảnh tốt được đoán Low" note="Tiêu chí bổ sung ≥ 50%: không đạt với cả hai bộ ngưỡng. Effort bị co về giữa (xem bias nhóm good).">
        <Table head={['Ngưỡng', 'Ảnh tốt', 'Tỷ lệ đoán Low', 'Trong ảnh Low thật']} rows={Object.entries(report.good_images_predicted_low).map(([name, item]: [string, any]) => [
          name === 'original' ? 'Gốc 0,2 / 0,6' : 'cal-B tuned', item.good_images, percent(item.predicted_low_share, 1), percent(item.predicted_low_share_of_gt_low_good_images, 1)])} />
      </Card>
    </div>
  </>
}

function ObjectRegion({ report }: { report: any }) {
  const budgets = Object.entries(report.area_budget_recall.budgets) as [string, any][]
  const methods = Object.keys(budgets[0]?.[1] ?? {})
  return <>
    <Card title="Hiệu chỉnh xác suất (ECE)" note="Isotonic fit trên cal-A; đánh giá trên final_test.">
      <Table head={['Head', 'Số dòng', 'Positive', 'ECE raw', 'ECE calibrated']} rows={Object.entries(report.calibration).filter(([, item]: [string, any]) => item.ece_raw != null).map(([name, item]: [string, any]) => [
        <span className="mono">{name}</span>, item.rows?.toLocaleString('vi-VN'), item.positives?.toLocaleString('vi-VN'), fixed(item.ece_raw, 4), fixed(item.ece_calibrated, 4)])} />
    </Card>
    <Card title="Recall vật bị sót theo ngân sách diện tích" note="all_missed = mọi vật bị sót; giá trị là tỷ lệ vật sót nằm trong vùng được chỉ ra.">
      <Table head={['Ngân sách', ...methods]} rows={budgets.map(([budget, item]) => [percent(Number(budget)), ...methods.map(method => fixed(item[method]?.all_missed))])} />
    </Card>
    <Card title="Cờ Targeted mỗi ảnh" note="Policy Targeted đã khóa gắn cờ 0 pre-label trên final_test; cờ chủ yếu là vùng sót. Đây là kết quả thật, không chỉnh để hiển thị đẹp hơn.">
      <Table head={['Loại', 'Mỗi ảnh']} rows={[...Object.entries(report.flags.flags_per_image).map(([name, value]) => [name, fixed(value, 4)]),
        ['regions_per_image', fixed(report.flags.regions_per_image, 3)], ['merged_regions_per_image', fixed(report.flags.merged_regions_per_image, 3)]]} />
    </Card>
  </>
}

function DecisionUtility({ report }: { report: any }) {
  const policies = Object.entries(report.decision.policies) as [string, any][]
  const comparisons = Object.entries(report.decision.comparisons) as [string, any][]
  const lambdas = Object.entries(report.lambda_sweep) as [string, any][]
  const constrained = report.quality_constrained
  return <>
    <Card title="Policies (mean trên final_test)" note={`Best constant policy: ${report.decision.best_constant_policy_p1}. Route share chỉ mang tính mô tả. Oracle dùng GT nên là cận dưới, không triển khai được.`}>
      <Table head={['Policy', 'Workload', 'Residual', 'Critical', 'J', 'Route share']} rows={policies.map(([name, item]) => [
        <span className={name === 'cost_sensitive' ? 'v5-strong' : ''}>{name}</span>, fixed(item.annotation_workload, 1), fixed(item.residual_errors, 2), fixed(item.residual_critical_errors, 3), fixed(item.decision_objective, 1),
        <small>{Object.entries(item.route_share_descriptive_only ?? {}).map(([route, share]) => `${workflowName(route)} ${percent(share as number)}`).join(' · ')}</small>])} />
    </Card>
    <Card title="So sánh ghép cặp (bootstrap 2.000 lần)">
      <Table head={['So sánh', 'Giá trị', 'Tham chiếu', 'Chênh', 'CI95']} rows={comparisons.map(([name, item]) => [name, fixed(item.value, 2), fixed(item.reference, 2), fixed(item.difference, 3), interval(item.ci95, 3)])} />
    </Card>
    <Card title="Quality-constrained policy: thất bại" note="Ràng buộc chất lượng bị vi phạm ở nhiều ảnh và đẩy phần lớn ảnh sang Manual với J cao hơn nhiều; policy chính vẫn là cost-sensitive.">
      <Table head={['Mức', 'Quality level', 'Workload', 'Residual', 'Violation', 'Manual share']} rows={Object.entries(constrained.levels).map(([name, item]: [string, any]) => [
        name, fixed(item.quality_level, 2), fixed(item.model.annotation_workload, 1), fixed(item.model.residual_errors, 2),
        <span className="bad">{percent(item.model.violation_rate, 1)}</span>, percent(item.model.manual_share, 1)])} />
    </Card>
    <Card title="Độ nhạy λ" note="λ = 2 đã khóa; các mức khác chỉ để mô tả, không dùng để chọn lại.">
      <Table head={['λ', 'Workload', 'Residual', 'J cost-sensitive', 'J const QR', 'Route share']} rows={lambdas.map(([lambda, item]) => [
        lambda, fixed(item.cost_sensitive.annotation_workload, 1), fixed(item.cost_sensitive.residual_errors, 2), fixed(item.cost_sensitive.decision_objective, 1), fixed(item.constant_mean_objective?.quick_review, 1),
        <small>{Object.entries(item.route_share_descriptive_only ?? {}).map(([route, share]) => `${workflowName(route)} ${percent(share as number)}`).join(' · ')}</small>])} />
    </Card>
  </>
}

function Ablation({ report }: { report: any }) {
  const duplicate = report.duplicate_rule_ablation
  const sources = report.missing_count_sources_ablation
  const severity = report.severity_quality_score
  return <>
    <Card title="Duplicate Rule (IoU ≥ 0,95)" note={duplicate.marked_boxes === 0 ? "Trên final_test Duplicate Rule không đánh dấu box nào, nên ablation cho chênh 0: detector YOLO26 hầu như không sinh box trùng." : "Box bị Duplicate Rule đánh dấu được đặt p_DELETE = p_DUPLICATE = 1."}>
      <Table head={['Box được đánh dấu', 'Ảnh có box đánh dấu', 'ΔJ (có − không rule)', 'CI95']} rows={[[duplicate.marked_boxes, duplicate.images_with_marked_boxes, fixed(duplicate.j_with_rule_minus_without.difference, 3), interval(duplicate.j_with_rule_minus_without.ci95)]]} />
    </Card>
    <Card title="Nguồn đếm vật bị sót" note={sources.note}>
      <Table head={['Nguồn', 'Count ADD MAE', 'Effort MAE', 'PQS MAE', 'J mean']} rows={Object.entries(sources.sources).map(([name, item]: [string, any]) => [
        <span className={name === sources.selected ? 'v5-strong' : ''}>{name}</span>, fixed(item.count_add?.mae), fixed(item.correction_effort?.mae, 2), fixed(item.pqs?.mae, 4), fixed(item.cost_sensitive_mean_objective, 2)])} />
    </Card>
    <Card title="Trọng số severity" note={`Protocol: ${severity.protocol_weighting}.`}>
      <Table head={['Cách gán', 'MAE', 'Bias', 'Spearman', 'Bias Natural Good', 'Bias Dense Bad']} rows={['assigned_class', 'expected_true_class'].map(name => [
        name, fixed(severity[name].severity_quality_score.mae, 4), fixed(severity[name].severity_quality_score.bias, 4), fixed(severity[name].severity_quality_score.spearman),
        fixed(severity[name].groups_bias?.natural_good), fixed(severity[name].groups_bias?.dense_bad)])} />
    </Card>
  </>
}

function Robustness({ report }: { report: any }) {
  const corruption = report.controlled_corruption
  const operations = Object.entries(corruption.effort_score.operations) as [string, any][]
  const weak = report.weak_detector
  const detectors = Object.entries(weak.detectors) as [string, any][]
  const paired = Object.entries(weak.paired_pretrained_minus_fine_tuned) as [string, any][]
  return <>
    <Card title="Controlled corruption: Spearman theo mức hỏng" note={`${corruption.images} ảnh, ${corruption.variants.toLocaleString('vi-VN')} biến thể. Chỉ xóa box và nhân đôi đạt ngưỡng 0,9; dịch box, đổi lớp và thêm box giả gần như vô hình với pipeline (đặc trưng dựa trên confidence của detector). ${corruption.note}`}>
      <Table head={['Phép', 'Chuỗi', 'Spearman dự đoán', 'Spearman thực (tham chiếu)', 'Monotone dự đoán', 'Đạt ≥ 0,9']} rows={operations.map(([name, item]) => [
        name, item.series, <span className={item.mean_spearman_predicted < .9 ? 'bad' : ''}>{fixed(item.mean_spearman_predicted)}</span>, fixed(item.mean_spearman_observed_reference), percent(item.monotone_share_predicted, 1),
        status(item.mean_spearman_predicted >= .9 ? 'met' : 'not met')])} />
    </Card>
    <Card title="Detector yếu (YOLO26s pretrained) so với fine-tuned" note={weak.protocol}>
      <Table head={['Detector', 'Precision', 'Recall', 'F1', 'Effort thực', 'Effort dự đoán', 'Bias']} rows={detectors.map(([name, item]) => [
        name, fixed(item.quality.precision), fixed(item.quality.recall), fixed(item.quality.f1), fixed(item.effort_score.observed_mean), fixed(item.effort_score.predicted_mean),
        <span className={Math.abs(item.effort_score.bias) > .1 ? 'bad' : ''}>{fixed(item.effort_score.bias)}</span>])} />
      <Table head={['Pretrained − fine-tuned', 'Chênh', 'CI95']} rows={paired.map(([name, item]) => [name, fixed(item.difference), interval(item.ci95)])} />
    </Card>
  </>
}

export default function Experiments() {
  const report = useQuery({ queryKey: ['v5', 'report'], queryFn: v5Api.report, staleTime: Infinity })
  const [tab, setTab] = useState<Tab>('Overview')
  if (report.isPending) return <Loading />
  if (report.isError) return <State title="Không tải được báo cáo P5" description={report.error.message} retry={() => void report.refetch()} />
  const data = report.data
  return <div className="v5-page">
    <PageHeader title="Experiments" subtitle={`Báo cáo P5 trên final_test (${data.version}, commit ${String(data.git_commit).slice(0, 7)}). Hiển thị cả kết quả đạt và không đạt.`} />
    <div className="v5-tabs" role="tablist">{tabs.map(name => <button key={name} role="tab" type="button" aria-selected={tab === name} onClick={() => setTab(name)}>{name}</button>)}</div>
    <div className="v5-stack">
      {tab === 'Overview' && <Overview report={data} />}
      {tab === 'Effort Estimation' && <EffortEstimation report={data} />}
      {tab === 'Object & Region Analysis' && <ObjectRegion report={data} />}
      {tab === 'Decision Utility' && <DecisionUtility report={data} />}
      {tab === 'Ablation' && <Ablation report={data} />}
      {tab === 'Robustness / Controlled Corruption' && <Robustness report={data} />}
    </div>
    <p className="v5-footnote">Mọi số giây là {SIMULATED}. final_test là holdout tái sử dụng (ảnh test của V3/V4), V5 đọc lần đầu ở P5; không có gì được tune trên đó.</p>
  </div>
}
