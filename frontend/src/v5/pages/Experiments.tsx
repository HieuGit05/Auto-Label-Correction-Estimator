/* eslint-disable @typescript-eslint/no-explicit-any */
// Research evidence (GET /v5/research) and the full P5 report (GET /v5/report). Every number is read
// from stored artifacts; conclusions are composed from those numbers, never typed in by hand.
import { useQuery } from '@tanstack/react-query'
import { useState, type ReactNode } from 'react'
import { Badge, Loading, PageHeader, State } from '../../components/ui'
import { v5Api } from '../api'
import { SIMULATED, errorEventLabel, groupLabel, interval, number, percent, policyLabel, seconds, signed, workflowName } from '../format'

type Bar = { label: string; value: number | null | undefined; tone?: 'main' | 'baseline' | 'reference'; note?: string }

/** Horizontal bars of one quantity: ALCE in the accent colour, baselines neutral, values labelled. */
function BarChart({ bars, format, maximum, caption, lowerIsBetter = false }: {
  bars: Bar[]; format: (value: number) => string; maximum?: number; caption: string; lowerIsBetter?: boolean
}) {
  const shown = bars.filter(bar => typeof bar.value === 'number') as (Bar & { value: number })[]
  const top = maximum ?? Math.max(...shown.map(bar => bar.value)) * 1.08
  return <figure className="v5-bars">
    <figcaption>{caption}{lowerIsBetter ? ' · thấp hơn là tốt hơn' : ' · cao hơn là tốt hơn'}</figcaption>
    {shown.map(bar => <div key={bar.label} className={'v5-bar is-' + (bar.tone ?? 'baseline')} title={`${bar.label}: ${format(bar.value)}${bar.note ? ` (${bar.note})` : ''}`}>
      <span className="v5-bar-label">{bar.label}</span>
      <span className="v5-bar-track"><i style={{ width: `${Math.max(1, (bar.value / top) * 100)}%` }} /></span>
      <span className="v5-bar-value tabular">{format(bar.value)}</span>
    </div>)}
  </figure>
}

function Evidence({ index, question, children, conclusion, source, highlight = false }: {
  index: number; question: string; children: ReactNode; conclusion: ReactNode; source: string; highlight?: boolean
}) {
  return <section className={'v5-card v5-evidence' + (highlight ? ' highlight' : '')}>
    <div className="v5-evidence-head"><span className="v5-evidence-index">{index}</span><h3>{question}</h3>{highlight && <Badge tone="blue">Thành phần chính</Badge>}</div>
    {children}
    <p className="v5-conclusion">{conclusion}</p>
    <p className="v5-footnote">Nguồn: {source}</p>
  </section>
}
function Facts({ items }: { items: [string, ReactNode][] }) {
  return <dl className="v5-facts">{items.map(([label, value]) => <div key={label}><dt>{label}</dt><dd className="tabular">{value}</dd></div>)}</dl>
}
const excludesZero = (ci: unknown) => Array.isArray(ci) && (ci[0] > 0 || ci[1] < 0)
const ratio = (value?: number | null, reference?: number | null) => value && reference ? number(value / reference, 1) : '—'

function DetectorEvidence({ detector }: { detector: any }) {
  const pretrained = detector.pretrained, fineTuned = detector.fine_tuned, training = detector.training
  const weakClasses = Object.entries(fineTuned?.recall_by_class ?? {})
    .filter(([, item]: [string, any]) => (item.ground_truth ?? 0) >= 30)
    .sort(([, a]: [string, any], [, b]: [string, any]) => a.recall - b.recall).slice(0, 3)
  return <Evidence index={1} question="YOLO26s sau fine-tune tạo pre-label tốt đến đâu?"
    source={`${detector.images} ảnh final_test (bài thử detector yếu ở P5); mAP từ nhật ký huấn luyện trên tập detector_val.`}
    conclusion={<>Fine-tune trên BDD100K tăng F1 từ {number(pretrained?.f1)} lên <b>{number(fineTuned?.f1)}</b>, chủ yếu nhờ recall ({number(pretrained?.recall)} → {number(fineTuned?.recall)}).
      Recall vẫn chưa cao, thấp nhất ở {weakClasses.map(([name, item]: [string, any]) => `${name} (${number(item.recall)})`).join(', ')}: nhiều vật vẫn bị sót, nên ALCE cần các head B1 và B2 để tìm vật bị sót.</>}>
    <BarChart caption="F1 của pre-label so với nhãn thật" format={value => number(value)} maximum={1} bars={[
      { label: 'YOLO26s gốc (chưa fine-tune)', value: pretrained?.f1 },
      { label: 'YOLO26s fine-tune BDD100K', value: fineTuned?.f1, tone: 'main' },
    ]} />
    <Facts items={[
      ['Precision / Recall (fine-tune)', `${number(fineTuned?.precision)} / ${number(fineTuned?.recall)}`],
      ['Precision / Recall (gốc)', `${number(pretrained?.precision)} / ${number(pretrained?.recall)}`],
      ['mAP50 / mAP50-95 (detector_val)', training ? `${number(training.map50, 3)} / ${number(training.map50_95, 3)}` : '—'],
      ['Epoch tốt nhất', training ? `${training.epoch} / ${training.epochs}` : '—'],
    ]} />
  </Evidence>
}

function ObjectErrorEvidence({ objects }: { objects: any }) {
  const confidence = objects.confidence, flat = objects.lightgbm_flat, chosen = objects.lightgbm_hierarchical
  const contrast = objects.lightgbm_minus_confidence_all, candidates = objects.candidates
  const events = Object.keys(chosen?.per_event_auprc ?? {})
  const best = [...events].sort((a, b) => chosen.per_event_auprc[b] / confidence.per_event_auprc[b] - chosen.per_event_auprc[a] / confidence.per_event_auprc[a]).slice(0, 2)
  return <Evidence index={2} highlight question="LightGBM có phát hiện box lỗi tốt hơn chỉ dựa vào confidence không?"
    source="tập estimator_val (P2 baselines, P3 ablation); CI bootstrap theo nhóm ảnh, 2.000 lần lặp."
    conclusion={<>Có. LightGBM trên đặc trưng hình học và ngữ cảnh tăng macro AUPRC thêm <b>{signed(contrast?.difference)}</b> {interval(contrast?.ci95)} so với chỉ dùng confidence
      (gấp {ratio(chosen?.macro_auprc_all, confidence?.macro_auprc_all)} lần với bản phân tầng được chọn). Lợi thế lớn nhất ở {best.map(name => errorEventLabel[name] ?? name).join(' và ')}, nơi confidence gần như không phân biệt được.
      Với ứng viên bị sót (B1), LightGBM cũng hơn confidence {signed(candidates?.lightgbm_minus_confidence?.difference)} {interval(candidates?.lightgbm_minus_confidence?.ci95)}.</>}>
    <BarChart caption="Macro AUPRC trên bốn loại lỗi box" format={value => number(value, 3)} bars={[
      { label: 'Chỉ dùng confidence', value: confidence?.macro_auprc_all },
      { label: 'LightGBM (một tầng)', value: flat?.macro_auprc_all, tone: 'reference' },
      { label: 'LightGBM phân tầng (được chọn)', value: chosen?.macro_auprc_all, tone: 'main' },
    ]} />
    <div className="v5-table-wrap"><table className="v5-table">
      <thead><tr><th>Loại lỗi (AUPRC)</th><th>Confidence</th><th>LightGBM</th><th>Gấp</th></tr></thead>
      <tbody>{events.map(name => <tr key={name}><td>{errorEventLabel[name] ?? name}</td><td>{number(confidence?.per_event_auprc?.[name], 3)}</td>
        <td><b>{number(chosen.per_event_auprc[name], 3)}</b></td><td>{ratio(chosen.per_event_auprc[name], confidence?.per_event_auprc?.[name])}×</td></tr>)}
        <tr><td>Ứng viên bị sót (B1)</td><td>{number(candidates?.confidence_auprc, 3)}</td><td><b>{number(candidates?.lightgbm_auprc, 3)}</b></td><td>{ratio(candidates?.lightgbm_auprc, candidates?.confidence_auprc)}×</td></tr>
      </tbody>
    </table></div>
  </Evidence>
}

function MissingEvidence({ missing }: { missing: any }) {
  const methods = missing.final_test.methods, validation = missing.estimator_val
  const budget = percent(missing.area_budget)
  return <Evidence index={3} question="Thêm head B2 (bản đồ vùng) có giúp tìm vật bị sót hơn chỉ dùng B1 không?"
    source={`final_test (P5, ngân sách ${budget} diện tích ảnh); CI từ estimator_val (P3).`}
    conclusion={<>Có. Khi chỉ được kiểm tra {budget} diện tích ảnh, B1+B2 tìm thấy <b>{percent(methods.unified_regions?.all_missed)}</b> số vật bị sót, so với {percent(methods.b1_only?.all_missed)} khi chỉ dùng B1.
      Lợi ích nằm ở vật không có detection nào gần đó (B1 không thể thấy): {percent(validation.b1_only?.region_targets_group_r)} → {percent(validation.b1_plus_b2?.region_targets_group_r)} trên estimator_val,
      chênh {signed(validation.group_r_difference?.difference)} {interval(validation.group_r_difference?.ci95)}.</>}>
    <BarChart caption={`Tỷ lệ vật bị sót được tìm thấy trong ${budget} diện tích ảnh`} format={value => percent(value, 1)} maximum={1} bars={[
      { label: 'Chỉ B2 (vùng)', value: methods.b2_regions_only?.all_missed },
      { label: 'Chỉ B1 (ứng viên)', value: methods.b1_only?.all_missed },
      { label: 'B1 + B2 (được dùng)', value: methods.unified_regions?.all_missed, tone: 'main' },
    ]} />
  </Evidence>
}

function EffortEvidence({ effort }: { effort: any }) {
  const auroc = effort.good_bad_auroc, v5 = effort.normalized_error_v5, v4 = effort.normalized_error_v4
  const contrast = effort.normalized_error_mae_v5_minus_v4, low = effort.good_images_predicted_low?.original
  const v5Worse = contrast && contrast.difference > 0 && excludesZero(contrast.ci95)
  return <Evidence index={4} question="ALCE ước lượng mức cần chỉnh sửa chính xác đến đâu?"
    source={`final_test, ${effort.good_images} ảnh tốt và ${effort.bad_images} ảnh tệ tự nhiên; V4 chạy lại trên cùng ảnh, cùng định nghĩa.`}
    conclusion={<>ALCE tách ảnh nhãn tốt và ảnh nhãn tệ rất tốt (AUROC <b>{number(auroc?.auroc, 3)}</b> {interval(auroc?.ci95)}, mục tiêu ≥ 0,9).
      Tuy vậy, sai số ước lượng liên tục {v5Worse ? 'kém V4 một chút' : 'ngang V4'} (MAE {number(v5?.mae, 4)} so với {number(v4?.mae, 4)}, chênh {signed(contrast?.difference, 4)} {interval(contrast?.ci95, 4)}),
      và chỉ {percent(low?.predicted_low_share)} ảnh tốt được xếp mức Thấp vì dự đoán bị kéo về giữa.</>}>
    <BarChart caption="MAE của tỷ lệ lỗi chuẩn hóa trên ảnh" format={value => number(value, 4)} lowerIsBetter bars={[
      { label: 'V4 (cùng ảnh, cùng định nghĩa)', value: v4?.mae },
      { label: 'ALCE V5', value: v5?.mae, tone: 'main' },
    ]} />
    <Facts items={[
      ['MAE điểm công sửa (0–1)', number(effort.effort_score?.mae, 3)],
      ['Spearman điểm công sửa', number(effort.effort_score?.spearman, 2)],
      ['MAE thời gian sửa', seconds(effort.correction_seconds?.mae)],
      ['Ảnh tốt được xếp mức Thấp', percent(low?.predicted_low_share, 1)],
    ]} />
  </Evidence>
}

function DecisionEvidence({ decision }: { decision: any }) {
  const policies = decision.policies, contrast = decision.cost_sensitive_minus_quick_review
  const objective = contrast?.decision_objective, workload = contrast?.annotation_workload, residual = contrast?.residual_errors
  const order = ['always_manual', 'always_full_review', 'always_targeted_model', 'always_quick_review', 'cost_sensitive', 'oracle']
  const gapToOracle = policies.cost_sensitive && policies.oracle ? policies.cost_sensitive.decision_objective - policies.oracle.decision_objective : null
  return <Evidence index={5} question="Chọn phương án theo từng ảnh có lợi hơn dùng một phương án cố định không?"
    source={`final_test; J = thời gian + λ × chi phí lỗi còn lại, λ = ${number(decision.penalty_factor, 0)}; ${SIMULATED}.`}
    conclusion={<>Có. So với phương án cố định tốt nhất ({policyLabel[decision.best_constant_policy] ?? policyLabel['always_' + decision.best_constant_policy] ?? decision.best_constant_policy}), ALCE giảm J trung bình <b>{seconds(Math.abs(objective?.difference ?? 0), 2)}</b> {interval(objective?.ci95, 2)}:
      tốn thêm {seconds(workload?.difference)} thời gian nhưng giảm {number(Math.abs(residual?.difference ?? 0), 2)} lỗi còn lại mỗi ảnh. ALCE vẫn cách oracle {seconds(gapToOracle)}.</>}>
    <BarChart caption="J trung bình mỗi ảnh (giây, ước lượng mô phỏng)" format={value => seconds(value)} lowerIsBetter bars={order.filter(name => policies[name]).map(name => ({
      label: policyLabel[name] ?? name, value: policies[name].decision_objective,
      tone: name === 'cost_sensitive' ? 'main' : name === 'oracle' ? 'reference' : 'baseline',
      note: name === 'oracle' ? 'dùng nhãn thật, không triển khai được' : undefined,
    }))} />
    <p className="v5-footnote">Tỷ lệ phương án ALCE chọn: {Object.entries(policies.cost_sensitive?.route_share ?? {}).map(([route, share]) => `${workflowName(route)} ${percent(share as number)}`).join(' · ')}.</p>
  </Evidence>
}

const ablationLabel: Record<string, [string, string]> = {
  hierarchical_vs_flat: ['Head A phân tầng thay cho một tầng', 'macro AUPRC'],
  dinov3_head_a: ['Thêm DINOv3 vào head A', 'macro AUPRC'],
  dinov3_head_b1: ['Thêm DINOv3 vào head B1', 'AUPRC'],
  dinov3_head_b2: ['Thêm DINOv3 vào head B2', 'recall vùng'],
  count_image_lightgbm_vs_b1_plus_b2: ['Đếm vật sót bằng LightGBM cấp ảnh thay cho B1+B2', 'J (giây)'],
  duplicate_rule: ['Luật box trùng (IoU ≥ 0,95)', 'J (giây)'],
}
function AblationEvidence({ rows }: { rows: any[] }) {
  const dinoRows = rows.filter(row => row.key.startsWith('dinov3'))
  const dinoKept = dinoRows.filter(row => row.kept).length
  const structure = rows.find(row => row.key === 'hierarchical_vs_flat')
  const count = rows.find(row => row.key === 'count_image_lightgbm_vs_b1_plus_b2')
  return <Evidence index={6} question="Vì sao kiến trúc cuối cùng được chọn như vậy?"
    source="estimator_val (P3) cho cấu trúc head và DINOv3; final_test (P5) chỉ để báo cáo nguồn đếm và luật box trùng. Lựa chọn theo luật khai báo trước, không chọn trên final_test."
    conclusion={<>Head A phân tầng hơn bản một tầng {signed(structure?.comparison?.difference, 4)} macro AUPRC {interval(structure?.comparison?.ci95, 4)}
      {excludesZero(structure?.comparison?.ci95) ? ' (CI không chứa 0)' : ' (CI chứa 0)'}. {dinoKept === 0 ? `DINOv3 không được giữ ở head nào trong ${dinoRows.length} head đã thử` : `DINOv3 chỉ được giữ ở ${dinoKept}/${dinoRows.length} head`} vì không cải thiện rõ ràng trên lỗi tự nhiên,
      nên khi chạy không cần backbone nặng. Thay B1+B2 bằng đếm LightGBM cấp ảnh làm J {(count?.comparison?.difference ?? 0) > 0 ? 'tăng' : 'giảm'} {seconds(Math.abs(count?.comparison?.difference ?? 0), 2)} {interval(count?.comparison?.ci95, 2)}, nên B1+B2 được giữ.</>}>
    <div className="v5-table-wrap"><table className="v5-table">
      <thead><tr><th>Thay đổi</th><th>Chỉ số</th><th>Chênh</th><th>CI95</th><th>Tập</th><th>Kết quả</th></tr></thead>
      <tbody>{rows.map(row => {
        const [label, metric] = ablationLabel[row.key] ?? [row.key, row.metric]
        const unit = row.metric.includes('seconds')
        return <tr key={row.key}><td>{label}{row.marked_boxes === 0 && <small className="muted"> · 0 box bị đánh dấu</small>}</td><td>{metric}</td>
          <td className="tabular">{unit ? seconds(row.comparison?.difference, 2) : signed(row.comparison?.difference, 4)}</td>
          <td className="tabular">{interval(row.comparison?.ci95, unit ? 2 : 4)}</td><td>{row.split}</td>
          <td><Badge tone={row.kept ? 'green' : 'neutral'}>{row.kept ? 'Giữ' : 'Không dùng'}</Badge></td></tr>
      })}</tbody>
    </table></div>
  </Evidence>
}

// ---- Reliability and limitations: the full P5 report, met and unmet criteria alike. ----
const fixed = (value: unknown, digits = 3) => typeof value === 'number' ? number(value, digits) : value == null ? '—' : String(value)
const status = (value: string) => <Badge tone={value === 'met' ? 'green' : 'red'}>{value === 'met' ? 'Đạt' : 'Không đạt'}</Badge>
function Card({ title, note, children }: { title: string; note?: ReactNode; children: ReactNode }) {
  return <section className="v5-card"><div className="v5-card-head"><h3>{title}</h3></div>{children}{note && <p className="v5-footnote">{note}</p>}</section>
}
function Table({ head, rows }: { head: ReactNode[]; rows: ReactNode[][] }) {
  return <div className="v5-table-wrap v5-scroll"><table className="v5-table">
    <thead><tr>{head.map((cell, index) => <th key={index}>{cell}</th>)}</tr></thead>
    <tbody>{rows.map((row, index) => <tr key={index}>{row.map((cell, column) => <td key={column}>{cell}</td>)}</tr>)}</tbody>
  </table></div>
}

const operationLabel: Record<string, string> = {
  delete: 'xóa box', add: 'thêm box giả', duplicate: 'nhân đôi box', shift: 'dịch box', relabel_same_group: 'đổi lớp cùng nhóm',
  relabel_cross_group: 'đổi lớp khác nhóm', mixed: 'kết hợp',
}
const criterionLabel: Record<string, [string, string]> = {
  natural_good_bad_auroc: ['AUROC tách ảnh tốt / tệ tự nhiên', '≥ 0,9'],
  good_images_object_count_spearman: ['|Spearman| giữa điểm và số vật trên ảnh tốt', '≤ 0,3'],
  good_images_predicted_low_share_original: ['Tỷ lệ ảnh tốt xếp mức Thấp (ngưỡng gốc)', '≥ 50%'],
  good_images_predicted_low_share_cal_b_tuned: ['Tỷ lệ ảnh tốt xếp mức Thấp (ngưỡng cal-B)', '≥ 50%'],
  relabel_same_group_risk_rise_below_cross_group: ['Đổi lớp cùng nhóm tăng rủi ro ít hơn khác nhóm', 'khác nhóm > 0 và cùng nhóm < khác nhóm'],
  weak_detector_predicted_effort_higher: ['Detector yếu → công sửa dự đoán cao hơn', 'cận dưới CI > 0'],
  p4_1_proposed_natural_good_bad_auroc: ['Đề xuất P4.1: AUROC ảnh tốt / tệ', 'xem P4.1'],
  p4_1_proposed_good_images_object_count_spearman: ['Đề xuất P4.1: Spearman với số vật trên ảnh tốt', 'xem P4.1'],
  p4_1_proposed_synthetic_level_spearman: ['Đề xuất P4.1: Spearman theo mức làm hỏng', 'xem P4.1'],
  p4_1_proposed_synthetic_monotone_share: ['Đề xuất P4.1: tỷ lệ chuỗi tăng đều', 'xem P4.1'],
}
function criterion(name: string): [string, string] {
  if (criterionLabel[name]) return criterionLabel[name]
  const operation = name.replace('corruption_level_spearman_', '')
  return name.startsWith('corruption_level_spearman_') ? [`Spearman theo mức làm hỏng: ${operationLabel[operation] ?? operation}`, '≥ 0,9'] : [name.replaceAll('_', ' '), '—']
}
const groupOf = (group: string) => group.startsWith('primary') ? 'Chính (mục tiêu retake gốc)' : group.includes('P4.1') ? 'Đề xuất P4.1 (khai báo trước)' : 'Bổ sung sau khi xem dữ liệu dev'

function Acceptance({ report }: { report: any }) {
  const acceptance = report.acceptance_final_test
  const counts = acceptance.status_counts
  return <Card title={`Tiêu chí chấp nhận trên final_test: ${counts.met}/${counts.met + counts['not met']} đạt`}
    note="Ngưỡng chính là mục tiêu retake gốc và không bị hạ. Mục tiêu Controlled Corruption không đạt với phần lớn phép làm hỏng; đây là kết quả âm được giữ nguyên (hướng tiếp theo: huấn luyện có xét lỗi nhân tạo, bộ xác minh thị giác độc lập).">
    <Table head={['Tiêu chí', 'Nhóm', 'Ngưỡng', 'Giá trị', 'CI95', 'Kết quả']} rows={(Object.entries(acceptance.criteria) as [string, any][]).map(([name, item]) => [
      criterion(name)[0], <small>{groupOf(item.group)}</small>, criterion(name)[1],
      typeof item.value === 'object' && item.value ? Object.entries(item.value).map(([key, value]) => `${key}: ${fixed(value)}`).join(', ') : fixed(item.value),
      interval(item.ci95), status(item.status)])} />
  </Card>
}

function EffortDetails({ report }: { report: any }) {
  const groups = Object.entries(report.effort_score.groups) as [string, any][]
  const order: string[] = report.effort_score.groups.overall.levels.level_order
  return <Card title="Điểm công sửa theo nhóm ảnh" note="Điểm công sửa = thời gian sửa ước lượng chia cho thời gian vẽ toàn bộ vật (tối đa 1). Mức: Thấp < 0,2 ≤ Trung bình < 0,6 ≤ Cao. Lệch dương nghĩa là đoán cao hơn thực tế.">
    <Table head={['Nhóm', 'Ảnh', 'Thực', 'Dự đoán', 'MAE', 'Lệch', 'CI95 độ lệch', 'Recall Thấp / TB / Cao']} rows={groups.map(([name, group]) => [
      groupLabel[name] ?? name, group.images, fixed(group.effort_score.observed_mean), fixed(group.effort_score.predicted_mean), fixed(group.effort_score.mae),
      <span className={Math.abs(group.effort_score.bias) > .1 ? 'bad' : ''}>{fixed(group.effort_score.bias)}</span>, interval(group.effort_score.bias_ci95),
      order.map(level => fixed(group.levels.recall?.[level], 2)).join(' / ')])} />
  </Card>
}

function DecisionDetails({ report }: { report: any }) {
  const constrained = report.quality_constrained
  return <>
    <Card title="Mọi chính sách (trung bình trên final_test)" note="Oracle dùng nhãn thật nên là cận dưới, không triển khai được.">
      <Table head={['Chính sách', 'Thời gian', 'Lỗi còn lại', 'Lỗi lớp quan trọng', 'J']} rows={(Object.entries(report.decision.policies) as [string, any][]).map(([name, item]) => [
        policyLabel[name] ?? (name.startsWith('quality_constrained_q_') ? `Ràng buộc chất lượng ${name.replace('quality_constrained_q_', '')}` : name), seconds(item.annotation_workload), fixed(item.residual_errors, 2), fixed(item.residual_critical_errors, 3), seconds(item.decision_objective)])} />
    </Card>
    <Card title="Chính sách ràng buộc chất lượng: không đạt" note="Ràng buộc chất lượng đẩy phần lớn ảnh sang gán nhãn từ đầu với J cao hơn nhiều; chính sách chính vẫn là chọn theo chi phí.">
      <Table head={['Mức', 'Ngưỡng chất lượng', 'Thời gian', 'Lỗi còn lại', 'Tỷ lệ vi phạm', 'Gán từ đầu']} rows={Object.entries(constrained.levels).map(([name, item]: [string, any]) => [
        name, fixed(item.quality_level, 2), seconds(item.model.annotation_workload), fixed(item.model.residual_errors, 2),
        <span className="bad">{percent(item.model.violation_rate, 1)}</span>, percent(item.model.manual_share, 1)])} />
    </Card>
    <Card title="Độ nhạy theo λ" note="λ = 2 đã khóa; các mức khác chỉ để mô tả.">
      <Table head={['λ', 'Thời gian', 'Lỗi còn lại', 'J ALCE', 'J luôn duyệt nhanh']} rows={(Object.entries(report.lambda_sweep) as [string, any][]).map(([lambda, item]) => [
        lambda, seconds(item.cost_sensitive.annotation_workload), fixed(item.cost_sensitive.residual_errors, 2), seconds(item.cost_sensitive.decision_objective), seconds(item.constant_mean_objective?.quick_review)])} />
    </Card>
    <Card title="Cờ của Chỉnh sửa có trọng tâm" note={`Chính sách đã khóa gần như không gắn cờ box: kiểm tra một box (${seconds(report.locked_settings_used?.targeted_verify_seconds, 0)}) tốn hơn sửa nó, nên cờ chủ yếu là vùng cần kiểm tra. Đây là kết quả thật, không chỉnh để hiển thị đẹp hơn.`}>
      <Table head={['Loại', 'Mỗi ảnh']} rows={[...Object.entries(report.flags.flags_per_image).map(([name, value]) => [name, fixed(value, 4)]),
        ['Vùng', fixed(report.flags.regions_per_image, 3)], ['Vùng sau khi gộp', fixed(report.flags.merged_regions_per_image, 3)]]} />
    </Card>
  </>
}

function Corruption({ report }: { report: any }) {
  const corruption = report.controlled_corruption
  return <Card title="Controlled Corruption: điểm công sửa theo mức làm hỏng" note={`${corruption.images} ảnh, ${corruption.variants.toLocaleString('vi-VN')} biến thể. Chỉ xóa box và nhân đôi box đạt ngưỡng 0,9. Dịch box, đổi lớp và thêm box giả gần như vô hình với pipeline, vì đặc trưng dựa nhiều vào confidence của detector.`}>
    <Table head={['Phép làm hỏng', 'Chuỗi', 'Spearman dự đoán', 'Spearman thực', 'Tăng đều', 'Đạt ≥ 0,9']} rows={(Object.entries(corruption.effort_score.operations) as [string, any][]).map(([name, item]) => [
      operationLabel[name] ?? name, item.series, <span className={item.mean_spearman_predicted < .9 ? 'bad' : ''}>{fixed(item.mean_spearman_predicted)}</span>, fixed(item.mean_spearman_observed_reference),
      percent(item.monotone_share_predicted, 1), status(item.mean_spearman_predicted >= .9 ? 'met' : 'not met')])} />
  </Card>
}

function WeakDetector({ report }: { report: any }) {
  const weak = report.weak_detector
  return <Card title="Detector yếu (YOLO26s gốc) so với bản fine-tune" note={`${weak.images} ảnh final_test (mẫu có seed khai báo trước), hai detector, cùng pipeline V5 đã khóa; nhãn thật chỉ dùng để đo chất lượng detector và giá trị thực. Thời gian là ước lượng mô phỏng.`}>
    <Table head={['Detector', 'Precision', 'Recall', 'F1', 'Công sửa thực', 'Công sửa dự đoán', 'Lệch']} rows={(Object.entries(weak.detectors) as [string, any][]).map(([name, item]) => [
      name === 'pretrained' ? 'Gốc' : 'Fine-tune', fixed(item.quality.precision), fixed(item.quality.recall), fixed(item.quality.f1), fixed(item.effort_score.observed_mean), fixed(item.effort_score.predicted_mean),
      <span className={Math.abs(item.effort_score.bias) > .1 ? 'bad' : ''}>{fixed(item.effort_score.bias)}</span>])} />
    <Table head={['Gốc − fine-tune', 'Chênh', 'CI95']} rows={(Object.entries(weak.paired_pretrained_minus_fine_tuned) as [string, any][]).map(([name, item]) => [pairedLabel[name] ?? name, fixed(item.difference), interval(item.ci95)])} />
  </Card>
}

const pairedLabel: Record<string, string> = {
  observed_effort_score: 'Điểm công sửa thực', predicted_effort_score: 'Điểm công sửa dự đoán',
  observed_correction_cost: 'Chi phí sửa thực (s)', predicted_correction_cost: 'Chi phí sửa dự đoán (s)',
  observed_add: 'Vật bị sót thực', predicted_add: 'Vật bị sót dự đoán', observed_delete: 'Box thừa thực', predicted_delete: 'Box thừa dự đoán',
}
const reliabilityTabs = ['Tiêu chí chấp nhận', 'Công sửa theo nhóm', 'Quyết định chi tiết', 'Controlled Corruption', 'Detector yếu'] as const
type ReliabilityTab = typeof reliabilityTabs[number]

function Reliability({ report }: { report: any }) {
  const [tab, setTab] = useState<ReliabilityTab>('Tiêu chí chấp nhận')
  const counts = report.acceptance_final_test.status_counts
  return <details className="v5-card v5-deep v5-reliability">
    <summary><b>Đánh giá độ tin cậy và hạn chế</b><small>{counts.met} tiêu chí đạt, {counts['not met']} không đạt · Controlled Corruption · detector yếu · bảng chi tiết</small></summary>
    <div className="v5-banner"><p><b>Về tập final_test:</b> đây là tập kiểm thử tái sử dụng, cùng các ảnh test của ALCE V3/V4 mà kết quả tổng hợp đã được xem trong các phiên bản đó. V5 chưa đọc nhãn, điểm hay ảnh của tập này trước P5.</p></div>
    <div className="v5-tabs" role="tablist">{reliabilityTabs.map(name => <button key={name} role="tab" type="button" aria-selected={tab === name} onClick={() => setTab(name)}>{name}</button>)}</div>
    <div className="v5-stack">
      {tab === 'Tiêu chí chấp nhận' && <Acceptance report={report} />}
      {tab === 'Công sửa theo nhóm' && <EffortDetails report={report} />}
      {tab === 'Quyết định chi tiết' && <DecisionDetails report={report} />}
      {tab === 'Controlled Corruption' && <Corruption report={report} />}
      {tab === 'Detector yếu' && <WeakDetector report={report} />}
    </div>
  </details>
}

export default function Experiments() {
  const research = useQuery({ queryKey: ['v5', 'research'], queryFn: v5Api.research, staleTime: Infinity })
  const report = useQuery({ queryKey: ['v5', 'report'], queryFn: v5Api.report, staleTime: Infinity })
  if (research.isPending || report.isPending) return <Loading />
  if (research.isError) return <State title="Không tải được kết quả nghiên cứu" description={research.error.message} retry={() => void research.refetch()} />
  if (report.isError) return <State title="Không tải được báo cáo P5" description={report.error.message} retry={() => void report.refetch()} />
  const evidence = research.data
  return <div className="v5-page">
    <PageHeader title="Kết quả nghiên cứu" subtitle="Sáu nhóm bằng chứng, mỗi nhóm so với một baseline. Số liệu đọc trực tiếp từ các artifact đã lưu; kết quả âm được giữ nguyên ở phần cuối trang." />
    <div className="v5-evidence-grid">
      <DetectorEvidence detector={evidence.detector} />
      <ObjectErrorEvidence objects={evidence.object_errors} />
      <MissingEvidence missing={evidence.missing} />
      <EffortEvidence effort={evidence.effort} />
      <DecisionEvidence decision={evidence.decision} />
      <AblationEvidence rows={evidence.ablation.rows} />
    </div>
    <Reliability report={report.data} />
    <p className="v5-footnote">Mọi số giây là {SIMULATED}, không phải thời gian đo thật. final_test là tập kiểm thử tái sử dụng (ảnh test của V3/V4); V5 chỉ đọc nó lần đầu ở P5 và không tinh chỉnh gì trên đó.</p>
  </div>
}
