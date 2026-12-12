import { ArrowDown } from 'lucide-react'
import { Badge, PageHeader } from '../../components/ui'
import { useV5 } from '../workspace'

export default function Architecture() {
  const { health } = useV5()
  if (!health) return null
  const heads = health.selected_heads
  const stages = [
    { title: 'Ảnh + YOLO26 detector', body: `Pre-label (trên ngưỡng) và candidate (dưới ngưỡng). Detector ${health.detector_version}.`, tag: 'Input' },
    { title: 'Head A · lỗi từng pre-label', body: `p_DELETE, p_DUPLICATE|DELETE, p_RESIZE|KEEP, p_RELABEL|KEEP, IoU dự đoán. Đặc trưng: ${heads.object_error_head}. Duplicate Rule IoU ≥ 0,95.`, tag: 'Object' },
    { title: 'Head B1 · candidate bị sót', body: `p_missing cho từng detection dưới ngưỡng. Đặc trưng: ${heads.candidate_head}.`, tag: 'Missing' },
    { title: 'Head B2 · vùng bị sót', body: `Heatmap lưới ${health.region_grid[0]}×${health.region_grid[1]} → vùng ưu tiên và số vật kỳ vọng. Biến thể: ${heads.region_head} (không cần DINOv3 khi inference).`, tag: 'Missing' },
    { title: 'Hiệu chỉnh + aggregation', body: 'Isotonic trên cal-A. Đếm vật sót = B1 + B2. Ra số thao tác kỳ vọng (ADD/DEL/RSZ/RLB/DUP), Effort Score, PQS, Correction Cost.', tag: 'Image' },
    { title: 'Decision engine', body: `4 workflow (Quick Review, Targeted, Full Review, Manual) → 3 quyết định. Chọn J nhỏ nhất: workload + λ × residual cost, λ = ${health.penalty_factor_lambda}, cost profile ${health.cost_profile}.`, tag: 'Decision' },
    { title: 'CVAT sandbox', body: 'Task theo workflow: pre-label, box flags, vùng sót hoặc task trống. Export cuối bỏ metadata alce_*.', tag: 'Output' },
  ]
  return <div className="v5-page">
    <PageHeader title="Architecture" subtitle="Pipeline V5 đã khóa ở P5; trang này chỉ mô tả, không đổi gì." />
    <div className="v5-arch">
      {stages.map((stage, index) => <div key={stage.title}>
        <section className="v5-card v5-arch-step"><Badge tone="blue">{stage.tag}</Badge><div><h3>{stage.title}</h3><p>{stage.body}</p></div></section>
        {index < stages.length - 1 && <ArrowDown className="v5-arch-arrow" size={18} />}
      </div>)}
    </div>
    <section className="v5-card">
      <div className="v5-card-head"><h3>Nguyên tắc</h3></div>
      <ul className="v5-plain">
        <li>GT chỉ dùng để sinh nhãn huấn luyện offline và để đánh giá; không bao giờ là đặc trưng inference hay đầu vào routing.</li>
        <li>Serving dùng cùng engine với đánh giá offline; parity được kiểm và ghi trong experiments/v5/p6.</li>
        <li>Mọi artifact được kiểm SHA-256 khi khởi động ({health.verified_files} file). final_protocol {health.final_protocol_sha256.slice(0, 12)}…</li>
        <li>Mọi số giây là ước tính chi phí gán nhãn mô phỏng, không phải thời gian đo thật.</li>
      </ul>
    </section>
  </div>
}
