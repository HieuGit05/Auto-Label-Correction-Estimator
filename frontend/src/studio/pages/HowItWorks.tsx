import { Boxes, ChevronRight, Crosshair, Gauge, ListChecks, ScanSearch } from 'lucide-react'
import { useStudio } from '../context'
import { decisionHint, decisionName } from '../format'
import type { Decision } from '../types'
import { DecisionChip } from '../ui'

const STAGES = [
  { icon: ScanSearch, title: 'Gán nhãn tự động', text: 'YOLO26s vẽ box cho mọi vật.' },
  { icon: Crosshair, title: 'Tìm box sai', text: 'LightGBM ước lượng box nào thừa, lệch hoặc sai lớp.' },
  { icon: Boxes, title: 'Tìm vật bị sót', text: 'Ứng viên yếu và vùng ảnh có thể còn vật.' },
  { icon: Gauge, title: 'Ước lượng công sửa', text: 'Thời gian và lỗi còn lại của từng cách xử lý.' },
  { icon: ListChecks, title: 'Chọn cách xử lý', text: 'Cách rẻ nhất để cả lô đạt mục tiêu chất lượng.' },
]
const DECISIONS: Decision[] = ['quick_review', 'correction', 'manual_annotation']

export default function HowItWorks() {
  const { health } = useStudio()
  return <div className="st-page" style={{ maxWidth: 1100 }}>
    <h1 className="st-title" style={{ marginBottom: 24 }}>Cách ALCE hoạt động</h1>
    <div className="st-pipeline">{STAGES.map(({ icon: Icon, title, text }, index) => <div key={title} style={{ ['--delay' as string]: `${index * 60}ms` }}>
      <Icon size={22} aria-hidden="true" /><h3>{title}</h3><p>{text}</p>
    </div>)}</div>

    <section className="st-section" aria-labelledby="decisions"><h2 id="decisions">Ba quyết định</h2>
      <dl className="st-glossary">{DECISIONS.map(decision => <div key={decision} data-decision={decision}>
        <dt><DecisionChip decision={decision} size="sm" /></dt><dd style={{ marginTop: 8 }}>{decisionHint[decision]}</dd>
      </div>)}</dl>
    </section>

    <section className="st-section" aria-labelledby="rule"><h2 id="rule">Cách chọn</h2>
      <p style={{ maxWidth: 780, fontSize: 17 }}>Với mỗi ảnh, ALCE thử 513 cách xử lý ({decisionName.quick_review.toLowerCase()}, {decisionName.correction.toLowerCase()} với các mức kiểm khác nhau, {decisionName.manual_annotation.toLowerCase()}) và chọn cách có tổng <strong>thời gian + giá của lỗi còn lại</strong> nhỏ nhất. Giá của một lỗi được khóa trước, sao cho trung bình cả lô đạt mục tiêu chất lượng đã chọn.</p>
      <details className="st-details" style={{ marginTop: 20, maxWidth: 780 }}>
        <summary><ChevronRight size={17} /> Thuật ngữ</summary>
        <div><dl className="st-glossary">
          <div><dt>Lỗi còn lại</dt><dd>Lỗi chưa sửa sau khi xử lý, có trọng số theo mức nghiêm trọng, chia cho tổng vật trong lô.</dd></div>
          <div><dt>Thời gian mô phỏng</dt><dd>Tính từ đơn giá thao tác và luật phát hiện giả định; chưa đo với người thật.</dd></div>
          <div><dt>Vùng cần xem</dt><dd>Vùng ảnh có khả năng còn vật bị sót, được xếp theo số vật kỳ vọng.</dd></div>
          <div><dt>Mục tiêu theo lô</dt><dd>Bảo đảm trung bình cho cả lô ảnh, không cho từng ảnh.</dd></div>
        </dl></div>
      </details>
      {health && <details className="st-details" style={{ maxWidth: 780 }}>
        <summary><ChevronRight size={17} /> Hệ thống</summary>
        <div><dl className="st-glossary">
          <div><dt>Giao thức quyết định</dt><dd>{health.decision_protocol?.version} · mục tiêu chính {(health.decision_protocol?.primary_target ?? 0) * 100}%</dd></div>
          <div><dt>Detector</dt><dd>{health.detector_version} · {health.device}</dd></div>
          <div><dt>Tệp mô hình đã kiểm tra</dt><dd>{health.verified_files}</dd></div>
          <div><dt>Commit</dt><dd style={{ fontFamily: 'ui-monospace, monospace', fontSize: 13 }}>{health.manifest_git_commit.slice(0, 12)}</dd></div>
        </dl></div>
      </details>}
    </section>
  </div>
}
