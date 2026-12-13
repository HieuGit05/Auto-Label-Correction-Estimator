import { ArrowDown } from 'lucide-react'
import { Badge, PageHeader } from '../../components/ui'
import { useV5 } from '../workspace'

export default function Architecture() {
  const { health } = useV5()
  if (!health) return null
  const stages = [
    { title: 'Ảnh và detector YOLO26s', body: `Tạo pre-label (box trên ngưỡng) và ứng viên (box dưới ngưỡng). Phiên bản detector ${health.detector_version}.`, tag: 'Đầu vào' },
    { title: 'Head A · lỗi của từng box AI (LightGBM)', body: 'Ước lượng xác suất box thừa, box trùng, cần chỉnh khung, sai lớp và độ khớp khung, từ đặc trưng hình học và ngữ cảnh. Thêm luật box trùng khi IoU ≥ 0,95.', tag: 'Box' },
    { title: 'Head B1 · ứng viên nghi bị sót (LightGBM)', body: 'Xác suất mỗi detection dưới ngưỡng là một vật thật bị bỏ sót.', tag: 'Vật bị sót' },
    { title: 'Head B2 · vùng cần kiểm tra', body: `Bản đồ nhiệt lưới ${health.region_grid[0]}×${health.region_grid[1]} → các vùng ưu tiên và số vật bị sót kỳ vọng ở những nơi không có detection nào. Không cần DINOv3 khi chạy.`, tag: 'Vật bị sót' },
    { title: 'Hiệu chỉnh và tổng hợp cấp ảnh', body: 'Hiệu chỉnh xác suất bằng isotonic trên cal-A. Số vật bị sót = B1 + B2. Tính số thao tác kỳ vọng (thêm, xóa, chỉnh khung, đổi lớp), điểm công sửa, điểm chất lượng nhãn và chi phí sửa.', tag: 'Ảnh' },
    { title: 'Chọn phương án xử lý', body: `So sánh 4 phương án (Duyệt nhanh, Chỉnh sửa có trọng tâm, Kiểm tra toàn bộ, Gán nhãn từ đầu) và chọn phương án có J nhỏ nhất: thời gian + λ × chi phí lỗi còn lại, λ = ${health.penalty_factor_lambda}, hồ sơ chi phí ${health.cost_profile}.`, tag: 'Quyết định' },
    { title: 'CVAT (project sandbox)', body: 'Tạo task theo phương án: nhãn AI, box được đánh dấu, vùng cần kiểm tra hoặc task trống. Nhãn xuất cuối cùng bỏ hết thông tin cảnh báo của ALCE.', tag: 'Đầu ra' },
  ]
  return <div className="v5-page">
    <PageHeader title="Kiến trúc hệ thống" subtitle="Pipeline V5 đã khóa ở P5; trang này chỉ mô tả, không thay đổi gì." />
    <div className="v5-arch">
      {stages.map((stage, index) => <div key={stage.title}>
        <section className="v5-card v5-arch-step"><Badge tone="blue">{stage.tag}</Badge><div><h3>{stage.title}</h3><p>{stage.body}</p></div></section>
        {index < stages.length - 1 && <ArrowDown className="v5-arch-arrow" size={18} />}
      </div>)}
    </div>
    <section className="v5-card">
      <div className="v5-card-head"><h3>Nguyên tắc</h3></div>
      <ul className="v5-plain">
        <li>Nhãn thật chỉ dùng để tạo dữ liệu huấn luyện và để đánh giá; không bao giờ là đầu vào khi dự đoán hay khi chọn phương án.</li>
        <li>Ứng dụng dùng cùng engine với đánh giá offline; sự trùng khớp đã được kiểm tra và lưu lại.</li>
        <li>Mọi file mô hình được kiểm tra SHA-256 khi khởi động ({health.verified_files} file). Protocol cuối {health.final_protocol_sha256.slice(0, 12)}…</li>
        <li>Mọi số giây là ước tính chi phí gán nhãn mô phỏng, không phải thời gian đo thật.</li>
      </ul>
    </section>
  </div>
}
