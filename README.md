# ALCE · Auto-Label Correction Estimator

ALCE là ứng dụng hỗ trợ gán nhãn ảnh cho bài toán phát hiện vật thể. Hệ thống dùng YOLO26s được tinh chỉnh trên BDD100K để tạo nhãn AI, rồi ước lượng các lỗi như vật thể bị bỏ sót, khung thừa hoặc trùng, khung lệch và sai lớp.

Với mục tiêu lỗi còn lại có trọng số của cả lô (10%, 5% hoặc 2%), ALCE đề xuất **Duyệt nhanh**, **Chỉnh sửa** hoặc **Gán từ đầu** cho từng ảnh để giảm tổng công sức mô phỏng. Ứng dụng hỗ trợ phân tích một ảnh hoặc một lô tối đa 10 ảnh và có thể chuyển công việc gán nhãn sang CVAT.

Trên tập kiểm thử BDD100K gồm 10.000 ảnh, ALCE đạt cả ba mục tiêu. Ở mức 5%, lỗi còn lại là **4,53%** và công sức trung bình là **169,8 giây mô phỏng mỗi ảnh**. [Kết quả đánh giá V5](docs/V5_RESEARCH_FREEZE.md)

## Chạy cục bộ

**Yêu cầu:** Python 3.11+, Node.js 22+ và npm. CPU đủ để chạy.

1. Lấy gói mô hình và báo cáo V5 từ nhóm dự án, rồi đặt các tệp vào `models/` và `experiments/` theo đường dẫn cấu hình. Backend kiểm tra gói này khi khởi động. [Danh sách tệp](configs/v5/serving.yaml) · [Hướng dẫn tái lập](docs/P6_REPRODUCE.md)
2. Mở terminal tại thư mục gốc và chạy backend.

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   python -m pip install -e ".[vision,api]"
   alce v5-serve --device cpu
   ```

3. Mở terminal thứ hai tại thư mục gốc và chạy frontend.

   ```bash
   cd frontend
   npm ci
   npm run dev
   ```

Mở [http://localhost:5173](http://localhost:5173) để tải ảnh lên và xem kết quả. CVAT là tùy chọn. Để kết nối CVAT, sao chép `.env.example` thành `.env` và làm theo [hướng dẫn cấu hình CVAT](docs/P6_REPRODUCE.md).

## Ảnh sản phẩm

Ảnh nền BDD100K được ẩn trong các ảnh chụp giao diện. Khung nhãn, vùng nghi bỏ sót và số liệu là kết quả từ ứng dụng.

### Phân tích một ảnh

![Nhãn AI, lỗi dự đoán và đề xuất xử lý cho một ảnh](docs/assets/image-analysis.png)

### Kế hoạch xử lý theo lô

![Mục tiêu chất lượng, công sức mô phỏng và phân nhóm quyết định của cả lô](docs/assets/batch-analysis.png)

### Công việc gán nhãn

![Danh sách công việc và tiến độ gán nhãn trên CVAT](docs/assets/annotation-tasks.png)

### Kết quả nghiên cứu

![Kết quả đánh giá tại ba mục tiêu lỗi 10%, 5% và 2%](docs/assets/research-overview.png)

## Giấy phép

[GNU Affero General Public License v3.0](LICENSE)
