# ALCE: Auto-Label Correction Estimator

ALCE ước lượng mức độ sai của nhãn AI (pre-label do detector sinh ra) trên từng ảnh và công sức
mô phỏng cần bỏ ra để sửa chúng. Từ đó, ALCE chọn cách xử lý cho từng ảnh: Duyệt nhanh
(Quick Review), Chỉnh sửa (Correction) hoặc Gán từ đầu (Manual Annotation). Mục tiêu là cả lô
ảnh đạt mức chất lượng nhãn đã chọn với công sức ước lượng thấp nhất. Hệ thống được xây dựng và
đánh giá trên nhãn object detection của BDD100K, và kết nối với CVAT để thực hiện công việc gán
nhãn.

## Mục lục

- [Giới thiệu](#giới-thiệu)
- [Tính năng chính](#tính-năng-chính)
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Phương pháp](#phương-pháp)
- [Kết quả nghiên cứu](#kết-quả-nghiên-cứu)
- [Giao diện sản phẩm](#giao-diện-sản-phẩm)
- [Yêu cầu hệ thống](#yêu-cầu-hệ-thống)
- [Cài đặt và chạy nhanh](#cài-đặt-và-chạy-nhanh)
- [Cách sử dụng](#cách-sử-dụng)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Giới hạn của nghiên cứu](#giới-hạn-của-nghiên-cứu)
- [Giấy phép và ghi nhận](#giấy-phép-và-ghi-nhận)

## Giới thiệu

Trong gán nhãn có AI hỗ trợ, detector đề xuất sẵn các box (pre-label) và người gán nhãn sửa lại.
Cách này thường nhanh hơn vẽ từng box, nhưng không phải lúc nào cũng vậy. Nhãn AI có thể bỏ sót
vật thể, có box thừa hoặc trùng, box lệch khung và sai lớp. Với ảnh có nhãn AI kém, kiểm tra và
sửa có thể tốn hơn cả gán từ đầu, còn duyệt qua loa thì để lại lỗi. Vì vậy, mặc định dùng nhãn AI
cho mọi ảnh là đánh đổi giữa chất lượng và công sức mà không ai kiểm soát.

ALCE xem đây là bài toán ra quyết định có ràng buộc chất lượng. Với mỗi ảnh, ALCE dự đoán (không
dùng nhãn chuẩn):

- nhãn AI nào có khả năng sai, và sai kiểu gì (thừa, trùng, lệch khung, sai lớp);
- vùng nào có khả năng còn vật thể bị sót;
- số thao tác sửa kỳ vọng và công sức mô phỏng tương ứng;
- công sức và lỗi còn lại của từng cách xử lý.

Sau đó ALCE chọn một cách xử lý cho mỗi ảnh, sao cho tỉ lệ lỗi có trọng số theo mức nghiêm trọng
(severity-weighted error rate) của cả lô không vượt quá mục tiêu (10%, 5% hoặc 2%), với tổng công
sức mô phỏng thấp nhất.

Đóng góp chính:

1. Bộ ước lượng lỗi cấp đối tượng cho nhãn AI: xác suất từng loại lỗi của mỗi box và IoU dự đoán.
2. Bộ ước lượng vật thể bị sót cấp vùng, kết hợp các ứng viên độ tin cậy thấp của detector với
   heatmap vật thể bị sót.
3. Mô hình công sức chuyển lỗi dự đoán thành số thao tác sửa kỳ vọng và chi phí sửa mô phỏng.
4. Quy trình ra quyết định có ràng buộc chất lượng (v5-qc): chọn cách xử lý cho từng ảnh để đạt
   mục tiêu lỗi ở cấp tập dữ liệu, được hiệu chỉnh trên một split riêng.
5. Ứng dụng web chạy cục bộ và tích hợp CVAT, áp dụng pipeline đã khóa cho các lô ảnh mới.

## Tính năng chính

| Tính năng | Mô tả |
| --- | --- |
| Nhãn AI | Chạy detector YOLO26s fine-tune trên BDD100K; box có độ tin cậy từ 0.25 trở lên được dùng làm nhãn AI. |
| Ước lượng lỗi cấp đối tượng | Chấm điểm từng box cho các lỗi thừa, trùng, lệch khung, lệch khung nặng, sai lớp, kèm IoU dự đoán. |
| Ước lượng vật thể bị sót cấp vùng | Chấm điểm ứng viên độ tin cậy thấp và heatmap 45 x 80, rồi đề xuất các vùng cần xem. |
| Ước lượng công sức | Chuyển lỗi dự đoán thành thao tác kỳ vọng, chi phí sửa mô phỏng và Effort Score (Thấp / Trung bình / Cao). |
| Quyết định có ràng buộc chất lượng | Chọn Duyệt nhanh, Chỉnh sửa hoặc Gán từ đầu cho từng ảnh theo mục tiêu 10%, 5% hoặc 2% của lô. |
| Phân tích một ảnh | Tải lên một ảnh và xem box, vùng nghi thiếu, lỗi dự kiến và cách xử lý được đề xuất. |
| Phân tích theo lô | Phân tích tối đa 10 ảnh mỗi lô (giới hạn demo, `batches.maximum_images` trong `configs/v5/product.yaml`), kèm tổng kết và so sánh. |
| Trực quan hóa tương tác | Trình xem ảnh phóng to được, lớp phủ box và vùng; tùy chọn đối chiếu với nhãn chuẩn cho ảnh BDD100K. |
| So sánh nhãn AI và gán từ đầu | Hiển thị công sức mô phỏng và lỗi còn lại khi dùng nhãn AI so với gán từ đầu. |
| Quản lý task gán nhãn | Tạo một task CVAT cho mỗi nhóm quyết định, theo dõi trạng thái và tiến độ job. |
| Tích hợp CVAT | Mặc định chỉ đọc; chỉ tạo task và xuất nhãn trong project sandbox đã cấu hình. |
| Kết quả nghiên cứu | Hiển thị kết quả đánh giá đã khóa cho ba mục tiêu và các chỉ số của từng thành phần. |

## Kiến trúc hệ thống

### Pipeline suy luận

Mọi bước dưới đây chạy không cần nhãn chuẩn. Nhãn chuẩn chỉ dùng để huấn luyện mô hình offline và
để đánh giá.

```mermaid
flowchart LR
    IMG["Ảnh đầu vào"] --> DET["Detector YOLO26s<br/>fine-tune trên BDD100K"]
    DET -->|"nhãn AI, conf >= 0.25"| HA["Ước lượng lỗi cấp đối tượng<br/>Head A, LightGBM"]
    DET -->|"ứng viên, 0.05 đến 0.25"| HB1["Ước lượng ứng viên bị sót<br/>Head B1, LightGBM"]
    IMG --> HB2["Ước lượng vật bị sót cấp vùng<br/>Head B2, dilated CNN"]
    DET --> HB2
    HA --> AGG["Thao tác kỳ vọng<br/>thêm, xóa, chỉnh khung, đổi lớp"]
    HB1 --> AGG
    HB2 --> AGG
    AGG --> EFF["Ước lượng công sức<br/>chi phí mô phỏng, Effort Score"]
    EFF --> QC["Quyết định có ràng buộc chất lượng<br/>v5-qc, khóa theo mục tiêu"]
    QC --> QR["Duyệt nhanh"]
    QC --> CO["Chỉnh sửa"]
    QC --> MA["Gán từ đầu"]
```

### Ứng dụng

```mermaid
flowchart LR
    USER["Người gán nhãn hoặc trưởng nhóm"] --> FE["Frontend React<br/>Vite dev server, cổng 5173"]
    FE -->|"proxy /api"| API["Dịch vụ FastAPI<br/>alce v5-serve, cổng 8000"]
    API --> ENG["Pipeline suy luận đã khóa"]
    ENG --> ART[("Serving artifacts<br/>kiểm tra hash khi khởi động")]
    API --> RES[("Báo cáo nghiên cứu đã khóa")]
    API -->|"token giữ ở server"| CVAT["Server CVAT<br/>chỉ project sandbox"]
```

API chỉ lắng nghe trên `127.0.0.1` và kiểm tra SHA-256 của mọi file runtime liệt kê trong
`configs/v5/serving.yaml` trước khi khởi động. Thông tin đăng nhập CVAT được đọc từ `.env` trên
server và không bao giờ gửi xuống trình duyệt.

## Phương pháp

**Lỗi cấp đối tượng.** Head A là mô hình LightGBM phân cấp trên các đặc trưng thủ công của box (độ
tin cậy của detector, lớp, hình học, mức chồng lấn với các nhãn AI khác và với ứng viên độ tin cậy
thấp). Mô hình dự đoán xác suất mỗi nhãn AI cần xóa, là box trùng, cần chỉnh khung (nhẹ hoặc nặng)
hoặc cần đổi lớp, kèm IoU kỳ vọng. Các xác suất được hiệu chỉnh bằng isotonic trên split
calibration.

**Vật thể bị sót.** Head B1 chấm điểm các phát hiện có độ tin cậy từ 0.05 đến 0.25 như những vật
có thể bị sót. Head B2 dự đoán heatmap vật bị sót và số lượng trên lưới 45 x 80. Hai nguồn được gộp
thành danh sách vùng cần xem, sắp theo mức ưu tiên.

**Công sức.** Các dự đoán được cộng thành số thao tác kỳ vọng: vật cần thêm, box cần xóa, chỉnh
khung và đổi lớp. Một cost profile mô phỏng đổi các thao tác này thành giây. Effort Score bằng chi
phí sửa kỳ vọng chia cho chi phí mô phỏng để vẽ lại số vật kỳ vọng từ đầu, giới hạn tối đa 1. Chỉ
số này đo mức hỏng của nhãn AI so với vẽ lại; nó không phải tỉ lệ thời gian gán nhãn.

**Quyết định (v5-qc).** Với mỗi ảnh, engine đánh giá một menu cố định các cách xử lý: duyệt đều
với nhiều mức thời gian tìm vật sót và kiểm tra box, duyệt có hướng dẫn theo các vùng nghi thiếu
hàng đầu, và gán từ đầu. Với mỗi cách, engine dự đoán khối lượng công việc mô phỏng W và lỗi còn lại
có trọng số R. Mỗi ảnh nhận cách xử lý có W + mu x R nhỏ nhất, trong đó mu là hệ số được khóa cho
từng mục tiêu trên split calibration (dùng giá trị thận trọng để mục tiêu đạt với biên an toàn).
Các cách xử lý được nhóm lại cho người gán nhãn như sau:

| Quyết định | Ý nghĩa |
| --- | --- |
| Duyệt nhanh (Quick Review) | Giữ nhãn AI, duyệt nhẹ: tìm nhanh vật bị sót và kiểm tra ngắn từng box. |
| Chỉnh sửa (Correction) | Giữ nhãn AI, duyệt kỹ hơn, có thể theo các vùng nghi thiếu được đề xuất. |
| Gán từ đầu (Manual Annotation) | Bỏ nhãn AI và gán nhãn ảnh từ đầu. |

Mục tiêu chất lượng là trung bình trên cả tập dữ liệu. Từng ảnh riêng lẻ có thể cao hơn hoặc thấp
hơn mục tiêu.

Tài liệu chi tiết về protocol và kết quả:

- [docs/P5_PROTOCOL.md](docs/P5_PROTOCOL.md): protocol đánh giá đã khóa.
- [docs/P5_RESULTS.md](docs/P5_RESULTS.md): kết quả các thành phần trên tập final test.
- [docs/V5_RESEARCH_FREEZE.md](docs/V5_RESEARCH_FREEZE.md): kết quả v5-qc cuối cùng và trạng thái
  đóng băng.
- [docs/V5_REVIEW_FINDINGS.md](docs/V5_REVIEW_FINDINGS.md): đánh giá độc lập (exploratory).
- [docs/P6_REPRODUCE.md](docs/P6_REPRODUCE.md): serving artifacts, kiểm tra parity và chi tiết
  CVAT (tiếng Anh; phần frontend mô tả giao diện cũ).

## Kết quả nghiên cứu

Mọi số giây dưới đây là **công sức gán nhãn mô phỏng**, tính bằng cost model áp lên các thao tác
sửa xác định từ nhãn chuẩn. Đây không phải thời gian gán nhãn đo trên người thật. Chất lượng là tỉ
lệ lỗi còn lại có trọng số, gộp trên toàn tập: tổng lỗi còn lại có trọng số chia cho tổng vật thể
trong nhãn chuẩn có trọng số.

### Quyết định có ràng buộc chất lượng (v5-qc)

Đánh giá một lần trên tập final test của BDD100K (10.000 ảnh). Nhãn AI chưa duyệt có tỉ lệ lỗi có
trọng số 38.8%. Mỗi ô ghi số giây mô phỏng trung bình mỗi ảnh và tỉ lệ lỗi còn lại.

| Mục tiêu | ALCE (v5-qc) | Một phương án cho mọi ảnh | Gán từ đầu toàn bộ | Oracle (dùng nhãn chuẩn) |
| --- | --- | --- | --- | --- |
| 10% | **101.0 s**, 9.71% | 114.1 s, 9.73% | 209.4 s, 9.62% | 89.8 s, 9.40% |
| 5% (chính) | **169.8 s**, 4.53% | 183.2 s, 4.84% | 271.2 s, 1.98% | 138.7 s, 4.63% |
| 2% | **237.7 s**, 1.85% | 286.6 s, 1.75% | 304.0 s, 0.69% | 195.0 s, 1.93% |

- ALCE đạt cả ba mục tiêu. Hai baseline "một phương án cho mọi ảnh" và "gán từ đầu toàn bộ" được
  chọn trên cùng split calibration. Oracle chọn phương án tốt nhất cho từng ảnh nhờ biết nhãn chuẩn;
  đây là cận tham chiếu, không phải phương pháp dùng được trong thực tế.
- Chênh lệch theo cặp so với "một phương án cho mọi ảnh", giây mỗi ảnh, kèm CI 95%:
  -13.0 [-13.6, -12.5] ở 10%, -13.4 [-14.5, -12.4] ở 5%, -48.9 [-50.1, -47.7] ở 2%.
  Ở mục tiêu 2%, phương án cố định có lỗi còn lại thấp hơn một chút (1.75% so với 1.85%).
- Gán từ đầu toàn bộ tốn công hơn nhưng cũng cho lỗi thấp hơn ở mọi mục tiêu, vì vậy chênh lệch
  công sức với nó không phải là tiết kiệm ở cùng chất lượng.
- ALCE thu được 53.8%, 30.2% và 53.4% phần tiết kiệm tối đa mà oracle đạt được so với phương án cố
  định, lần lượt ở 10%, 5% và 2%.
- Phân bố quyết định ở mục tiêu 5%: Chỉnh sửa 90.8%, Gán từ đầu 9.2%, Duyệt nhanh 0.1% số ảnh.

### Các thành phần

| Thành phần | Chỉ số | Kết quả | Split |
| --- | --- | --- | --- |
| Detector YOLO26s | Recall / precision / F1, fine-tune so với pretrained COCO | 0.697 / 0.886 / 0.780 so với 0.368 / 0.849 / 0.513 | mẫu 500 ảnh final test |
| Lỗi cấp đối tượng (Head A) | Macro AUPRC, LightGBM so với độ tin cậy detector | 0.271 so với 0.119 | estimator validation |
| Vật thể bị sót | Recall vật bị sót trong ngân sách 10% diện tích ảnh | 0.816 (chỉ ứng viên 0.692, chỉ heatmap 0.466) | final test |
| Effort Score | MAE / Spearman so với công sức mô phỏng từ nhãn chuẩn | 0.091 / 0.625 | final test, 10.000 ảnh |
| Nhãn AI tốt và xấu | AUROC của Effort Score | 0.969 [0.959, 0.978] | final test |

## Giao diện sản phẩm

Trong các ảnh chụp màn hình dưới đây, ảnh BDD100K được cố ý ẩn (thay bằng khung trơn) vì điều kiện
phân phối lại của bộ dữ liệu chưa được xác minh. Box, vùng và các con số là output nguyên bản của
ứng dụng đang chạy, ở mục tiêu 5%.

**Phân tích theo lô.** Tỉ lệ lỗi trước và sau kế hoạch, tổng công sức mô phỏng, phân bố quyết định,
và so sánh với dùng một phương án cho mọi ảnh và với gán từ đầu toàn bộ lô.

![Phân tích theo lô](docs/assets/batch-analysis.png)

**Phân tích một ảnh.** Nhãn AI và các vùng nên xem, phân loại lỗi dự kiến, Effort Score, và so sánh
dùng nhãn AI với gán từ đầu cho ảnh này.

![Phân tích một ảnh](docs/assets/image-analysis.png)

**Công việc gán nhãn.** Các task CVAT do ALCE tạo, nhóm theo lô và quyết định, trạng thái đọc trực
tiếp từ CVAT.

![Công việc gán nhãn](docs/assets/annotation-tasks.png)

**Tổng quan nghiên cứu.** Kết quả cuối đã khóa cho ba mục tiêu, phân bố quyết định và so sánh với
các baseline.

![Tổng quan nghiên cứu](docs/assets/research-overview.png)

## Yêu cầu hệ thống

| Yêu cầu | Ghi chú |
| --- | --- |
| Python 3.11 trở lên | CI kiểm thử trên 3.11 và 3.13. |
| pip | Cài package bằng `pip install -e`. |
| Node.js 18, 20 hoặc 22+ và npm | Cho frontend React (Vite 6). |
| CPU | Đủ để chạy. API mặc định dùng CPU, cho kết quả tất định. |
| GPU NVIDIA có CUDA | Không bắt buộc, `--device cuda`. Chỉ cần khi huấn luyện hoặc trích xuất đặc trưng quy mô lớn. |
| Serving artifacts | Model weights và báo cáo đã khóa; xem [Model weights và artifacts](#model-weights-và-artifacts). |
| Server CVAT 2.74 | Không bắt buộc, chỉ cần cho task gán nhãn. Client được ghim ở `cvat-sdk==2.74.1`. |
| BDD100K | Không cần để suy luận trên ảnh bạn tự tải lên; cần cho các lô mẫu có sẵn, chế độ đối chiếu nhãn chuẩn và huấn luyện lại. |

## Cài đặt và chạy nhanh

### Các bước bắt buộc

1. Lấy bản sao của repository (hiện chưa có remote công khai) và mở terminal ở thư mục gốc.

2. Tạo môi trường Python và cài backend với các extra `vision` và `api`. Nếu không muốn dùng wheel
   mặc định, hãy cài trước bản PyTorch phù hợp với máy (CPU hoặc CUDA).

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -e ".[vision,api]"
   ```

3. Cài dependency cho frontend.

   ```bash
   cd frontend
   npm ci
   cd ..
   ```

4. Tạo file môi trường. File có thể để trống nếu chỉ suy luận cục bộ, không dùng CVAT.

   ```bash
   cp .env.example .env
   ```

5. Đặt serving artifacts vào `models/` và `experiments/` (xem mục bên dưới).

6. Khởi động backend. Backend kiểm tra hash của artifacts và lắng nghe tại
   `http://127.0.0.1:8000`.

   ```bash
   alce v5-serve --device cpu
   ```

7. Ở terminal thứ hai, khởi động frontend rồi mở `http://localhost:5173`.

   ```bash
   cd frontend
   npm run dev
   ```

Khi đã có serving artifacts, suy luận không cần huấn luyện lại và không cần tải toàn bộ BDD100K.
Ảnh tải lên được phân tích trực tiếp; mô hình được huấn luyện trên khung hình 1280 x 720, ảnh kích
thước khác vẫn được xử lý nhưng kèm ghi chú.

### Model weights và artifacts

Model weights, báo cáo đã khóa và dữ liệu **không nằm trong Git**, và hiện **chưa có nguồn tải
công khai** (chưa có release asset hay cloud bucket). Để chạy ứng dụng, hiện cần nhận bản sao
artifacts từ nhóm dự án. API sẽ từ chối khởi động nếu một file đã hash bị thiếu hoặc khác. Các
đường dẫn tính từ thư mục gốc của repository và có thể đổi bằng `ALCE_ROOT` hoặc `ALCE_PATH_<KEY>`
(xem `configs/paths.yaml`).

| Vị trí | File |
| --- | --- |
| `models/detector/yolo26s_bdd/weights/` | `best.pt` |
| `models/v5/heads/` | `object_error_head_handcrafted.joblib`, `candidate_head_handcrafted.joblib`, `region_head_without_dinov3.pt` |
| `models/v5/p4/` | `count_baseline_lightgbm.joblib` |
| `models/v5/final/` | `final_protocol.json`, `locked_protocol.json`, `retake_acceptance_protocol.json`, `severity_priors.json`, `severity_relabel_confusion.json` |
| `models/v5/qc/` | `qc_protocol.json` (quyết định v5-qc) |
| `models/v5/serving/` | `manifest.json` (manifest hash) |
| `experiments/v5/p1/` | `diagnostics.json` |
| `experiments/v5/p5/` | báo cáo đánh giá cuối, bảng theo ảnh, theo box và theo vùng, demo cases |
| `experiments/v5/qc_final/`, `experiments/v5/qc/`, `experiments/v5/p2/`, `experiments/v5/p3/`, `experiments/v5/review/` | báo cáo hiển thị trên trang nghiên cứu |

Các lô mẫu có sẵn và chế độ đối chiếu nhãn chuẩn còn cần ảnh và nhãn validation của BDD100K tại
các đường dẫn trong `configs/paths.yaml`, cùng manifest đã chuẩn bị và prediction đã cache trong
`data/`.

### Tùy chọn: CVAT

1. Chạy một server CVAT 2.74 và tạo một project sandbox riêng. Không trỏ ALCE vào project đang
   chứa công việc thật.
2. Đặt `v5.sandbox_project_id` và `sandbox_project_name` trong `configs/cvat.yaml` thành project
   sandbox của bạn. Mọi thao tác ghi đều kiểm tra cả hai, và tên project phải kết thúc bằng
   `SIMULATED`.
3. Cài client và điền `.env` với `ALCE_CVAT_URL` cùng `ALCE_CVAT_ACCESS_TOKEN`, hoặc
   `ALCE_CVAT_USERNAME` và `ALCE_CVAT_PASSWORD`.

   ```bash
   pip install -e ".[cvat]"
   alce v5-cvat-check                    # kiểm tra kết nối và project, chỉ đọc
   alce v5-cvat-sandbox-schema           # chạy thử: liệt kê các label ALCE sẽ thêm
   alce v5-cvat-sandbox-schema --apply   # thêm các label đó vào project sandbox
   ```

4. Chỉ bật quyền ghi khi cần tạo task hoặc xuất nhãn.

   ```bash
   alce v5-serve --device cpu --cvat-write
   ```

### Kiểm tra khi phát triển

```bash
pip install -e ".[dev]"
ruff format .
ruff check .
pytest -m "not slow"
cd frontend && npm run build
```

## Cách sử dụng

1. Mở **Lô ảnh**, tải lên tối đa 10 ảnh hoặc mở một lô mẫu.
2. Chọn mục tiêu chất lượng: 10%, 5% hoặc 2%.
3. Xem kết quả của lô: lỗi dự đoán trước và sau, tổng công sức mô phỏng, quyết định cho từng ảnh và
   so sánh với các cách xử lý đơn giản hơn.
4. Mở một ảnh trong **Phân tích** để xem box đáng ngờ, vùng nên xem, phân loại lỗi, Effort Score và
   so sánh dùng nhãn AI với gán từ đầu.
5. Khi đã bật quyền ghi CVAT, gửi lô sang CVAT: mỗi nhóm quyết định một task, task duyệt kèm nhãn
   AI, task gán từ đầu để trống. Xuất nhãn cuối khi công việc hoàn tất.
6. Theo dõi tiến độ trong **Công việc**.
7. Xem kết quả đánh giá đã khóa trong **Nghiên cứu**.

## Cấu trúc dự án

```text
.
├── configs/                 cấu hình YAML (đường dẫn, dữ liệu, detector, chi phí, CVAT)
│   └── v5/                  cấu hình V5 đã khóa: heads, aggregation, mục tiêu, severity, serving
├── docs/                    protocol, kết quả và ghi chú tái lập
│   └── assets/              ảnh chụp màn hình cho README
├── frontend/                ứng dụng web React + Vite
│   └── src/studio/          khung giao diện, trình xem ảnh, các trang, API client
├── kaggle/                  notebook mỏng cho huấn luyện detector và trích xuất đặc trưng
├── src/alce/
│   ├── data/                manifest BDD100K, chia split, đọc nhãn
│   ├── detectors/           huấn luyện, đánh giá và suy luận YOLO26s
│   ├── matching/            ghép prediction với nhãn chuẩn (sinh giám sát offline)
│   ├── features/            đặc trưng box và ảnh
│   ├── object_errors/       các head lỗi, aggregation, công sức, engine quyết định v5-qc
│   ├── simulator/           cost model mô phỏng công sức gán nhãn
│   ├── estimators/          hiệu chỉnh xác suất
│   ├── annotation/          CVAT adapter, tạo task và xuất nhãn
│   ├── service/             ứng dụng FastAPI và endpoint nghiên cứu
│   └── pipeline.py          giao diện dòng lệnh `alce`
├── tests/                   unit test và integration test, fixture BDD100K nhỏ
├── pyproject.toml
└── LICENSE
```

## Giới hạn của nghiên cứu

- **Công sức mô phỏng.** Mọi giá trị công sức đến từ cost model áp lên các thao tác sửa xác định
  từ nhãn chuẩn. Không có số đo thời gian gán nhãn của người thật, nên số giây là đại lượng thay
  thế (proxy), không phải thời gian tiết kiệm được trong thực tế.
- **Mục tiêu ở cấp tập dữ liệu.** Mục tiêu chất lượng được hiệu chỉnh cho trung bình của cả lô.
  Từng ảnh có thể vượt mục tiêu (ở mục tiêu 5%, phân vị 90 của lỗi theo ảnh khoảng 10%), và lô nhỏ
  có thể cao hơn hoặc thấp hơn mục tiêu.
- **Holdout dùng lại.** Tập final test đã được dùng cho các lần đánh giá trước khi phương pháp
  v5-qc được thiết kế. Kết quả là một lần chạy đã khóa, không phải kiểm định hoàn toàn độc lập.
- **Một bộ dữ liệu.** Mọi mô hình và kết quả chỉ áp dụng cho cảnh lái xe và các lớp của BDD100K.
  Hiệu năng trên miền dữ liệu, camera hoặc bộ nhãn khác chưa được kiểm chứng.
- **Nhãn chuẩn có nhiễu.** Nhãn chuẩn cũng có lỗi, ảnh hưởng đến cả dữ liệu huấn luyện và đánh
  giá.
- **Hiệu chỉnh Effort Score.** Chỉ số phân biệt ảnh tốt và xấu tốt, nhưng thiên về thận trọng: ít
  ảnh tốt được xếp mức Thấp.

## Giấy phép và ghi nhận

Mã nguồn ALCE được phát hành theo [GNU Affero General Public License v3.0](LICENSE), theo giấy
phép của thư viện Ultralytics mà dự án sử dụng. Giấy phép này chỉ áp dụng cho mã nguồn trong
repository. Nó không cấp bất kỳ quyền nào đối với bộ dữ liệu BDD100K, ảnh tạo ra từ bộ dữ liệu đó,
hay model weights; các thành phần này tuân theo điều khoản riêng.

ALCE sử dụng:

- [BDD100K](https://www.bdd100k.com/) (Yu et al., CVPR 2020) cho ảnh và nhãn. Việc sử dụng bộ dữ
  liệu tuân theo giấy phép riêng của nó.
- [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) (AGPL-3.0) cho detector.
- [LightGBM](https://github.com/microsoft/LightGBM), [scikit-learn](https://scikit-learn.org/),
  [PyTorch](https://pytorch.org/), NumPy, SciPy, pandas và PyArrow cho mô hình.
- [CVAT](https://github.com/cvat-ai/cvat) và `cvat-sdk` cho gán nhãn.
- [FastAPI](https://fastapi.tiangolo.com/), [React](https://react.dev/), [Vite](https://vite.dev/)
  và TanStack Query cho ứng dụng.
- Đặc trưng [DINOv3](https://github.com/facebookresearch/dinov3) chỉ được dùng trong các thí
  nghiệm ablation; pipeline serving không dùng DINOv3. DINOv3 được phân phối theo giấy phép riêng.
