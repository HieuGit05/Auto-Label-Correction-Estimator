# ALCE V5: protocol cuối (S5 Protocol Lock) và kế hoạch đánh giá P5

Trạng thái: **đã khóa trước final_test, chờ trưởng nhóm review lần cuối trước P5.** final_test chưa được đọc và chưa chạy inference.

## 1. Những gì đã khóa

### Kiến trúc

| Thành phần | Lựa chọn |
|---|---|
| Head A (lỗi từng box) | `object_error_head_handcrafted` |
| B1 (ứng viên vật bị sót) | `candidate_head_handcrafted` |
| B2 (vùng có vật bị sót) | `region_head_without_dinov3` |
| Nguồn đếm vật bị sót | B1 + B2 (LightGBM P2 giữ làm đối chứng) |
| Luật box | Duplicate Rule: cùng lớp, IoU ≥ 0,95; giữ box có confidence cao nhất. Luật thiết kế **sau** khi xem corruption dev; ablation đánh giá lại ở P5 |
| Hiệu chỉnh | isotonic trên cal-A; thiết lập kỹ thuật trên cal-B: vùng 12, glance 8 s, verify 8 s |
| Severity | trọng số theo **lớp được gán** (v5-severity-1). Cách tính theo lớp thật kỳ vọng không đạt tiêu chí giữ (mục 3). Severity chỉ áp vào rủi ro và chất lượng, không áp vào thời gian |
| Effort Score | min(1, CC / (10 · max(Ĝ, 1))) |
| Mức Effort (GT) | Low < 0,2 ≤ Medium < 0,6 ≤ High (không đổi) |
| Ngưỡng mức dự đoán | báo song song hai bộ: gốc 0,2 / 0,6 và bộ tune trên cal-B 0,2821 / 0,5882 (macro-F1) |
| Quyết định đầu ra | Quick Review / Correction (Targeted hoặc Full Review) / Manual Annotation; bên trong giữ 4 workflow |
| λ, cost profile | λ = 2; base_v1 (create 10, delete 1,5, resize 4, relabel 2,5 giây mô phỏng) |

**Không vào protocol, nhưng giữ nguyên artifact:**
- A+V (verifier DINOv3 làm đầu vào head A): không đạt tiêu chí relabel cùng nhóm / khác nhóm.
- Visual verifier: chỉ là đầu vào của A+V.
- Hurdle count: không đạt tiêu chí giữ.

### Artifact và provenance

- Protocol cuối: `models/v5/final/final_protocol.json`, kèm:
  - SHA-256 của 4 checkpoint đã khóa và của các model được giữ nhưng không dùng;
  - hash 16 file cấu hình;
  - ma trận nhầm lớp và severity priors (fit lại trên estimator_train, khớp hoàn toàn với bản P4.2).
- Code: commit `c34b208`, working tree của src/configs sạch khi chạy.
- Pipeline chấm điểm: `models/v5/final/locked_protocol.json`. Protocol acceptance: `models/v5/final/retake_acceptance_protocol.json`.
- Kết quả chạy lại: `experiments/v5/p5_lock/`.
- Baseline cũ không bị ghi đè: `experiments/v5/p4`, `experiments/v5/p4_1`, `models/v5/locked_protocol.json`.

### Parity khi chạy lại P4 có Duplicate Rule

- Bảng từng ảnh của estimator_val và cal-B: **giống hệt** baseline P4 (chênh 0). Mọi thiết lập đã khóa đều trùng; luật không đánh dấu box tự nhiên nào.
- Corruption, so với P4.1: 5 phép không đổi.
  - Duplicate đổi như mong đợi: Spearman −0,95 → 0,99.
  - Relabel cùng nhóm đổi nhẹ: −0,074 → −0,067, do 21 / 3.000 biến thể trên 9 ảnh. Cả 9 ảnh có sẵn hai box gần trùng nhau, khác lớp cùng nhóm (ví dụ car và truck trên cùng một vật). Khi relabel đổi lớp, hai box thành cùng lớp và luật đánh dấu một box. Đây là tác động hợp lệ của luật, không phải lỗi. Điều kiện parity trong code ("chỉ duplicate được đổi") đặt chặt hơn thực tế nên báo `passes: false`; phần giải thích nằm ở đây.
- Target thật của corruption: không đổi (chênh 0).

## 2. Tình trạng acceptance (chỉ trên development)

**Lưu ý chung cho mọi số dưới đây:**
- Đo trên estimator_val và mẫu corruption dev. Hai tập này **không độc lập**: estimator_val đã dùng để chọn model, mẫu corruption đã định hình Duplicate Rule.
- P5 sẽ đo lại một lần trên final_test.

### Tiêu chí chính: mục tiêu retake gốc, không hạ

| Tiêu chí | Ngưỡng | Development | Trạng thái |
|---|---|---|---|
| AUROC tốt/tệ trên lỗi tự nhiên | ≥ 0,9 | 0,973 [0,956; 0,988] | Đạt (dev) |
| Spearman theo mức corruption: xóa box | ≥ 0,9 | 0,98 | Đạt (dev) |
| … nhân đôi (nhờ Duplicate Rule) | ≥ 0,9 | 0,99 | Đạt (dev; luật thiết kế sau khi xem dev) |
| … thêm box | ≥ 0,9 | −0,96 | Chưa đạt |
| … dịch box | ≥ 0,9 | −0,10 | Chưa đạt |
| … đổi lớp cùng nhóm | ≥ 0,9 | −0,07 | Chưa đạt |
| … đổi lớp khác nhóm | ≥ 0,9 | 0,29 | Chưa đạt |
| … hỗn hợp | ≥ 0,9 | 0,26 | Chưa đạt |

**Mục tiêu retake về Controlled Corruption chưa đạt** (3/8 tiêu chí chính đạt). Đây là kết quả âm và được giữ nguyên như vậy.

### Tiêu chí phụ: thêm sau khi đã xem kết quả dev

| Tiêu chí | Ngưỡng | Development | Trạng thái |
|---|---|---|---|
| \|ρ\| giữa score và số vật trên ảnh tốt | ≤ 0,3 | −0,22 | Đạt |
| Tỷ lệ ảnh tốt được đoán Low, ngưỡng gốc | ≥ 50% | 9,6% | Chưa đạt |
| Tỷ lệ ảnh tốt được đoán Low, ngưỡng tune trên cal-B | ≥ 50% | 39,4% | Chưa đạt |
| Rủi ro relabel: khác nhóm > 0 và cùng nhóm < khác nhóm | — | −0,070 / −0,051 | Chưa đạt |
| Detector yếu: effort dự đoán cao hơn (CI > 0) | CI > 0 | +0,13 [0,12; 0,14] | Đạt. Effort thật +0,30; E[ADD] lại giảm |
| Ngưỡng đề xuất P4.1: AUROC ≥ 0,8; \|ρ\| ≤ 0,3 | — | — | Đạt |
| Ngưỡng đề xuất P4.1: Spearman gộp ≥ 0,5; tỷ lệ đơn điệu ≥ 0,8 | — | 0,20 / 0,33 | Chưa đạt |

Tổng: 7 đạt, 10 chưa đạt.

**Mức Effort trên estimator_val (macro-F1):**

| Nhóm | Ngưỡng gốc | Ngưỡng cal-B |
|---|---|---|
| Toàn bộ | 0,513 (recall Low 0,09) | 0,577 (recall Low 0,38) |
| Natural Good | 0,357 | 0,550 |

## 3. Severity theo lớp thật kỳ vọng: kết quả âm

**Cách tính đã thử:**
- Với box giữ lại có xác suất cần đổi lớp p, trọng số = (1 − p)·w(lớp gán) + p·Σ P(lớp thật | lớp gán)·w(lớp thật).
- Ma trận nhầm lớp fit trên estimator_train, smoothing Dirichlet 5 về phân phối gộp.

**Kết quả** (tiêu chí khai báo trong `configs/v5/severity.yaml` trước khi chạy):
- **Không kém trên lỗi tự nhiên:** MAE của SQS 0,0957 ở cả hai cách tính (chênh 0,0000, CI [−0,0001; 0,0000]). Đạt.
- **Oracle parity:** dùng đầu vào và trọng số GT thì khớp target hoàn toàn. Đạt.
- **Rủi ro severity phải tăng khi corruption đổi lớp:** vẫn **giảm**, −0,070 với cùng nhóm và −0,049 với khác nhóm. Không đạt.

**Nguyên nhân:**
- Head A gần như không phản ứng khi box bị đổi lớp (p_relabel ≈ 0,02–0,04). Vì vậy đổi cách tính trọng số không sửa được tử số.
- Mẫu số vẫn phình, kể cả khi dùng đầu vào oracle (+2,6 so với 0 ở target thật). Lý do: ma trận nhầm lớp học từ lỗi tự nhiên, còn corruption đổi lớp ngẫu nhiên.

→ Protocol giữ cách tính theo lớp được gán; bản mới là ablation báo cáo ở P5. **Không tuyên bố đã sửa được severity.**

## 4. Kế hoạch đánh giá P5 (`configs/v5/p5_evaluation.yaml`)

**Về final_test:**
- final_test (10.000 ảnh, official BDD val) là **historical reused holdout**: chính những ảnh này đã làm tập test của V3 / V4, và kết quả tổng hợp của chúng đã được xem.
- Đây không phải tập test hoàn toàn mới. V5 chưa đọc nhãn, ảnh hay điểm của nó.
- Chạy một lần với protocol đã khóa. Không tune gì trên final_test.

**Các phân tích:**
1. **Lỗi tự nhiên:**
   - Effort Score: MAE, bias, Spearman.
   - Mức Effort: confusion, macro-F1, cả hai bộ ngưỡng.
   - AUPRC từng sự kiện box; recall theo ngân sách 10% diện tích; SQS kèm lưới độ nhạy.
2. **Controlled corruption:** 600 ảnh final_test, cùng bộ sinh và cùng mức như P4.1. Báo Spearman và tỷ lệ đơn điệu theo từng phép, cùng thay đổi của từng thành phần lỗi so với GT.
3. **Challenge groups:** natural / dense / sparse × good / bad, confident-but-wrong, lỗi định vị vật nhỏ, sót vật critical.
4. **Baseline:** best constant (QR); công thức V3; review theo ngưỡng confidence và bản oracle; V4 nếu có prediction V4 trên final_test.
5. **Ablation:** có / không Duplicate Rule; nguồn đếm (B1 + B2 so với LightGBM); cách tính trọng số severity.
6. **Decision utility:** J thực tế so với best constant và luôn Quick Review; sweep λ; tỷ lệ 3 quyết định theo từng nhóm; rủi ro còn lại có trọng số severity.
7. **Quality-constrained:** các mức q; so sánh ở cùng rủi ro còn lại.
8. **Detector yếu (tùy chọn):** chỉ chạy nếu có ảnh.

**Thống kê:** bootstrap theo group, 2.000 lần lặp, seed 42, CI 95%.

## 5. Câu hỏi mở cho trưởng nhóm trước P5

1. **Thành viên challenge group của final_test chưa được tạo.** Danh sách nhóm trong config thiếu `empty_predictions` (có ở estimator_val). Không sửa config sau khi khóa, để hash khớp; đề xuất thêm nhóm này như một ghi chú sai lệch đã duyệt. Các nhóm này phải dựng từ GT, nên chỉ dùng offline để đánh giá, không dùng cho inference. Cần duyệt việc tạo chúng theo đúng quy tắc của estimator_val ngay trong bước P5.
2. **Ảnh final_test** cho phần corruption và phần detector yếu: cần kiểm tra có sẵn ở local hay phải tải từ Kaggle. Tải file cần anh/chị cho phép.
3. **Prediction V4 trên final_test:** có hay không. Nếu không có, baseline V4 sẽ ghi là "không có".

## 6. Future Work (không làm trong V5)

- **Corruption-aware training:** cho head học từ lỗi tự tin mà sai.
- **Independent visual detector:** nguồn thông tin thị giác độc lập với detector sinh pre-label.
- **Multi-detector training:** head học trên phân phối confidence của nhiều detector, để chịu được detector yếu.

Trong V5 không train thêm DINOv3, VLM hay count model.
