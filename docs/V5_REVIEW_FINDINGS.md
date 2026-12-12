# V5: kết quả đánh giá độc lập (exploratory, để cùng review)

## Phạm vi

- **Dữ liệu.** Mọi phân tích chạy trên estimator_val (3.972 ảnh). cal-A / cal-B chỉ dùng khi cần fit hoặc chọn. **Không đọc final_test**. Số P5 chỉ được trích.
- **Không thay đổi gì đã khóa.** Không train, không đổi model, ngưỡng, policy hay kết quả P5 đã khóa.
- **Đơn vị thời gian.** Mọi "giây" là **chi phí mô phỏng** của mô hình workflow V5, không phải thời gian người đo được.
- **Cấu hình.** `configs/v5/review.yaml`.
- **Lệnh chạy.** `alce v5-review --step technical|decision|equal-quality|ablation|effort-variants|model-usefulness|sensitivity|resize`.
- **Kết quả.** `experiments/v5/review/*.json` (có cờ `exploratory: true`).
- **Kiểm tra chéo.** Ngữ cảnh estimator_val dựng lại khớp tuyệt đối bản khóa S5: 86 cột, chênh 0, 0 route lệch.

## V1. Hệ thống chạy đúng kỹ thuật (tầng 1): **đạt**

| Kiểm tra | Kết quả |
|---|---|
| Parity từng tầng, 20 ảnh val | Features, head A, B1, LightGBM count, calibration (nội suy độc lập), Duplicate Rule (brute force), PQS, CC: chênh 0 hoặc ở mức sai số máy |
| Tầng B2 | Lệch 1 bước float16 (CPU so với điểm lưu) có thể dời một đỉnh vùng 16 px. Kéo theo workload / J lệch ≤ 0,01 s. Route không đổi. Giống hiện tượng đã ghi ở P6.1 |
| Tính lại công thức độc lập, 20 ảnh | Chênh ≤ 1e-13. Quyết định, mức effort và cờ Targeted khớp 100%. Duplicate chỉ đếm một lần |
| Ví dụ `upload-0369…` | Tái hiện payload **chính xác** từ checkpoint thật. Mọi con số đều sinh ra đúng công thức |
| Inference không đọc GT | Đạt: mọi hàm đọc GT bị thay bằng hàm báo lỗi mà kết quả không đổi |

**Kết luận.** Các con số "lạ" của ví dụ upload không phải lỗi code. Chúng đến từ định nghĩa phương pháp (xem V3).

## V3. Phương pháp (tầng 3)

### 3.1 Lợi ích quyết định đến từ đâu

| Chính sách | J trung bình | Workload | % lỗi thật còn lại |
|---|---|---|---|
| Luôn Quick Review (best constant không mô hình) | 135,80 | 49,6 | 63,8% |
| Luôn Targeted (model) | 133,10 | 64,5 | 55,9% |
| ALCE cost-sensitive | **131,21** | 59,7 | 57,1% |
| Oracle route (GT, cận trên) | 128,99 | 62,4 | 54,6% |

- ALCE − QR = **−4,58 s** [−5,06; −4,14]. Gồm hai phần:
  - workflow Targeted có vùng B2: −2,70 s [−3,23; −2,19];
  - định tuyến từng ảnh: −1,88 s [−2,14; −1,63].
- "Best constant = QR" là đúng theo protocol: best constant được định nghĩa trong nhóm **không dùng mô hình**. Luôn Targeted (model) tốt hơn QR, nhưng nó cần B2.
- Biên J giữa phương án tốt nhất và nhì: trung vị 2,0 s; 49% số ảnh dưới 2 s.

### 3.2 Đóng góp thật của Head A, B1, B2 (ablation; còn lại giữ nguyên)

| Thay bằng | ΔJ so với bản khóa (CI) | Route đổi |
|---|---|---|
| Head A = isotonic(confidence) | +0,01 [0,004; 0,018] | 2,2% |
| Head A = hằng số theo lớp × kích thước | +0,02 | 2,7% |
| Head A = 0 | +0,02 | 3,8% |
| Head A = **oracle GT** | −0,01 [−0,03; 0,01] | 4,4% |
| B1 = isotonic(confidence) | +0,08 [0,00; 0,16] | 2,6% |
| B1 = 0 | **−0,50** [−0,66; −0,34] | 17% |
| B1 = oracle GT | **+1,04** [0,82; 1,27] | 12% |
| B2 count = hằng số | +1,86 [1,53; 2,20] | 17% |
| B2 count = oracle GT | +1,90 [1,57; 2,24] | 25% |
| B2 = 0 (bỏ vùng) | **+4,60** (bằng luôn QR) | 41% |
| Rẻ toàn bộ (confidence + confidence + hằng số) | +1,99 | 19% |
| Oracle toàn bộ | +2,34 | 30% |

**Nhận định.**
- Head A gần như **không ảnh hưởng** tới quyết định, kể cả gián tiếp qua E[DEL/RS/RL] → CC, Ĝ và J: ≤ 0,02 s. Ngay cả head A hoàn hảo cũng không cải thiện.
- Toàn bộ lợi ích nằm ở **vị trí vùng B2** và việc kiểm vùng rẻ (3 s).
- **Ước lượng chính xác hơn không cho quyết định tốt hơn.** Thay bằng oracle (B1, số đếm B2, toàn bộ) lại làm J **xấu đi**. Lý do: predicted benefit của việc kiểm vùng bị đánh giá thấp so với benefit hiện thực. Policy đang hưởng lợi từ việc B2 đếm thừa trên ảnh tốt, vì thừa thì gắn cờ vùng nhiều hơn.
- Như vậy, **Decision Engine không "đơn điệu theo thông tin"**. Đây là điểm yếu phương pháp quan trọng nhất.

### 3.3 Công sức AI so với gán từ đầu ở **cùng chất lượng đầu ra**

**Thước đo** (một thước đo cho mọi workflow, trên cùng GT):
- tỉ lệ lỗi còn lại có trọng số severity;
- vật critical sót ≤ 0,1 mỗi ảnh.

Mỗi họ workflow được tăng thời gian trên lưới, lấy điểm rẻ nhất đạt mục tiêu.

**Điểm vận hành hiện tại** (tỉ lệ lỗi có trọng số):

| Phương án | Tỉ lệ lỗi | Workload |
|---|---|---|
| Pre-label chưa duyệt | 39,2% | — |
| QR | 22,6% | 49,6 s |
| Policy ALCE | 19,1% | 59,7 s |
| Manual | 16,3% | 178,8 s |

So sánh "tiết kiệm" hiện tại là so các đầu ra khác chất lượng.

**Workload để đạt mục tiêu** (trung bình mỗi ảnh, mô phỏng):

| Mục tiêu tỉ lệ lỗi | Review đồng đều | Review + 5 vùng B2 | Review + cờ head A | Review + cờ confidence | Manual | Tiết kiệm (đồng đều so với Manual) |
|---|---|---|---|---|---|---|
| ≤ 10% | 130,9 | **115,6** | 123,2 | 122,1 | 232,0 | 44% |
| ≤ 5% | 199,1 | **182,9** | 192,1 | 183,2 | 270,1 | 26% |
| ≤ 2% | 306,8 | 285,6 | 277,9 | **263,2** | 270,1 | **−14%** (Manual rẻ hơn) |

**Relative Effort** (Review ÷ Manual, từng ảnh):

| Mục tiêu | Trung vị | % ảnh Manual rẻ hơn |
|---|---|---|
| 10% | 0,54 | 5% |
| 5% | 0,71 | 15% |
| 2% | 0,94 | 42% |

**Nhận định.**
- "Manual gần như không bao giờ được chọn" là hệ quả của việc tune workflow để bỏ lại khoảng 57% lỗi khi λ = 2. **Không phải** tính chất của dữ liệu.
- Khi yêu cầu chất lượng cao, phải kiểm kỹ từng box (box nhỏ cần khoảng 8 s), và Manual trở nên cạnh tranh.
- Điều kiện giải tích: Manual rẻ hơn khi c·P + Σ(sửa box sai) > 10 × (số pre-label đúng). Ở c = 8 s, 91% ảnh thỏa điều kiện này.
- Trên lưới, không workflow nào bị "không đạt".

### 3.4 Effort Score: định nghĩa hiện tại có phù hợp không

| Biến thể | Spearman dự đoán ↔ thực | Phụ thuộc mật độ (natural_good) | AUROC tốt/tệ | Tăng khi thêm box giả |
|---|---|---|---|---|
| (a) hiện tại: CC / (10·max(Ĝ, 1)) | 0,62 | 0,22 | **0,93** | **0,3%** (sai chiều) |
| (b) CC theo giây | **0,74** | 0,70 | 0,31 | 99,7% |
| (c) Relative Effort (lỗi 5%) | 0,53 | 0,28 | 0,48 | — |
| (d) tỉ lệ box cần sửa | 0,61 | 0,21 | 0,66 | — |
| (e) CC / (10·max(P, 1)) | 0,58 | 0,25 | 0,92 | 0,3% |

**Nhận định.**
- (a) tách tốt/tệ tốt nhất nhưng giảm khi thêm box giả, vì head A không nhận ra box giả nên Ĝ tăng.
- (b) xếp hạng tốt nhất nhưng chủ yếu đo mật độ ảnh.
- (c) Relative Effort có ý nghĩa trực tiếp nhất với câu hỏi "AI hay vẽ lại", nhưng:
  - dự đoán kém (AUROC 0,48);
  - phụ thuộc mạnh vào luật phát hiện và mục tiêu chất lượng;
  - chỉ có Spearman 0,13–0,42 với Effort Score hiện tại.
- Không biến thể nào trội trên mọi tiêu chí.

### 3.5 Độ nhạy (mỗi lần đổi một giả định; effort tune lại trên cal-B)

- Lợi ích so với best constant **dương và có CI** ở mọi thiết lập, trừ λ = 1 (lúc đó luôn chọn QR, lợi ích 0). Biên độ từ −0,8 s đến −11,8 s.
- **Phân bố route thay đổi mạnh:**
  - 4–13% route đổi khi đổi anchor box hoặc nhân τ_search × 2;
  - 25–63% khi đổi đơn giá vẽ;
  - 34–89% khi đổi λ.
- Best constant chuyển sang Full Review khi λ ≥ 3, create ≥ 25 s, hoặc cộng thêm 5 s chi phí đọc box nhiễu.
- Manual tối đa 6% (λ = 10).
- **Diễn giải.** Hướng "có lợi" của ALCE bền với giả định, nhưng *quyết định cụ thể cho từng ảnh* do giả định chi phí quyết định nhiều hơn do mô hình.

## V2. Mô hình có hữu ích cho người duyệt không (tầng 2)

**Head A khi xếp thứ tự box để kiểm** (so với confidence):
- Lỗi đếm thường: hơi tốt hơn confidence. Kiểm 10% box đầu bắt được 24,1% lỗi so với 21,3%. P@1 là 0,76 so với 0,67.
- Lỗi có trọng số severity: **kém hơn** confidence (28,5% so với 30,7%).
- Oracle bắt được 57,8%.

**Vùng B2:**
- 27% số vùng chứa vật sót thật, nhưng chiếm **64% khối lượng kỳ vọng**.
- 33% vùng nằm trên vật đã có nhãn.
- 36% vùng là nền, nhưng chỉ chiếm 6% khối lượng.
- 4% vùng có detection mà không có GT (có thể GT thiếu nhãn).
- 5 vùng đầu phủ 60% vật sót có trọng số.

## V4. Ảnh khác kích thước (100 ảnh val có trên máy, detector + engine chạy live)

| Kích thước | Route giữ nguyên | Mức effort giữ nguyên | Lệch effort (trung vị) | Lệch E[ADD] (trung bình) |
|---|---|---|---|---|
| 1085×717 | 73% | 96% | 0,033 | −0,41 |
| 1920×1080 | 78% | 96% | 0,029 | +0,21 |
| 640×360 | 72% | 95% | 0,050 | −0,65 |

- Ảnh gốc chạy live khớp 100% với cache P5.
- Effort tương đối ổn định. Route dễ đổi, phù hợp với biên J nhỏ.
- Đây chỉ là kiểm tra độ ổn định theo kích thước, **không** chứng minh tổng quát hóa sang camera hay dataset khác.

## Giới hạn

- Mọi kết luận về "thời gian" đều nằm **bên trong mô hình chi phí**. Cả hai phía dự đoán và "thực" đều dùng cùng luật phát hiện, cùng anchor và cùng đơn giá.
- Manual được giả định vẽ box hoàn hảo. Giả định này nghiêng có lợi cho Manual ở phân tích cùng chất lượng.
- GT BDD có thiếu nhãn (audit P4). Một phần "lỗi" và "vật sót" là lỗi của GT.

## Giai đoạn khả thi: quyết định theo mục tiêu chất lượng (`v5-qc-1`)

- **Phạm vi.** Exploratory. Hiệu chỉnh trên cal-B, đánh giá trên estimator_val. Không train, không đọc final_test.
- **Chạy lại.** Cấu hình `configs/v5/quality_constrained.yaml`; lệnh `alce v5-qc-feasibility`; kết quả `experiments/v5/qc/feasibility.json`.

### Cách làm

- **Menu phương án cho mỗi ảnh:** 513 phương án gồm:
  - duyệt đồng đều (thời gian quét × thời gian kiểm mỗi box);
  - duyệt có dẫn hướng bằng top-R vùng B2;
  - Manual (thời gian quét).
- **Quy tắc phát hiện (E3)** dùng chung cho dự đoán và đánh giá: kiểm vùng giúp mọi vật sót có tâm nằm trong vùng; không còn "kiểm ứng viên miễn phí".
- **Lựa chọn:** mỗi ảnh chọn phương án có W + μ·R nhỏ nhất. μ được chọn trên cal-B để đạt mục tiêu chất lượng, theo hai cách:
  - điểm: tỉ lệ lỗi trên cal-B ≤ mục tiêu;
  - bảo thủ: cận trên bootstrap 95% ≤ mục tiêu.

### Workload trung bình trên estimator_val (s mô phỏng)

| Mục tiêu | Một phương án cho mọi ảnh | Oracle từng ảnh (cận trên) | ALCE khóa, μ điểm | ALCE khóa, μ bảo thủ | Head A oracle | Oracle toàn bộ | Rẻ toàn bộ |
|---|---|---|---|---|---|---|---|
| 5% | 182,9 | 139,0 | 159,4 (lỗi 5,14%) | 169,1 (4,60%) | 153,5 | 146,3 | 167,7 |
| 10% | 114,1 | 90,2 | 101,3 (9,85%) | 101,3 | 100,8 | 95,3 | 105,5 |
| 2% | 285,6* | 195,6 | 228,9 (2,12%) | 237,5 (1,84%) | 222,6 | 213,3 | 239,9 |

\* Phương án cố định tốt nhất chọn trên cal-B. Trên estimator_val, Manual quét 90 s là phương án cố định tốt nhất (270,1 s).

### Nhận định

- **Lợi ích của quyết định từng ảnh, đo trên GT:** 21–28% so với một phương án cho mọi ảnh.
- **Estimator hiện tại, không train lại,** thu được khoảng 53% lợi ích đó.
- **Thông tin chính xác hơn giờ cho kết quả tốt hơn** (oracle toàn bộ thu 79–83% lợi ích). Head A có đóng góp thật, nhất là để nhận diện ảnh nên gán từ đầu.
- **Ngoại lệ:** số đếm B2 oracle vẫn kém bản khóa ở mục tiêu 5%.

## Hoàn thiện: protocol khóa `v5-qc-protocol-1`, serving và đánh giá cuối

- **Duyệt:** trưởng nhóm, 2026-12-13.
  - Mục tiêu chính 5%; báo thêm 10% và 2%; dùng μ bảo thủ.
  - Đây là lần thay đổi phương pháp cuối: không train, không thêm E5–E8, không đổi kiến trúc.
- **Khóa (`alce v5-qc-lock`)**, chỉ dùng cal-B:
  - μ điểm và μ bảo thủ cho từng mục tiêu;
  - phương án cố định rẻ nhất đạt mục tiêu, và phương án Manual rẻ nhất đạt mục tiêu.
  - Ghi vào `models/v5/qc/qc_protocol.json`, kèm SHA-256 của config, `locked_protocol.json` và `severity_priors.json`.
  - μ trùng hoàn toàn với giai đoạn khả thi:

    | Mục tiêu | μ điểm | μ bảo thủ |
    |---|---|---|
    | 5% | 154,4 | 168,4 |
    | 10% | 77,1 | 77,1 |
    | 2% | 283,7 | 309,4 |

- **Serving:**
  - `LockedPipeline` đọc protocol nếu có, rồi gắn cột `qc__<mục tiêu>__*` vào kết quả từng ảnh.
  - Payload API có thêm khối `quality_constrained`. Khối `decision` cũ (policy P5) giữ nguyên để giao diện hiện tại không vỡ.
  - Offline và serving gọi cùng một hàm `decision_frame`, không dùng GT.
- **Kiểm tra nhất quán (`alce v5-qc-parity`):**
  - So serving (từng ảnh, head tính lại trên CPU) với batch offline trên 40 ảnh estimator_val.
  - Phương án chọn trùng 100% ở cả ba mục tiêu.
  - Sai lệch số lớn nhất 0,0045 s mô phỏng, do B2 lưu ở float16 (đã biết từ V1).
- **Đánh giá cuối (`alce v5-qc-final`, chạy một lần):**
  - final_test gồm 10.000 ảnh. Đây là **historical holdout đã dùng ở P5 và được dùng lại**; phương pháp v5-qc được thiết kế sau khi đã biết kết quả P5.
  - 30 artifact khóa khớp hash.
  - Policy P5 được tái tạo đúng 100% route.
  - Kết quả lưu ở `experiments/v5/qc_final/`.

**Cách đọc các bảng dưới:**
- Giây là chi phí mô phỏng của mô hình workflow V5, không phải thời gian người.
- Tỉ lệ lỗi là lỗi còn lại có trọng số severity chia cho số vật GT có trọng số, gộp trên cả tập.
- Pre-label chưa duyệt có tỉ lệ lỗi 38,8%.

### Mục tiêu chính 5%

| Phương pháp | Workload (s) | Tỉ lệ lỗi đạt được | Đạt? | Vật critical sót/ảnh | Lỗi theo ảnh (trung vị / p90 / p99) |
|---|---|---|---|---|---|
| **ALCE v5-qc, μ bảo thủ** | **169,8** | **4,53%** | ✅ | 0,022 | 4,2% / 10,0% / 19,5% |
| ALCE v5-qc, μ điểm | 160,5 | 5,03% | ❌ (vượt nhẹ) | 0,024 | 4,7% / 10,8% / 21,5% |
| Một phương án cho mọi ảnh (chọn trên cal-B: dẫn hướng 45 s, 4 s/box, 5 vùng) | 183,2 | 4,84% | ✅ | 0,036 | 4,2% / 9,5% / 18,5% |
| Chỉ Manual (chọn trên cal-B: quét 90 s) | 271,2 | 1,98% | ✅ (dư chất lượng) | 0,028 | 1,9% / 3,0% / 4,2% |
| Policy P5 đã khóa (J, λ = 2) | 59,0 | 19,1% | ❌ | 0,238 | — |
| Oracle từng ảnh (dùng GT, chỉ là cận trên) | 138,7 | 4,63% | ✅ | 0,012 | 4,8% / 8,8% / 12,9% |

- **So với một phương án cố định:**
  - −13,4 s [−14,5; −12,4], tức −7,3%;
  - tỉ lệ lỗi thấp hơn (4,53% so với 4,84%) và ít vật critical sót hơn.
  - Phương pháp thu được 30% lợi ích tối đa của oracle (−44,5 s).
- **So với chỉ Manual:**
  - −101,4 s [−102,6; −100,2];
  - nhưng Manual đạt chất lượng cao hơn nhiều (1,98%) vì lưới quét thô. Đây **không** phải so sánh cùng chất lượng.
- **Phân bổ quyết định:** Chỉnh sửa 90,8%, Gán từ đầu 9,2%, Duyệt nhanh 0,1%.
- **Nhận diện ảnh nên gán từ đầu, so với oracle:** precision 0,34, recall 0,33.

### Mục tiêu 10% và 2%

| Mục tiêu | Phương pháp | Workload (s) | Tỉ lệ lỗi | Đạt? | Critical/ảnh |
|---|---|---|---|---|---|
| 10% | **ALCE (μ bảo thủ = μ điểm)** | **101,0** | **9,71%** | ✅ | 0,049 |
| 10% | Một phương án cố định (dẫn hướng 20 s, 2 s/box, 3 vùng) | 114,1 | 9,73% | ✅ | 0,104 |
| 10% | Chỉ Manual (quét 45 s) | 209,4 | 9,62% | ✅ | 0,137 |
| 10% | Oracle từng ảnh | 89,8 | 9,40% | ✅ | 0,029 |
| 2% | **ALCE μ bảo thủ** | **237,7** | **1,85%** | ✅ | 0,011 |
| 2% | ALCE μ điểm | 229,4 | 2,09% | ❌ | 0,013 |
| 2% | Một phương án cố định (dẫn hướng 90 s, 8 s/box, 3 vùng) | 286,6 | 1,75% | ✅ | 0,009 |
| 2% | Chỉ Manual (quét 120 s) | 304,0 | 0,69% | ✅ (dư chất lượng) | 0,010 |
| 2% | Oracle từng ảnh | 195,0 | 1,93% | ✅ | 0,006 |

- **Mục tiêu 10%:**
  - so với phương án cố định: −13,0 s [−13,6; −12,5], tức −11,4%, ở cùng chất lượng (9,71% so với 9,73%);
  - so với chỉ Manual: −108,3 s [−109,4; −107,2], tức −52%, ở chất lượng gần bằng (9,71% so với 9,62%). Đây là so sánh "AI so với gán từ đầu" công bằng nhất trong bộ kết quả;
  - thu 54% lợi ích oracle;
  - gần như không chọn Manual (0,1%).
- **Mục tiêu 2%:**
  - so với phương án cố định: −48,9 s [−50,1; −47,7], tức −17%. Phương án cố định có chất lượng tốt hơn một chút (1,75% so với 1,85%);
  - thu 53% lợi ích oracle;
  - Gán từ đầu ở 38% số ảnh; nhận diện so với oracle đạt precision 0,49, recall 0,70.
- **Policy P5** (59 s, 19,1%) không đạt mục tiêu nào. Policy này tối thiểu J với λ = 2, không kiểm soát chất lượng, nên không so workload trực tiếp được.

### Kết luận khi chốt hệ thống

1. μ bảo thủ đạt cả ba mục tiêu trên final_test. μ điểm vượt nhẹ ở 5% và 2%, xác nhận lựa chọn μ bảo thủ.
2. Quyết định từng ảnh rẻ hơn mọi phương án cố định ở cùng hoặc gần cùng chất lượng: −7% ở 5%, −11% ở 10%, −17% ở 2%. Nó thu được 30–54% lợi ích tối đa đo bằng GT; phần còn lại bị giới hạn bởi độ chính xác của estimator.
3. Gán từ đầu được chọn khi mục tiêu chất lượng cao:
   - chưa tới 1% số ảnh ở 10%, 9% ở 5%, 38% ở 2%;
   - việc nhận diện các ảnh này còn yếu ở 5% (precision và recall khoảng 0,33).
4. Kết quả trên final_test khớp với estimator_val, ví dụ ở 5%: 169,8 s so với 169,1 s, và 4,53% so với 4,60%.

### Giới hạn còn tồn tại

- **Giây là chi phí mô phỏng.** Dự đoán và đánh giá dùng cùng luật phát hiện, anchor và đơn giá; không có số đo thời gian người.
- **final_test là holdout đã dùng lại.** Phương pháp thiết kế sau P5, menu và cách đo chất lượng chọn trên estimator_val. Vì vậy final_test không còn là kiểm định độc lập hoàn toàn.
- **Mục tiêu chất lượng chỉ đảm bảo trung bình trên cả tập.** Ở mục tiêu 5%, 10% số ảnh vẫn có tỉ lệ lỗi trên 10%.
- **Manual giả định vẽ box hoàn hảo.** Lưới quét của Manual thô, nên so sánh "chỉ Manual" ở 5% và 2% không cùng chất lượng.
- **GT BDD có thiếu nhãn** (audit P4).
- **Ánh xạ menu sang 3 quyết định là quy ước:** Duyệt nhanh là quét ≤ 12 s và kiểm ≤ 1 s/box.
- **Payload chưa nối vào UI.** Khối `quality_constrained` mới có trong payload; giao diện vẫn hiển thị quyết định P5 cho tới phase UI.
