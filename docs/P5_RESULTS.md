# ALCE V5 P5: kết quả đánh giá cuối trên final_test

**Trạng thái:** đã chạy một lần theo protocol khóa. Chờ trưởng nhóm review trước P6.

| Mục | Giá trị |
|---|---|
| Code | commit `46d31ea`, working tree sạch |
| Bằng chứng khóa | 30 file đã xác minh hash trước khi mở final_test (`final_protocol.json` sha256 `24aafedd…`) |
| Amendment | `configs/v5/p5_amendments.yaml`, sha256 trong report |
| Kết quả | `experiments/v5/p5/final_evaluation_report.json` |

**Lưu ý chung:**
- **Về final_test:** gồm 10.000 ảnh, là historical reused holdout (đã làm tập test của V3/V4), không phải tập test mới. Không có gì được train, tune hay chọn trên final_test.
- **Về chi phí:** mọi giá trị tính bằng giây đều là **chi phí mô phỏng** của workflow model, không phải thời gian annotator đo thực tế.
- **Về challenge group:** các nhóm chồng lên nhau theo định nghĩa V4. Dense Good và Sparse Good là tập con của Natural Good. Dense Bad và Sparse Bad là tập con của Natural Bad. Empty Predictions (9 ảnh) nằm trong Sparse Bad.

## 1. Kiểm tra trước khi đánh giá

- **Hash:** khớp hoàn toàn cho 4 checkpoint, các model được giữ nhưng không dùng, severity artifacts, 16 config, locked protocol và acceptance protocol. Ba file nguồn của amendment cũng khớp.
- **Rehearsal trên estimator_val:** chạy cùng code, tái tạo P5-lock khớp tuyệt đối (per-image, ước lượng, quyết định, λ, V4, challenge, corruption, effort, quality-constrained). Trạng thái acceptance giống hệt bảng development.
- **Severity priors và confusion** fit lại đều khớp bản đã khóa.
- **Duplicate Rule** không đánh dấu box tự nhiên nào trên final_test. Trên corruption, luật đánh dấu 11.937 box.

## 2. Acceptance trên final_test (tiêu chí không đổi)

| Tiêu chí | Ngưỡng | final_test | Trạng thái | Dev |
|---|---|---|---|---|
| **Chính:** AUROC tốt/tệ (863 tốt / 301 tệ) | ≥ 0,9 | 0,969 [0,959; 0,978] | Đạt | Đạt |
| **Chính:** Spearman mức hỏng, xóa box | ≥ 0,9 | 0,98 | Đạt\* | Đạt |
| **Chính:** … nhân đôi | ≥ 0,9 | 0,99 | Đạt (luật thiết kế sau khi xem dev) | Đạt |
| **Chính:** … thêm box | ≥ 0,9 | −0,94 | Chưa đạt | Chưa đạt |
| **Chính:** … dịch box | ≥ 0,9 | −0,07 | Chưa đạt | Chưa đạt |
| **Chính:** … đổi lớp cùng nhóm | ≥ 0,9 | −0,11 | Chưa đạt | Chưa đạt |
| **Chính:** … đổi lớp khác nhóm | ≥ 0,9 | 0,30 | Chưa đạt | Chưa đạt |
| **Chính:** … hỗn hợp | ≥ 0,9 | 0,31 | Chưa đạt | Chưa đạt |
| Phụ: \|ρ\| score – số vật trên ảnh tốt | ≤ 0,3 | −0,13 | Đạt | Đạt |
| Phụ: ảnh tốt được đoán Low, ngưỡng gốc | ≥ 50% | 9,4% | Chưa đạt | Chưa đạt |
| Phụ: ảnh tốt được đoán Low, ngưỡng cal-B | ≥ 50% | 40,9% | Chưa đạt | Chưa đạt |
| Phụ: rủi ro relabel cùng nhóm < khác nhóm, khác nhóm > 0 | — | −0,069 / −0,050 | Chưa đạt | Chưa đạt |
| Phụ: detector yếu có effort dự đoán cao hơn | CI > 0 | +0,12 [0,11; 0,14] | Đạt\*\* | Đạt |
| Phụ (P4.1): AUROC ≥ 0,8 / \|ρ\| ≤ 0,3 | — | — | Đạt | Đạt |
| Phụ (P4.1): Spearman gộp ≥ 0,5 / tỷ lệ đơn điệu ≥ 0,8 | — | 0,21 / 0,33 | Chưa đạt | Chưa đạt |

**Tổng:** 7 đạt, 10 chưa đạt; chính đạt 3/8. **Mục tiêu retake về Controlled Corruption chưa đạt trên final_test**, đúng như đã thấy trên dev.

\* **Xóa box đạt nhờ hiệu ứng mẫu số, không phải vì nhận ra lỗi.** Khi xóa box, Ĝ giảm (−7,1) nên score tăng. Nhưng E[ADD] không tăng (−0,06, trong khi thật +7,3). Score khi giữ G cố định thậm chí giảm (ρ −0,70).

\*\* **Detector yếu đạt cũng vì lý do sai.** E[ADD] giảm (−0,56) trong khi ADD thật tăng +6,0. Chi phí dự đoán giảm 13 s, trong khi chi phí thật tăng 53 s. Effort dự đoán tăng chủ yếu vì Ĝ giảm.

## 3. Lỗi tự nhiên (10.000 ảnh)

| Chỉ số | final_test | Dev (estimator_val) |
|---|---|---|
| Effort Score: MAE / Spearman / bias | 0,091 / 0,625 / +0,018 | 0,094 / 0,62 |
| Correction Cost (giây mô phỏng): MAE / Spearman / bias | 26,0 / 0,745 / −0,81 [−1,51; −0,07] | 26,1 / 0,74 |
| Normalized error: MAE / Spearman | 0,092 / 0,624 | 0,094 / 0,61 |
| Số lỗi dự đoán: Spearman | ADD 0,65 · DELETE 0,60 · RESIZE 0,85 · RELABEL 0,33 · số vật 0,91 | tương tự |
| ECE của các head hiệu chỉnh | ≤ 0,009 | ≤ 0,011 |
| Recall vật bị sót với ngân sách 10% diện tích (mục kiểm tra hợp nhất) | 0,816 | 0,815 |

**Mức Effort** (macro-F1):
- Ngưỡng gốc 0,2/0,6: 0,494, recall Low 0,09.
- Ngưỡng cal-B 0,2821/0,5882: 0,572, recall Low 0,42.

Kết quả final_test gần như trùng dev. Không thấy dấu hiệu overfit vào estimator_val.

## 4. Theo nhóm (cost-sensitive policy; giây mô phỏng)

**Cách đọc bảng:**
- **Correction Cost** chỉ tính thao tác sửa.
- **Workload** = tìm + kiểm tra + sửa của workflow được chọn.
- **Tiết kiệm** = Manual − AI-assisted.

| Nhóm | Ảnh | Vật GT / pre-label | Effort thật / dự đoán | Correction Cost thật / dự đoán | Workload AI-assisted (thật / ước tính) | Workload Manual | Tiết kiệm thật (tỷ lệ) | Rủi ro còn lại (critical) | J (QR → cost-sensitive) | Quyết định QR / Correction / Manual |
|---|---|---|---|---|---|---|---|---|---|---|
| Toàn bộ | 10.000 | 18,6 / 14,7 | 0,38 / 0,40 | 73 / 72 | 59 / 55 | 180 | 121 (67%) | 6,47 (0,24) | 135,6 → 131,5 | 61% / 39% / 0% |
| Natural Good | 863 | 11,9 / 11,4 | 0,16 / **0,31** | 20 / **42** | 28 / 38 | 132 | 104 (79%) | 2,55 (0,02) | 50,6 → 51,1 (+0,45) | 70% / 30% / 0% |
| Dense Good | 60 | 25,9 / 24,4 | 0,19 / 0,29 | 51 / 81 | 48 / 60 | 241 | 193 (80%) | 6,33 (0,13) | 108,0 → 107,7 | 60% / 40% / 0% |
| Sparse Good | 564 | 8,2 / 8,0 | 0,15 / **0,32** | 13 / **32** | 22 / 31 | 103 | 80 (78%) | 1,60 (0,01) | 36,8 → 37,2 (+0,37) | 75% / 25% / 0% |
| Natural Bad | 301 | 13,1 / 5,7 | 0,73 / 0,61 | 96 / **59** | 67 / 44 | 130 | 63 (49%) | 6,23 (0,30) | 163,5 → 157,7 (−5,8) | 60% / 40% / 0% |
| Dense Bad | 52 | 29,2 / 10,1 | 0,74 / 0,55 | 219 / **92** | 136 / 65 | 244 | 108 (44%) | 12,73 (0,92) | 363,5 → 341,7 (−21,8) | 60% / 40% / 0% |
| Sparse Bad | 184 | 7,3 / 3,9 | 0,74 / 0,64 | 53 / 45 | 43 / 36 | 88 | 45 (51%) | 3,79 (0,10) | 93,8 → 92,5 (−1,3) | 55% / 45% / 0% |
| Empty Predictions | 9 | 5,8 / 0 | 1,00 / 1,00 | 58 / 34 | 47 / 30 | 78 | 32 (40%) | 2,13 (0) | 89,2 → 89,5 | 22% / 78% / 0% |

**Đọc kết quả:**
- **Ảnh tốt bị đoán effort quá cao:** Sparse Good 0,32 so với 0,15 thật; correction cost 32 s so với 13 s. Vì vậy policy gửi 25–30% ảnh tốt sang Correction, khiến J nhích lên (+0,4 s, CI > 0).
- **Ảnh tệ bị đoán effort quá thấp:** Dense Bad 92 s so với 219 s thật. Dù vậy policy vẫn cải thiện J rõ rệt ở các ảnh tệ: −5,8 s với Natural Bad, −21,8 s với Dense Bad.
- **60% Natural Bad vẫn đi Quick Review.** Manual Annotation gần như không bao giờ được chọn, kể cả bởi oracle (0,01%). Như đã ghi từ P4, đó là hệ quả của cost model, không phải lỗi dự đoán.
- **Về con số tiết kiệm:** tỷ lệ tiết kiệm so với Manual (67%) phần lớn có được nhờ chính việc có pre-label. Always-QR đã tiết kiệm được 72%. Phần V5 đóng góp đo bằng J so với best constant (mục 5).

## 5. Quyết định và mức chất lượng tương đương

**Cost-sensitive so với always Quick Review (best constant):**

| Chỉ số | Thay đổi | CI 95% |
|---|---|---|
| J | −4,16 | [−4,43; −3,89] |
| Workload | +9,5 s | |
| Lỗi còn lại | −0,70 | |
| Lỗi critical còn lại | 0,24 so với 0,31 | |

- Oracle đạt J 125,9, nên V5 vẫn còn cách oracle 5,5 [5,3; 5,8].
- **Sweep λ:** với λ ≥ 1,5, cost-sensitive luôn tốt hơn mọi workflow hằng số. Với λ = 1 thì gần như bằng QR (92,53 so với 92,56).

**Quality-constrained (q chính = 7,22 lỗi/ảnh):**
- Workload 113 so với 50 của QR; lỗi còn lại 5,12.
- Vi phạm ràng buộc ở 19,8% số ảnh, và 34,7% số ảnh bị gửi sang Manual.

**Ở cùng mức lỗi còn lại 4,0:**

| Phương án | Workload |
|---|---|
| V5 quality-constrained | 157 s |
| Full Review hằng số | 106 s |
| Targeted theo confidence | 113 s |

→ **V5 kém hơn** ở mức chất lượng tương đương. Đây là kết quả âm, giống trên dev.

## 6. Baseline và ablation

**V4, cùng ảnh và cùng định nghĩa:**

| So sánh | V5 | V4 | Chênh lệch (CI 95%) |
|---|---|---|---|
| Normalized error (MAE) | 0,0923 | 0,0904 | +0,0019 [0,0011; 0,0027] — V5 kém nhẹ |
| Chi phí thao tác chung (MAE) | 25,24 | 25,03 | +0,22 [0,01; 0,42] |
| J của quyết định (cùng cost model) | — | — | −4,16 [−4,43; −3,90] — V5 tốt hơn |

- Số DELETE của V5 tốt hơn V4; số RELABEL kém nhẹ.
- V4 gửi 99,9% ảnh vào QR.
- Các metric riêng của V4 ở P6 (target T2 và cost model của V4) chỉ báo cáo lịch sử, không so sánh trực tiếp.

**Ablation:**
- **Nguồn đếm vật bị sót:** dùng LightGBM thay B1 + B2 làm J tăng +0,62 [0,50; 0,74]. Lựa chọn B1 + B2 đã khóa được xác nhận.
- **Duplicate Rule:** không đánh dấu box tự nhiên nào, nên J giống hệt khi có và khi không có luật. Trên corruption nhân đôi, luật đưa Spearman lên 0,99.
- **Trọng số severity:** gán theo lớp được gán hay theo lớp thật kỳ vọng đều cho MAE của SQS 0,0948; chênh lệch 0,0000.

## 7. Controlled corruption: từng thành phần lỗi

601 ảnh (21.636 biến thể). Bảng dưới là thay đổi ở mức corruption tối đa, đặt cạnh giá trị thật.

| Phép | Effort dự đoán / thật | Thành phần lẽ ra phải tăng: dự đoán / thật | Ghi chú |
|---|---|---|---|
| Thêm box | −0,10 / +0,15 | E[DELETE] +2,1 / +18,1 | Ĝ phình +16,6 nên score giảm; với G cố định thì ρ 0,95 |
| Xóa box | +0,20 / +0,43 | E[ADD] −0,06 / +7,3 | score tăng chỉ vì Ĝ giảm (hiệu ứng mẫu số) |
| Nhân đôi | +0,07 / +0,06 | E[DUP] +7,7 / +7,2 | nhận ra thật, nhờ Duplicate Rule |
| Dịch box | −0,003 / +0,23 | E[RESIZE] −0,02 / +6,0 | không nhận ra |
| Đổi lớp cùng / khác nhóm | ~0 / +0,11 | E[RELABEL] +0,29 và +0,17 / +7,4 | gần như không nhận ra |
| Hỗn hợp | +0,01 / +0,30 | — | |

## 8. Detector yếu (500 ảnh final_test)

**Chất lượng detector:**

| Detector | Recall | F1 |
|---|---|---|
| COCO gốc | 0,37 | 0,51 |
| Đã fine-tune | 0,70 | 0,78 |

**Khác biệt (COCO gốc − fine-tune):**

| Chỉ số | Thật | Dự đoán |
|---|---|---|
| Effort | +0,29 [0,28; 0,31] | +0,12 [0,11; 0,14] |
| ADD | +6,0 | −0,56 |
| J | +74 | — |
| Rủi ro critical | +0,12 | — |
| Tỷ lệ Full Review | 5% → 23% | — |

Kết quả lặp lại đúng như dev (S3).

## 9. Xuất cho P6 và demo case

**File xuất** trong `experiments/v5/p5/`:
- `per_image_final_test.parquet`: effort thật/dự đoán, mức theo hai bộ ngưỡng, quyết định và chế độ con, workload từng workflow, tiết kiệm và tỷ lệ tiết kiệm, rủi ro còn lại, J.
- `boxes_final_test.parquet`: xác suất lỗi từng box và cờ của luật.
- `missing_*_final_test.parquet`: vùng có vật bị sót.
- `demo_cases.json`.

**Demo case** chọn theo quy tắc khai báo trước trong amendment:
- 2 ca khớp nhất và 2 ca lệch nhất (theo sai số effort) mỗi nhóm, cộng 2 ca có route regret lớn nhất.
- Vì các nhóm chồng lên nhau và nhóm Empty có sai số bằng 0, một số ca lặp lại giữa các nhóm.
- Các ca này chỉ để minh họa, không thay cho đánh giá toàn tập.

Checkpoint `checkpoint_after_corruption.joblib` (~590 MB) chỉ dùng để resume và không được commit.

## 10. Kết luận

**Đạt:**
- Tách ảnh tốt/tệ (AUROC 0,97).
- Không phụ thuộc số vật trên ảnh tốt.
- Quyết định cost-sensitive có lợi so với best constant và V4: J −4,2 s.
- Hiệu chỉnh tốt.
- Kết quả final_test ổn định so với dev.

**Chưa đạt, giữ nguyên là kết quả âm:**
- Phản ứng nhân quả với lỗi nhân tạo (dịch box, đổi lớp, thêm box). Xóa box và detector yếu chỉ "đạt" qua Ĝ.
- Ảnh tốt bị đoán effort cao (chỉ 9–41% được đoán Low).
- Ảnh tệ dày đặc bị đoán chi phí thấp.
- Quality-constrained kém baseline ở cùng mức chất lượng.
- Severity relabel chưa phân biệt được lỗi cùng nhóm và khác nhóm.

Future Work không đổi: corruption-aware training, independent visual detector, multi-detector training.
