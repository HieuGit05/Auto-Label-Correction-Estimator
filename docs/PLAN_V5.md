# ALCE V5: ước lượng lỗi theo từng đối tượng cho gán nhãn có AI hỗ trợ (Object-centric Visual Error Estimation for AI-assisted Annotation)

## Tiến độ (cập nhật theo từng giai đoạn)

| Giai đoạn | Trạng thái | Ghi chú |
|---|---|---|
| P0 Nền tảng | ✅ Xong | `alce v5-audit` qua (`experiments/v5/audit.json`); V4 sao lưu ở `E:\alce-backups\v4-20261212` + `git stash` |
| P1 Error Supervision + chẩn đoán | ✅ Đã duyệt (workflow v2) | Targets v5-error-supervision-2 (duplicate theo GT, có cross-class), dựng lại 4 split, 0 vi phạm. Workflow v5-workflow-2: một luật phát hiện chung cho mọi workflow, nỗ lực tune trên train, oracle gồm cả Full Review. Kết quả val (λ = 2): best constant = Quick Review J 135,8; oracle 126,0; khoảng cách 9,8. Mô hình cũ giữ làm legacy (Full Review 107,5). Xem `experiments/v5/p1/diagnostics.json` |
| P2 Baseline + pilot DINOv3 | ✅ Đã duyệt | Baseline: `experiments/v5/p2/baselines.json`. Pilot 1.500 ảnh: chọn 1280×720 (B2 recall vật nhỏ +0,019, CI [0,004; 0,034]). Trích toàn bộ 29.861 ảnh trên Kaggle T4 (3 shard, tree hash a2472fcd…), benchmark T4 ~6,2 ảnh/s gồm đọc ảnh, 461 KB bản đồ/ảnh |
| P3 Head A, B1, B2 | ✅ Xong, chờ duyệt | Fit estimator_train, báo cáo estimator_val, CI bootstrap theo group (2.000). A: phân tầng handcrafted, macro AUPRC 0,271 so với flat 0,259 (Δ +0,012, CI [0,005; 0,021]); confidence 0,119. DINOv3 không giữ ở nhánh nào (A Δ +0,006 CI [−0,002; 0,012]; B1 Δ 0,000; B2 Δ −0,008 CI [−0,014; −0,001]). RQ2 (ngân sách 10% diện tích, nhóm R): B1+B2 0,851 so với B1 0,461 (Δ +0,390, CI [0,380; 0,401]); kiểm tra thêm: B2 so với baseline vị trí cố định +0,350 CI [0,335; 0,366]. E[ADD] MAE 2,688 kém LightGBM P2 2,649 (Δ +0,039, CI [0,006; 0,075]). Xem `experiments/v5/p3/ablation.json`, `b2_spatial_prior_check.json` |
| P4 Hiệu chỉnh + Aggregation | ✅ Xong, chờ duyệt | Isotonic fit trên cal-A (1.967 ảnh), tham số kỹ thuật chọn trên cal-B (1.959 ảnh) theo J thực tế: lưới vùng 8, glance 12 s, verify 4 s (biên lưới); q chính = 7,22 lỗi/ảnh (residual của best constant QR trên cal-B). Khóa ở `models/v5/locked_protocol.json`. Trên estimator_val (không độc lập, đã dùng chọn model ở P3): ECE cal-B ≤ 0,011 mọi nhánh; nguồn Missing Count giữ B1+B2 (ΔJ LightGBM − B1+B2 +0,10, CI [−0,04; 0,24]); PQS MAE 0,094, Spearman 0,61; Correction Effort MAE 26,7 s, Spearman 0,74, bias −1,0 CI [−2,1; 0,1]; cost-sensitive J 133,6 so với best constant 135,8 (Δ −2,15, CI [−2,50; −1,81]), oracle 126,0; quality-constrained (q chính) RER 5,12 so với 7,15 nhưng AW 110 so với 50, vi phạm 20%; ở cùng RER thực tế 4,0 cần AW 155 so với full_review 106 / targeted_confidence 112 (V5 kém). V4 cùng định nghĩa: NE MAE V5 0,0944 so với V4 0,0919 (Δ +0,0026 CI [0,0014; 0,0039], V5 kém nhẹ). Recall 10% diện tích: mục kiểm tra hợp nhất 0,855 so với xếp hạng ô P3 0,910 (Δ −0,055). Audit 40 DELETE (đánh giá AI): 15 GT thiếu, 6 trùng, 4 FP thật, 15 không rõ. Chi phí là giây mô phỏng. Xem `experiments/v5/p4/aggregation_report.json` |
| P4.1 Bổ sung trước P5 | ✅ Xong, chờ duyệt | Một vòng mở rộng lưới trên cal-B (khai báo trước): vùng 12, glance 8 s, verify 8 s (verify vẫn ở biên); các workflow hằng số tune lại trên cùng lưới, best constant vẫn là QR. Protocol khóa lại (P4 v2) kèm commit 86734da và SHA-256 artifact. Cost-sensitive J 131,2 so với QR 135,8 (Δ −4,58, CI [−5,06; −4,14]). Quality-constrained giữ là kết quả âm: oracle QC cũng phải dùng Manual 28% vì ràng buộc q theo từng ảnh không đạt được ở ảnh dày; dự đoán residual gần như không lệch (bias QR −0,05). Oracle replacement: B2 count gây phần lớn bias ở Natural Good (59–69%), Dense Good (79–90%), Dense Bad (80–95%); head A gây bias ở Sparse Bad (91–97%). Effort Score (T1 V4, 0–1): MAE 0,094, Spearman 0,62, recall Low 9%, High 37%. Regression to the mean: độ dốc dự đoán/quan sát 0,38 (ADD), 0,35 (DELETE), 0,12 (RELABEL). Corruption dev (600 ảnh, 21.600 biến thể): AUROC tốt/tệ tự nhiên 0,973; lỗi nhân tạo: chỉ DELETE được nhận ra (Spearman 0,98), shift/relabel/add/duplicate không (pooled −0,08) → không đạt 2/4 ngưỡng đề xuất. Xem `experiments/v5/p4_1/` |
| P4.2 Retake alignment | ✅ S0–S5 xong, protocol khóa, chờ review lần cuối trước P5 | Hướng đã duyệt 2026-12-12 (đối chiếu tài liệu retake; Visual Box Verifier DINOv3 cấp box, VLM chỉ là baseline crop; severity áp vào rủi ro; 3 quyết định đầu ra). S0 (`alce v5-retake-diagnostics`, không train, `experiments/v5/p4_2/retake_diagnostics_report.json`): công thức cũ xếp Dense Good trên Sparse Bad ở 96,5% cặp (AUROC 0,035), effort score V5 0,996; cost-sensitive gửi 54% natural_bad sang Quick Review; head A không phản ứng với box dịch (IoU dự đoán 0,81 khi IoU thật 0,22), đổi lớp (p_relabel 0,02→0,04), box giả, box nhân đôi (0 bản sao trong train); bước xóa box tăng score vì Ĝ giảm chứ E[ADD] không tăng; B2 count hiệu chỉnh đúng theo mức dự đoán nhưng chỉ tách ảnh không có vật sót nhóm R ở 0,71–0,72 (kể cả bản DINOv3), hiệu chỉnh lại không giảm bias Natural Good; ngưỡng phân loại chọn trên cal-B (0,28 / 0,59) tăng recall Low 0,09→0,38 (chỉ là phân loại). S1/S2/S2B (`alce v5-retake-alignment`, `experiments/v5/p4_2/retake_alignment_report.json`, estimator_val + 600 ảnh dev corruption, không đọc final_test): verifier DINOv3 (OOF 5 fold theo group) đúng lớp 0,88 trên box GT, AUROC nền 0,86, Spearman IoU 0,65; A+V tăng macro AUPRC +0,013 [0,006; 0,019] (relabel 0,125→0,164), effort MAE và J không đổi; corruption: dịch box ρ −0,10→0,11, đổi lớp khác nhóm 0,29→0,57, box giả −0,96→−0,93; nhưng rủi ro severity dự đoán GIẢM khi đổi lớp (cả cùng và khác nhóm) → A+V không đạt tiêu chí giữ đã khai báo; Duplicate Rule (IoU ≥ 0,95, thiết kế sau khi xem dev) không đánh dấu box tự nhiên nào, box nhân đôi ρ −0,95→0,99, E[DUP] 7,95 so với thực tế 7,43; Hurdle không đạt (presence +0,019 < 0,03; J +0,48 [0,31; 0,67]) → dừng, giữ B2 (kết quả âm); ngưỡng cal-B macro-F1 0,51→0,58 (A). Xóa box / thêm box: score đổi chủ yếu do Ĝ, không do E[ADD] / E[DELETE]. Review S1/S2/S2B (đã duyệt): giữ Duplicate Rule trong pipeline chính (`configs/v5/aggregation.yaml` box_rules, v5-aggregation-3; luật thêm sau khi xem dev, đánh giá lại ở P5); không giữ A+V và Hurdle (artifact giữ nguyên); acceptance trước và sau khi sửa tiêu chí relabel đều lưu trong report. Phân tích giới hạn (`alce v5-limit-analyses`, `limit_analyses_report.json`, offline): xóa box / thêm box / nhân đôi hỏng do E[ADD] / E[DELETE] (oracle E[ADD] hoặc E[DELETE] một mình đưa ρ lên 0,99 / 1,00), chuẩn hóa chỉ che hoặc đảo chiều lỗi; dịch box / đổi lớp cần oracle tử số (E[RESIZE] −0,1 s vs +24 s; E[RELABEL] 0,8 s vs 19 s); trên ảnh tự nhiên oracle G một mình làm MAE tệ hơn (0,094→0,165) vì sai số Ĝ bù sai số tử số. Severity: công thức với đầu vào và trọng số GT khớp target (sai lệch 0); bất nhất định nghĩa: trọng số inference theo lớp được gán (đổi lớp làm mẫu số tăng); phần còn lại là estimator. S3 (`alce v5-weak-detector`, 500 ảnh pilot estimator_val, cùng ảnh): detector COCO gốc recall 0,35 vs 0,69 (F1 0,49 vs 0,78); effort thật +0,30 [0,29; 0,31], dự đoán +0,13 [0,12; 0,14] nhưng E[ADD] giảm (4,9 vs 5,4) khi ADD thật gấp đôi (12,0 vs 5,6), score tăng chủ yếu do Ĝ giảm; Full Review 5%→24%. Review S3 (đã duyệt): không mở thêm bước cải thiện estimator trong V5; Future Work: corruption-aware training, independent visual detector, multi-detector training. Severity theo lớp thật kỳ vọng (`alce v5-severity-weighting`, confusion fit trên estimator_train, smoothing 5; tiêu chí khai báo trước): SQS MAE 0,0957 không đổi, oracle parity 0, nhưng rủi ro severity vẫn giảm khi đổi lớp (−0,070 / −0,049) vì p_relabel của head A yếu → không giữ, protocol dùng trọng số theo lớp được gán (bản mới là ablation P5). S5 Protocol Lock (`alce v5-protocol-lock`, commit c34b208, working tree sạch): chạy lại P4/P4.1 với Duplicate Rule vào `experiments/v5/p5_lock` + `models/v5/final/` (baseline giữ nguyên); per_image val / cal-B và thiết lập khóa giống hệt P4 (chênh 0); corruption: chỉ duplicate (−0,95→0,99) và 21/3.000 biến thể relabel cùng nhóm đổi (cặp box khác lớp cùng nhóm gần trùng thành cùng lớp, luật hợp lệ). Acceptance dev: chính 3/8 đạt (AUROC 0,973; xóa 0,98; nhân đôi 0,99), mục tiêu retake Controlled Corruption chưa đạt (thêm −0,96, dịch −0,10, đổi lớp −0,07 / 0,29, hỗn hợp 0,26); phụ 4/9 đạt; tỷ lệ ảnh tốt đoán Low 9,6% (gốc) / 39,4% (cal-B 0,2821/0,5882). Protocol P5: `configs/v5/p5_evaluation.yaml`, `docs/P5_PROTOCOL.md` (final_test là historical reused holdout). |
| P5 Đánh giá cuối | ✅ Xong, chờ review trước P6 | Một lần chạy theo protocol khóa (`alce v5-final-evaluation`, commit 46d31ea, tree sạch, 30 hash khớp; amendment `configs/v5/p5_amendments.yaml`: empty_predictions, membership/prediction V4 P6, mẫu seed). Rehearsal trên estimator_val tái tạo S5 lock (chênh 0). final_test (historical reused holdout, 10.000 ảnh): AUROC tốt/tệ 0,969 [0,959; 0,978]; Effort Score MAE 0,091, Spearman 0,63; Correction Cost MAE 26,0 s; macro-F1 mức 0,494 (gốc) / 0,572 (cal-B); cost-sensitive J 131,5 vs QR 135,6 (Δ −4,16 [−4,43; −3,89]), oracle 125,9; V4 cùng định nghĩa: NE MAE V5 kém nhẹ (+0,0019 [0,0011; 0,0027]), J V5 tốt hơn (−4,16); quality-constrained kém baseline ở cùng rủi ro (157 s vs full_review 106 s); Duplicate Rule 0 box tự nhiên; LightGBM count J +0,62. Acceptance: 7 đạt / 10 chưa đạt (chính 3/8; trạng thái giống dev); mục tiêu Controlled Corruption chưa đạt; xóa box và detector yếu chỉ đạt qua Ĝ (E[ADD] không tăng). Ảnh tốt đoán Low 9% / 41%. Giây là chi phí mô phỏng. Xem `docs/P5_RESULTS.md`, `experiments/v5/p5/` |
| P6 Demo & CVAT | ✅ Xong (P6.1–P6.5), chờ review giao diện và tích hợp trước P7 | Hướng duyệt 2026-12-12 (Annotation Intelligence Workspace; tái dùng React, FastAPI, CVAT adapter; không train, không đổi model / ngưỡng / policy). P6.1 (commit 36f249f): engine dùng chung `inference_engine.LockedPipeline` (nửa GT-free `predicted_configuration` tách từ `run_configuration`); `alce v5-serving-manifest` (24 file, SHA-256, lưới B2 45×80); `alce v5-serving-parity` trên 40 ảnh final_test: box khớp tuyệt đối, 0 lệch route / quyết định / level; batch GPU khớp P5 (3e-14); từng ảnh lệch ≤ 0,006 s mô phỏng (B2 float32 + làm tròn float16 như offline); detector chạy lại trên CPU khớp cache (7e-4 px), trên GPU lệch tới 2,3 px → API mặc định CPU. P6.2: `alce v5-serve` (`/v5/health`, `/v5/predict`, `/v5/images`, `?evaluation=true` gắn khối GT sau inference, `/v5/demo-cases` thêm sparse_good theo luật P5, `/v5/report`). Rủi ro tồn dư critical không được pipeline khóa dự đoán (null ở Inference Mode). P6.3: frontend Annotation Intelligence Workspace (6 trang, dữ liệu từ API V5 / báo cáo P5; trang V3 giữ code, bỏ khỏi route); ngưỡng tô màu 0,5 chỉ để hiển thị (`configs/v5/serving.yaml`). CVAT: adapter sandbox `alce-sandbox-SIMULATED` (`alce v5-cvat-check`, `v5-cvat-sandbox-schema`, `v5-cvat-round-trip`, endpoint `/v5/cvat/*`); preflight chỉ đọc trên CVAT 2.74.1 local: kết nối, PAT, server/SDK tương thích, quyền sandbox, format import/export đạt; schema `alce_*` chưa áp; chưa tạo task thật. P6.4 (CVAT thật, chỉ sandbox ID 6): schema thêm `alce_check_region` + 22 thuộc tính, label cũ giữ nguyên, áp lần 2 không đổi; task #88 Quick Review, #89 Targeted, #90 Full Review, #91 `ALCE-V5-MANUAL-TECHNICAL-TEST` (fixture kỹ thuật, không phải route, không thuộc kết quả P5); round-trip đạt (lệch góc ≤ 0,005 px, 0 thuộc tính sai, không tạo trùng, export cuối không còn `alce_*`, status / Open in CVAT khớp). Targeted 0 cờ box là do policy: cận trên lợi ích −1,5 s (sửa ≤ 6,5 s < verify 8 s), 0/146.567 box; engine = API = CVAT plan; không thêm cờ. P6.5: smoke 20 ảnh CPU / CUDA đạt (0 lỗi payload, 13/13); latency warm trung vị API 0,37 s CPU / 0,28 s GPU (giờ máy, không phải thời gian gán nhãn); parity chạy lại khớp P6.1; acceptance kỹ thuật 9/9 (`alce v5-p6-acceptance`). Không train, không đổi ngưỡng / cost / severity / policy / kết quả P5. Xem `docs/P6_REPRODUCE.md`, `experiments/v5/p6/` |
| V5-QC Quyết định theo mục tiêu chất lượng | ✅ Xong, khóa và đánh giá một lần | Review độc lập (commit 1ae8224) → khả thi (3a12d2f) → protocol `v5-qc-protocol-1` khóa trên cal-B (`alce v5-qc-lock`, `models/v5/qc/qc_protocol.json`; mục tiêu chính 5%, báo 10% / 2%, μ bảo thủ). Mỗi ảnh chọn 1 trong 513 phương án (duyệt đồng đều / dẫn hướng vùng B2 / Manual) theo argmin W + μR; không train, model và policy P5 giữ nguyên. Serving: khối `quality_constrained` thêm vào payload (khối `decision` P5 giữ nguyên); parity 40 ảnh val: phương án trùng 100%, lệch ≤ 0,0045 s. Đánh giá cuối trên final_test (historical holdout dùng lại, `alce v5-qc-final`): 5%: 169,8 s, lỗi 4,53% (đạt) so với phương án cố định 183,2 s / 4,84% (Δ −13,4 [−14,5; −12,4]), oracle 138,7 s; 10%: 101,0 s / 9,71% so với 114,1 s / 9,73% và chỉ Manual 209,4 s / 9,62%; 2%: 237,7 s / 1,85% so với 286,6 s / 1,75%; policy P5 59 s nhưng lỗi 19,1% (không đạt mục tiêu nào). Thu 30–54% lợi ích oracle. Giây là chi phí mô phỏng. Xem `docs/V5_REVIEW_FINDINGS.md`, `experiments/v5/qc_final/` |
| P7 Báo cáo | ⏸ Tiếp theo: UI, báo cáo, demo (không mở vòng nghiên cứu mới) | |

**Phạm vi:** 2–3 tuần (khoảng 15 ngày làm việc). Qwen3-VL chỉ là baseline tùy chọn. Làm trên nhánh mới tạo từ `dev`, chép sang những phần cần dùng lại.

**Ba đóng góp giữ nguyên:**
- (A) Object-level Error Estimator: ước lượng lỗi của từng pre-label.
- (B) Region-level Missing Object Estimator: ước lượng vật bị bỏ sót theo vùng.
- (C) Error Aggregation Engine: tổng hợp lỗi thành điểm và quyết định workflow.

## 1. Bối cảnh

**Kết quả cũ (đọc từ artifact):**
- **V3:** chọn AI cho 9.991/10.000 ảnh; nhận ra 0/22 ca mà Manual thật sự rẻ hơn; tiết kiệm thêm 0% so với always-AI.
- **V4** (`experiments/v4/p6/P6_REPORT.md`): "Retake NOT MET".
  - MAE effort là 0,0895, so với 0,123 của median, nhưng dự đoán co về giữa.
  - Dense-Good chỉ đúng 2/54 ảnh; nhóm natural_good bị đoán cao hơn thật +0,145.
  - DINOv3 global không giúp; routing vẫn là always-AI.
  - Qwen3-VL-2B + LoRA, thử trên 24 ảnh: Spearman 0,42, khoảng 7 giây/ảnh.

**Hạn chế gốc:**
- Hệ cũ dự đoán một con số cho cả ảnh, nên không biết lỗi nằm ở box nào hay vùng nào.
- Đặc trưng DINOv3 bị gộp toàn ảnh, mất thông tin vị trí.
- Mô hình chi phí trộn thời gian thao tác với rủi ro.
- Không có thành phần nào xác định vị trí vật bị sót.

**Số liệu kiểm chứng trong phiên này** (tập estimator_val, 3.972 ảnh, 73.244 GT, chỉ đọc):

| Kiểm tra | Kết quả | Ý nghĩa cho thiết kế |
|---|---|---|
| GT không ghép được với pre-label (ghép không phân biệt lớp, IoU ≥ 0,2, conf ≥ 0,25) | **28,9%** | ADD là lỗi chủ đạo |
| Recall có xét lớp ở IoU ≥ 0,5 (đếm gộp mọi box, micro) | **0,641** | Khác với R = 0,48 của Ultralytics: con số đó tính trung bình theo lớp (macro) ở điểm vận hành riêng. Các số không mâu thuẫn, nhưng mọi báo cáo phải ghi rõ protocol |
| Tỷ lệ vật bị sót là vật nhỏ (< 32²) | **80%** (16.921/21.195) | Độ phân giải đặc trưng là yếu tố quyết định |
| Vật sót có ứng viên conf 0,05–0,25 với IoU ≥ 0,5 | **42,6%** (cùng lớp: 40,6%); ở IoU ≥ 0,3: 59,1% | Chấm lại ứng viên bao phủ được gần một nửa số vật sót |
| Vật sót **không có ứng viên nào** (IoU < 0,1) | **31,6%** | Cần một estimator dày đặc (dense) cho phần này. Cách hybrid có cơ sở |
| Cặp đã ghép có IoU < 0,85, chia theo kích thước nhỏ / vừa / lớn | **91% / 57% / 17%** (IoU < 0,5: 14% / 4,5% / 1,1%) | Ngưỡng IoU cố định thiên lệch theo kích thước. Với vật nhỏ, độ lệch trung vị là 22% cạnh ngắn, tức chỉ vài pixel. **Chưa có bằng chứng để quy cho nhiễu GT** (BDD không có dữ liệu nhiều người gán cùng ảnh), nên phải xử lý bằng severity liên tục + phân tích độ nhạy |
| Rò rỉ dữ liệu | 0 sha trùng giữa các split. 1 group trải hai split: đó là 4 ảnh `excluded` cố ý tách khỏi final_test. Detector chỉ dùng `detector_train`/`detector_val` (`src/alce/detectors/train.py`). Ngưỡng pre-label 0,25 khớp dữ liệu | Không có rò rỉ. Cần lặp lại kiểm tra trên 4 split ở P0 |

## 2. Tự phản biện và các điều chỉnh

| # | Góp ý | Quyết định |
|---|---|---|
| 1 | Bỏ cổng "mỗi route ≥ 5%" | **Đồng ý.** Phân bố route chỉ là chỉ số chẩn đoán. Cost model khóa trước khi xem phân bố. Bài kiểm tra thật là decision utility so với **best constant policy** (mục 5) |
| 2 | IoU < 0,85 chưa chứng minh là nhiễu GT | **Đồng ý; số liệu cho thấy phụ thuộc kích thước.** Dùng ba đại lượng: (i) severity liên tục theo IoU, (ii) **độ lệch biên chuẩn hóa** = lệch cạnh lớn nhất / cạnh ngắn GT, (iii) độ lệch tuyệt đối theo pixel. Quy tắc "cần RESIZE" dùng tiêu chí kép: lệch cạnh > max(δ_px, δ_rel·cạnh ngắn). Mặc định δ_px = 4, δ_rel = 0,15 là giả định; lưới độ nhạy chạy trên ngưỡng IoU 0,5/0,7/0,85 và δ. Mọi kết quả báo cáo tách theo kích thước |
| 3 | Tổng heatmap Gaussian ≠ số vật | **Đồng ý.** Tách *định vị* khỏi *đếm*. Heatmap tiêu điểm chỉ dùng để gợi ý vùng. Số vật sót tính bằng E[ADD] = Σ p_ứng-viên đã hiệu chỉnh + N̂_không-ứng-viên từ **count head Poisson** riêng. Hai target này rời nhau theo định nghĩa nên không đếm trùng. Density map chuẩn hóa (mỗi vật tổng bằng 1) chỉ là thử nghiệm tùy chọn |
| 4 | Candidate coverage ở P1 | **Đã chạy sơ bộ** (bảng trên). P1 chạy lại trên estimator_train/val theo lớp, kích thước, ngày/đêm. Quy tắc chọn đặt trước: thành phần dense chỉ được giữ nếu tăng recall trên tập **không có ứng viên** với CI > 0; nếu không thì dùng candidate + count head |
| 5 | Pilot độ phân giải đo cả hai head, nhất là vật nhỏ | **Đồng ý.** Pilot so 640×352 với 1280×720 (độ phân giải gốc, patch 16 px) trên cùng 1.500 ảnh. Metric: AUPRC lỗi định vị cho box nhỏ và recall vật sót nhỏ. Vì 80% vật sót là vật nhỏ, dự đoán là cần 1280, nhưng phải đo mới kết luận |
| 6 | Tách các khái niệm chi phí | **Đồng ý.** Có 4 đại lượng riêng (mục 4.3). Chỉ "Annotation Workload" mang đơn vị giây mô phỏng. Hàm mục tiêu quyết định là một hàm tiện ích, không gọi là thời gian |
| 7 | Nhất quán và rò rỉ | **Đã kiểm sơ bộ** (bảng trên). P0 chạy lại đầy đủ, ghi vào `audit.json` |
| 8 | Làm MLP/LightGBM trước | **Đồng ý.** Set Transformer chỉ thêm khi phân tích lỗi cho thấy lỗi trùng hoặc lỗi theo ngữ cảnh còn yếu. Cho đến lúc đó, đặc trưng quan hệ giữa các box (IoU với lân cận, box cùng lớp chồng lên nhau) tính thủ công |
| 9 | Primary metric + bootstrap theo RQ | Mục 5 |
| 10 | Tính khả thi trên Kaggle | **Tự phản biện:** GroupKFold 5 fold cho head neural là không cần. Aggregation là tất định, và đã có split `calibration` riêng, nên không cần OOF. Dùng: train → chọn trên `estimator_val` → hiệu chỉnh trên `calibration` → test. Cache cho từng box là nhỏ (mục 6) |

**Phản biện thêm của tôi:**
- Giả định "Manual và Full Review phát hiện 100% lỗi" thiên vị cho hai workflow này. Phải ghi rõ và có tham số để chạy độ nhạy.
- λ (đổi rủi ro thành chi phí) là một **phán đoán giá trị**, nên báo cáo đường Pareto workload–rủi ro chứ không chỉ một điểm.
- Pre-label đã lưu đến conf 0,05 rất có giá trị, vì ứng viên vừa phục vụ head B vừa là đặc trưng ngữ cảnh cho head A.

## 3. Những gì giữ lại (đã xác minh trên local + Kaggle CLI)

- **Dữ liệu:**
  - BDD100K có trên Kaggle (`solesensei/solesensei_bdd100k`) và ở local.
  - Manifest + chia tập (sha `79ac74fd…`, 6 split + 4 ảnh excluded).
  - `ground_truth.parquet` (1.472.397 box).
- **Detector:**
  - `best.pt` của YOLO26s chỉ có trong output kernel `ngtrungh2005/detector-finetune`. **Phải tải về ở P0.** Dataset `alce-weights` chỉ chứa `yolo26s.pt` gốc.
  - Không train lại, không chạy lại YOLO: pre-label đến conf 0,05 đã có cho 4 split (318.778 / 106.225 / 105.740 / 268.100 box).
- **DINOv3 ViT-S/16:** dataset private `alce-v4-dinov3-weights`; loader và tiền xử lý ở `src/alce/features/dinov3.py`.
- **Code dùng lại:**
  - `src/alce/matching/{hungarian,iou,taxonomy}.py` (`assign_with_dummies` hỗ trợ cả `require_same_class`).
  - `estimators/probability_calibration.py` (isotonic), `estimators/uncertainty.py` (CQR).
  - `evaluation/{bootstrap,risk_coverage,metrics}.py`.
  - `annotation/cvat_adapter.py`, `service/`, `frontend/`, mẫu runner `kaggle/remote_v4.py`.
- **Chép từ V4 (untracked):** `targets_v4/corruption.py`, `data_v4/challenge.py`, challenge membership `experiments/v4/p6/challenge_membership.parquet`. Kết quả V4 P6 giữ làm mốc so sánh.
- **Bỏ:**
  - LightGBM cấp ảnh làm mô hình chính (chỉ giữ làm baseline đếm).
  - Pipeline LoRA Qwen.
  - Cache DINOv3 global/dense của V3.
  - `alce-feat-v1-shard1` (thuộc plan v1, khác split).

## 4. Kiến trúc cuối cùng

```
Ảnh + pre-label (conf ≥ 0,25) + ứng viên (0,05 ≤ conf < 0,25)
                 │
     DINOv3 ViT-S/16 đóng băng → bản đồ patch (độ phân giải chốt ở pilot P2)
                 │
   ┌─────────────┴──────────────────────────────┐
(A) Object Error Estimator             (B) Missing Object Estimator (hybrid)
 đặc trưng / box: conf, lớp, hình học,   B1 Candidate rescorer: mỗi ứng viên không
 quan hệ lân cận (IoU, trùng cùng lớp),     trùng pre-label → p(là vật sót thật), cùng
 RoIAlign DINOv3 (box + vành ngữ cảnh,      kiểu đặc trưng với A
 PCA fit trên train)                     B2 Uncovered-region estimator: bản đồ patch +
 mô hình: LightGBM → MLP                    mask pre-label/ứng viên → (i) heatmap tiêu
 đầu ra: p_delete, p_duplicate,             điểm để gợi ý vùng, (ii) count head Poisson
 p_relabel + phân phối lớp, IoU dự đoán     cho N_sót nhóm R (bắt buộc cả hai)
 → p_resize, severity
   └─────────────┬──────────────────────────────┘
                 ▼  hiệu chỉnh isotonic (nửa A của calibration)
(C) Error Aggregation Engine (tất định)
   E[lỗi theo loại] → PQS → Correction Cost → Workload / Residual Risk của từng workflow
   → Decision Objective → Quick Review / Targeted Correction / Manual + danh sách mục cần xem
                 ▼
CVAT task (box bị gắn cờ, tag vùng gợi ý) · API · giao diện
```

### 4.1 Nhãn huấn luyện (chỉ offline, khớp với GT trên `estimator_train`)

- **Ghép operation:** dùng `assign_with_dummies` với cấu hình hiện có (IoU tối thiểu 0,2, phạt lớp 0,1). F1/recall dùng protocol riêng: có xét lớp, IoU ≥ 0,5.
- **Box không ghép được → DELETE.** Thêm cờ DUPLICATE nếu box đó có IoU ≥ 0,5 với một box cùng lớp đã ghép được.
- **Box ghép được:** IoU, độ lệch biên chuẩn hóa, độ lệch pixel, đúng/sai lớp. Nhãn RESIZE dùng tiêu chí kép ở mục 2 #2.
- **Ứng viên:** nhãn dương nếu ghép được (IoU ≥ 0,5) với một GT bị sót. Mỗi GT chỉ gán cho một ứng viên (Hungarian), không đếm trùng.
- **GT bị sót không có ứng viên:** dùng cho target đếm của B2 và tâm heatmap.

### 4.1b Chia target vật bị sót giữa B1 và B2 (phủ hết, không trùng)

**Tiền xử lý ứng viên** (giống nhau khi train và khi inference):
- Bỏ các ứng viên có IoU ≥ 0,5 với một pre-label: đây là box trùng của detector, không phải gợi ý vật bị sót.
- NMS không phân lớp ở IoU 0,6 giữa các ứng viên còn lại. Số box bị NMS loại được giữ làm đặc trưng.

**Chia target:** mỗi GT bị sót (không ghép được với pre-label) thuộc **đúng một** trong hai nhóm.
- **Nhóm C → target dương của B1:** GT ghép Hungarian một-một với một ứng viên, IoU ≥ τ_c (mặc định 0,5). Mỗi GT có tối đa một ứng viên dương.
- **Nhóm R → target của B2:** mọi GT bị sót còn lại, *gồm cả nhóm trung gian* (ứng viên tốt nhất có 0,1 ≤ IoU < τ_c) và nhóm không có ứng viên.
  - B2 nhận *tất cả* ứng viên làm kênh đầu vào, nhưng chỉ học nhóm R.
  - Trong báo cáo, nhóm R tách thành "trung gian" và "không ứng viên".
  - Độ nhạy chạy với τ_c ∈ {0,3; 0,5}.

**Đếm khi inference:** E[ADD] = Σ p_B1 + N̂_B2.
- Hai target rời nhau theo cấu trúc, nên trong kỳ vọng không có đếm trùng.
- N̂_B2 lấy từ count head (Poisson), không lấy tổng heatmap.

**Gộp vùng khi inference:**
- Peak của B2 nằm trong một ứng viên B1 đã gắn cờ thì gộp thành **một** mục kiểm tra, tính chi phí xem một lần.
- Các peak B2 cách nhau dưới r thì NMS lại.
- Khối lượng đếm của B2 *không* rơi vào vùng nào bị gắn cờ được coi là chỉ phát hiện được với xác suất d_glance.

**Golden test:**
- Một GT có ứng viên IoU 0,6 → chỉ thuộc C.
- IoU 0,3 → chỉ thuộc R.
- Hai ứng viên chồng lên cùng một GT → sau NMS còn một.
- Peak B2 nằm trong box B1 → một mục kiểm tra.
- Tổng |C| + |R| = số GT bị sót.

### 4.1c Xác suất lỗi nhất quán cho mỗi pre-label

Cấu trúc phân cấp, các nhánh loại trừ nhau. Mọi nhánh đều được hiệu chỉnh (isotonic) trên đúng tập con điều kiện của nó.

- **p_del = P(box cần xóa)**, train trên mọi pre-label.
  - p_dup = P(trùng | xóa) chỉ để giải thích. **Chi phí DUPLICATE gộp vào DELETE, không tính thêm.**
- **p_rs|k = P(cần RESIZE | giữ box)** và **p_rl|k = P(cần RELABEL | giữ box)**: chỉ train và hiệu chỉnh trên các box đã ghép được với GT.
- **Chi phí kỳ vọng của một box:**
  p_del·c_del + (1−p_del)·[p_rs|k·c_rs + p_rl|k·c_rl]
  Box gần chắc chắn bị xóa thì gần như không mang chi phí RESIZE/RELABEL.
- **Số GT ước tính:** Ĝ = P − Σp_del + E[ADD].
- **Golden test:**
  - p_del = 1 → chi phí RESIZE/RELABEL = 0.
  - Box trùng chỉ tính một lần DELETE.
  - E[số lỗi] luôn nằm trong [0, P + E[ADD]].

### 4.2 PQS
PQS = 1 − E_norm, với E_norm theo công thức T2 của V4 (lỗi có trọng số chia cho tổng GT có trọng số + FP), tính từ giá trị kỳ vọng. Dùng lại golden test của V4 cho phiên bản tính từ GT.

### 4.3 Bốn đại lượng tách biệt

| Đại lượng | Định nghĩa | Đơn vị |
|---|---|---|
| **Correction Cost (CC)** | Tổng thời gian thao tác để sửa *tất cả* lỗi: Σ đơn giá(ADD/DELETE/RESIZE/RELABEL) | giây mô phỏng |
| **Annotation Workload (AW_w)** | Thời gian người gán nhãn thực sự bỏ ra trong workflow w: xem + kiểm + sửa những lỗi *phát hiện được* | giây mô phỏng |
| **Residual Error Risk (RER_w)** | Lỗi còn lại sau workflow w: số lỗi có trọng số; báo cáo riêng số critical miss | số lỗi |
| **Decision Objective (J_w)** | J_w = AW_w + λ · CC(lỗi còn sót của w). λ là trọng số rework/rủi ro. **Không phải thời gian** | đơn vị tiện ích |

### 4.4 Giả định workflow (tham số trong `configs/v5/workflow.yaml`, có lưới độ nhạy)

- **Quick Review:** t_glance + t_quick·P. Lỗi không gắn cờ được phát hiện với xác suất d_glance, theo kích thước: mặc định 0,5 cho vật vừa/lớn và 0,1 cho vật nhỏ; độ nhạy 0 / mặc định / gấp đôi.
- **Targeted Correction:** Quick Review + kiểm từng mục bị gắn cờ (box hoặc vùng) với t_verify (vùng: t_region), phát hiện với xác suất d_inspect (mặc định 1, độ nhạy 0,9). Lỗi không gắn cờ chỉ được phát hiện với xác suất d_glance.
- **Suy ra quy tắc gắn cờ từ J.** Xét một mục có xác suất lỗi p và chi phí sửa c. Lỗi được phát hiện thì tốn c; lỗi lọt qua bị tính λ·c vào J.
  - Không gắn cờ: E[J] = p·[d_g·c + (1−d_g)·λ·c].
  - Gắn cờ: E[J] = t_v + p·[d_i·c + (1−d_i)·λ·c].
  - Do đó **gắn cờ ⇔ t_v < p·c·(λ−1)·(d_i − d_g)**. Điều kiện cần là λ > 1 và d_i > d_g. Với box, c là chi phí kỳ vọng theo mục 4.1c, khi đó p·c được thay bằng chi phí lỗi kỳ vọng.
  - Với vùng B2: thay p·c bằng n̂_vùng·t_create và t_v bằng t_region.
  - Vì J là tuyến tính nên tổng J của ảnh bằng tổng J của từng mục cộng phần cố định.
- **Quick Review là Targeted với tập cờ rỗng.** Để hai route không trùng nhau trong mô hình, Targeted cộng thêm phí mở task t_setup (độ nhạy 0 / 5 / 10 giây). Route QR khi tổng lợi ích của các cờ không vượt t_setup.
- **Golden test tính tay:** các trường hợp biên p = 0, p = 1, d_i = d_g (không bao giờ gắn cờ), λ = 1 (không bao giờ gắn cờ), mục vùng có n̂ > 1; J của ảnh bằng tổng J của từng mục; chọn QR / Targeted / Manual trong 3 ảnh mẫu đã biết đáp án.
- **Manual:** t_scan + t_create·Ĝ; giả định phát hiện đủ (RER = 0, ghi rõ là cận dưới). Độ nhạy: annotator vẫn sót d_manual_miss vật nhỏ.
- **Full Review** (baseline của V3): xem mọi box + quét kỹ, d = 1. Giả định này thiên vị cho Full Review.
- **Giả định mô phỏng của base profile (đã duyệt tạm, CHƯA được xác nhận bằng dữ liệu người thật):** anchor phát hiện 10% lỗi vật nhỏ / 50% lỗi vật vừa-lớn (liếc 3 s, quick check 0,5 s), λ = 2, đơn giá profile base_v1, dung sai RESIZE 4 px / 15%. Mọi báo cáo phải ghi rõ đây là giả định; độ nhạy (anchor, λ, profile, setup, vùng) luôn đi kèm. Không chỉnh tham số để ép V5 thắng hay để ép route xuất hiện.
- **Cập nhật sau review P1 (workflow v2, đã thay giả định d = 1 ở trên):** mọi workflow = search + verification + correction + residual. Một luật phát hiện chung: P(tìm thấy) = 1 − exp(−nỗ lực/τ_kích thước), nỗ lực tìm = giây / tỷ lệ diện tích được tìm, nỗ lực kiểm box = giây. τ suy ra từ anchor (liếc 3 s, quick check 0,5 s → 10% nhỏ, 50% vừa/lớn). Nỗ lực (glance, full scan, verify) của từng workflow tune trên estimator_train để tối thiểu J của chính nó. Oracle xét cả 4 workflow. Mô hình cũ giữ là `legacy_ideal_review` (cận lý tưởng), `perfect` là cận suy biến; cả hai chỉ dùng để so sánh / độ nhạy.
- **Đơn giá:** fast/base/careful trong `configs/cost_profiles.yaml`, ghi nguồn tài liệu: extreme clicking ~7 giây/box, cách truyền thống 25–35 giây, xác minh ~1,6 giây.
- **Chấm điểm:** chi phí và rủi ro *thực hiện được* luôn tính lại bằng GT, với cờ do mô hình sinh. Oracle dùng cờ hoàn hảo.

## 5. Research questions, metric chính, so sánh

Mọi CI là bootstrap ghép cặp theo `group_id`: 2.000 lần lặp, seed 42, CI 95%. Metric chính khai báo trước; metric phụ là khám phá. Mỗi RQ có một so sánh chính, nên không cần hiệu chỉnh đa so sánh cho phần chính.

| RQ | Metric chính | So sánh chính (Δ ghép cặp) | Metric phụ |
|---|---|---|---|
| RQ1 Object estimator | AUPRC macro trên các loại lỗi {DELETE, RELABEL, RESIZE nghiêm trọng (IoU < 0,5), DUPLICATE} | A tốt nhất − LightGBM thủ công (kiểu MetaDetect, không DINO) | AUROC, ECE, Spearman của IoU dự đoán, tách theo lớp và kích thước; so với chỉ dùng confidence |
| RQ2 Missing estimator | **Recall vật sót ở ngân sách diện tích kiểm tra 10% ảnh.** Các mục (box B1 + vùng B2) xếp theo điểm/diện tích, cộng dồn đến khi tổng diện tích hợp đạt 10%. "Trúng" = tâm GT nằm trong vùng đã kiểm | B1 + B2 − B1 riêng (đo trên nhóm R); B1 − xếp hạng ứng viên theo conf thô | Đường recall theo diện tích 2/5/10/20% và AUC của nó; recall@k mục (k = 3, 5); precision vùng; MAE E[ADD] so với LightGBM đếm V4 và so với tổng heatmap; tách theo nhóm C / trung gian / không ứng viên và theo kích thước |
| RQ3 DINOv3 | Δ AUPRC (RQ1) và Δ recall@5 (RQ2) | Có − không có DINO, cùng ngân sách | Độ trễ, độ phân giải 640 so với 1280 |
| RQ4 Aggregation + quyết định | J trung bình mỗi ảnh (profile base, λ = 2) | V5 − **best constant policy** (chọn trên estimator_val trong {luôn QR, luôn Targeted với cờ theo conf, luôn Manual, luôn Full Review}) | AW và RER tách riêng; Pareto theo λ; tỷ lệ bắt lỗi theo ngân sách kiểm; khoảng cách tới oracle; regret; PQS MAE/Spearman; phân bố route (chỉ để chẩn đoán); dense-good/sparse-bad so với V4 |
| RQ4b Quality-constrained policy | AW trung bình mỗi ảnh tại các giới hạn residual R đã khai báo trước | V5 quality-constrained − **best constant đạt cùng giới hạn** (workflow + mức nỗ lực rẻ nhất có residual trung bình ≤ R, chọn trên estimator_val) | Residual thực hiện được và tỷ lệ ảnh vượt giới hạn; **critical missing errors** (pedestrian/rider bị sót còn lại) báo cáo riêng; so với cost-sensitive policy (RQ4) |

## 6. Khả thi trên Kaggle

*Ước tính, đo lại ở pilot; kiểm tra quota hiện tại ở P0.*

- **Backbone:** ViT-S/16 đóng băng, fp16. Ở 1280×720 có 3.600 token/ảnh; khoảng 30k ảnh downstream, ước tính chạy dưới 1 giờ trên T4.
- **Cache theo box:** khoảng 27 box/ảnh (pre-label + ứng viên) × (384 + 384) × fp16 ≈ 40 KB/ảnh, tổng khoảng 1,2 GB. Head A và B1 train được trên CPU local.
- **Cache cho B2:** bản đồ PCA-64 (PCA fit trên train) ở 1280 ≈ 460 KB/ảnh, khoảng 14 GB, chia dataset theo split. Phương án dự phòng: chạy backbone trực tiếp trong lúc train nếu throughput đủ.
- **Phân chia dữ liệu:** train `estimator_train`, chọn trên `estimator_val`. `calibration` chia đôi theo group: nửa A cho isotonic, nửa B cho CQR/đánh giá hiệu chỉnh. `final_test` chạy một lần (đã dùng ở V3/V4: gọi là reused holdout).
- **Lịch chạy:** ghi theo phần, `--resume-from`, `--time-limit-hours`.

**Bắt buộc (M):**
- M1: target + workflow + chẩn đoán oracle + candidate coverage.
- M2: pilot độ phân giải.
- M3: head A (conf → LightGBM → +DINO).
- M4: head B1 + **B2 đầy đủ**: heatmap định vị vùng + count head. Bắt buộc, vì đóng góp (B) phải xác định được vùng chứ không chỉ đếm.
- M5: aggregation so với best constant.
- M6: final test + so sánh challenge V4.
- M7: độ nhạy (profile, λ, δ / τ, d_glance).

**Tùy chọn (O), chỉ khi kịp:**
- MLP trên RoI (nếu LightGBM + PCA chưa đủ).
- Set Transformer.
- Density map chuẩn hóa.
- ViT-B/16.
- Thí nghiệm sinh lỗi có kiểm soát.
- Qwen3-VL zero-shot verifier khoảng 300 crop.
- Khoảng CQR.

## 7. Các giai đoạn và tiêu chí chấp nhận

| Giai đoạn (ngày) | Việc | Đầu ra | Tiêu chí chấp nhận |
|---|---|---|---|
| **P0 Nền tảng** (1) | Sao lưu V4 (zip untracked + `git diff` ra ngoài repo); nhánh `v5` từ `dev`; chép module V4 cần dùng; tải `best.pt` và kiểm sha `44a4b2e0…`; kiểm hash split/prediction/GT; kiểm rò rỉ trên 4 split; kiểm quota Kaggle | `experiments/v5/audit.json` | Hash khớp; 0 trùng sha/group giữa các split (trừ excluded); `pytest -m "not slow"` qua |
| **P1 Error Supervision Dataset + workflow + chẩn đoán** (2–3) | `object_targets` sinh **Error Supervision Dataset** cho 4 split downstream, gồm 3 bảng: (i) mỗi pre-label (p_del / p_dup / resize / relabel, IoU, độ lệch biên, độ lệch pixel); (ii) mỗi ứng viên sau tiền xử lý (nhãn B1); (iii) mỗi GT bị sót (nhóm C / trung gian / không ứng viên, kích thước, lớp, tâm). Kèm `workflow_cost`, quy tắc gắn cờ, PQS, golden test (mục 4.1b, 4.1c, 4.4). Chẩn đoán: candidate coverage; IoU / độ lệch biên theo lớp × kích thước × ngày/đêm; oracle (AW, RER, J theo route và λ; best constant) — chỉ báo cáo | `data/derived/v5/error_supervision/<split>/*.parquet`, `configs/v5/{targets,workflow}.yaml` (bản nháp, khóa sau khi duyệt), `experiments/v5/p1/diagnostics.json` + bảng tóm tắt | Golden test + kiểm tra đẳng thức (G = P − D + A, M = P − D, \|C\| + \|R\| = số GT bị sót) qua 100%; ruff + pytest qua. **DỪNG: trưởng nhóm duyệt dataset, coverage, workflow cost, oracle trước P2** |
| **P2 Đặc trưng + pilot + baseline** (3–5) | Pilot trên Kaggle trước: DINOv3 ở 640 và 1280 trên 1.500 ảnh, **đo throughput (ảnh/giây), VRAM đỉnh, dung lượng cache/ảnh** cùng metric A/B cho vật nhỏ. Sau đó mới chốt độ phân giải, cách cache, ngân sách train và trích toàn bộ. Baseline: conf, LightGBM thủ công, ứng viên theo conf, LightGBM đếm V4 | `p2/resolution_pilot.json` (gồm throughput / VRAM / storage), cache, `p2/baselines.json` | Ngân sách train chỉ xác nhận sau khi có số đo thật; test feature parity; test chặn truy cập GT; quyết định độ phân giải theo metric đã khai báo |
| **P3 Head A và B** (5–8) | LightGBM ± DINO RoI cho A và B1; **B2 đầy đủ: heatmap tiêu điểm + count head Poisson**; (O) MLP | `models/v5/heads/`, `p3/ablation.json` | Báo cáo RQ1–RQ3 trên `estimator_val` với CI. DINO chỉ được giữ nếu Δ chính có CI > 0. B2 luôn có mặt trong hệ (đóng góp bắt buộc); hiệu quả tăng thêm so với B1 được báo cáo trung thực dù âm hay dương |
| **P4 Hiệu chỉnh + Aggregation** (9–10) | Isotonic (cal-A); ECE trên cal-B; tính E[lỗi], PQS, CC, AW, RER, J; route; chọn best constant trên `estimator_val`. Hai policy song song: (i) **cost-sensitive** (min J, giữ nguyên làm đối chứng); (ii) **quality-constrained**: mỗi ảnh chọn workflow có AW dự đoán thấp nhất trong số các workflow có residual risk dự đoán ≤ R (không có workflow nào đạt → workflow có residual dự đoán thấp nhất). Lưới R khai báo trước (ví dụ 1 / 2 / 4 / 8 lỗi mỗi ảnh); critical missing errors báo cáo riêng | `models/v5/locked_protocol.json` | RQ4 và RQ4b trên `estimator_val`: ΔJ và ΔAW tại từng R so với best constant kèm CI, bất kể dấu; tỷ lệ vi phạm giới hạn; khóa mọi thứ trước test |
| **P5 Đánh giá cuối** (11–12) | `final_test` một lần; challenge V4 (dense_good, sparse_bad…); độ nhạy M7; (O) Qwen3-VL, sinh lỗi có kiểm soát | `experiments/v5/final/report.json` | Mọi số đọc từ artifact; không chỉnh gì sau khi xem test |
| **P6 Demo** (13–14) | API `/predict`: box gắn cờ, vùng nghi sót, PQS, CC, AW/RER từng workflow, route + lý do; overlay trên giao diện; CVAT task Targeted kèm tag vùng; mọi route cần QA | API, giao diện, log CVAT | Smoke end-to-end 20 ảnh fixture; CVAT thật hoặc mock (ghi rõ là mock) |
| **P7 Báo cáo** (15) | Báo cáo RQ1–RQ4 (kể cả kết quả âm), cập nhật CLAUDE.md / ROADMAP, kịch bản demo | Báo cáo V5 | Không có tuyên bố nào thiếu bằng chứng |

## 8. Tổ chức code (theo CLAUDE.md: tên đầy đủ, tiếng Anh, đường dẫn qua `resolve_path`)

- **Config:** `configs/v5/{targets,features,heads,workflow}.yaml`.
- **`src/alce/object_errors/`:**
  - `object_targets.py`, `candidate_coverage.py`, `workflow_cost.py`, `quality_score.py`;
  - `patch_features.py` (dùng loader của `features/dinov3.py`), `box_features.py`;
  - `object_error_estimator.py`, `candidate_rescorer.py`, `uncovered_count_estimator.py`;
  - `aggregation_engine.py`, `decision.py`, `evaluation.py`.
- **Lệnh CLI:** `alce v5-audit`, `v5-build-object-targets`, `v5-diagnose`, `v5-extract-patch-features --shard i/N`, `v5-train-heads`, `v5-calibrate`, `v5-evaluate`, `v5-serve`. Tất cả ghi `compute_log.jsonl` và chạy tiếp được khi bị ngắt.
- **Test:** `tests/v5/` gồm golden target, công thức workflow (tính tay), cấm truy cập GT, feature parity, head chạy trên tensor giả. Test cần torch đánh dấu `slow`.

## 9. Kiểm chứng tổng thể
1. Sau mỗi giai đoạn: `ruff format . ; ruff check . ; pytest -m "not slow"`.
2. P1: `experiments/v5/p1/diagnostics.json` (coverage, IoU theo kích thước, oracle).
3. P3–P4: bảng RQ1–RQ4 với Δ và CI ghép cặp.
4. P5: `final/report.json` + so sánh challenge với V4.
5. P6: `alce v5-serve` + frontend trên 1 ảnh BDD và 1 ảnh tải lên; CVAT round-trip (thật hoặc mock).

## 9b. Phạm vi thực hiện ngay sau khi duyệt
Chỉ làm P0 và P1, rồi **dừng lại** để trưởng nhóm kiểm tra Error Supervision Dataset, candidate coverage, workflow cost và oracle diagnostics. P0–P1 chạy hoàn toàn trên local CPU, dùng prediction và GT đã có, không cần Kaggle.

Trình tự P0:
1. Sao lưu V4 ra ngoài repo: zip các file untracked và `git diff`.
2. `git stash push -u` để giữ thay đổi V4.
3. `git switch -c v5 dev`.
4. Chép các module V4 cần dùng sang.

### Yêu cầu bổ sung cho P0–P1 (đã chốt)
- **Phân biệt số object bị lỗi với số thao tác sửa.** Một box có thể vừa RESIZE vừa RELABEL: tính 1 object lỗi nhưng 2 thao tác. Bảng phân phối báo cáo cả hai.
- **Candidate coverage báo cáo trước và sau tiền xử lý.** Trước: mọi ứng viên 0,05–0,25. Sau: đã bỏ ứng viên trùng pre-label và đã chạy NMS. Báo cáo số vật sót bị mất do lọc.
- **Chẩn đoán dùng để chọn phương pháp chỉ chạy trên `estimator_train` / `estimator_val`.** `calibration` / `final_test` chỉ được sinh bảng supervision (để dùng về sau), không tính thống kê để chỉnh phương pháp, và không in ra thống kê của final_test.
- **Trực quan hóa:** khoảng 20 ảnh từ `estimator_val`, vẽ pre-label tô màu theo loại lỗi, GT bị sót theo nhóm C / trung gian / không ứng viên, và ứng viên trước/sau lọc. Lưu vào `experiments/v5/p1/pictures/`.
- **Bảo toàn toàn bộ artifact V3/V4** (`data/`, `models/`, `experiments/v3*`, `experiments/v4`): chỉ đọc. Ghi mới vào `data/derived/v5`, `experiments/v5`. Không train lại YOLO26s. Không trích đặc trưng quy mô lớn, không train model.

## 10. Việc người dùng cần làm
- Chạy, hoặc cho phép đẩy, notebook Kaggle bằng tài khoản của mình; kiểm tra quota GPU tuần.
- Cuối P1: duyệt giả định workflow (d_glance, λ, δ_px / δ_rel, đơn giá) cùng mentor.
- Dựng CVAT nếu muốn round-trip thật.
