# ALCE V5: đóng băng nghiên cứu (`v5-research-final`)

- **Ngày:** 2026-12-13.
- **Trạng thái:** trưởng nhóm duyệt v5-qc là phương pháp chính thức. Giai đoạn nghiên cứu kết thúc.
- **Tag git:** `v5-research-final` gắn vào commit `9508e3d`.

## Commit nghiên cứu

| Commit | Nội dung |
|---|---|
| `46d31ea` | P5: đánh giá cuối theo protocol khóa (baseline nghiên cứu) |
| `1ae8224` | Review độc lập và các phân tích khám phá |
| `3a12d2f` | v5-qc, giai đoạn khả thi |
| `9508e3d` | v5-qc: khóa protocol, tích hợp serving, đánh giá một lần trên final_test |

**Giữ lại phần UI dang dở:** nhánh `v5-ui-wip-20261213` lưu toàn bộ giao diện và API đang làm dở trước đợt thiết kế lại. Đây là snapshot, không merge.

## Artifact (không nằm trong git)

| Artifact | Đường dẫn | Ghi chú |
|---|---|---|
| Protocol v5-qc đã khóa | `models/v5/qc/qc_protocol.json` | <ul><li>μ điểm / bảo thủ cho mỗi mục tiêu;</li><li>phương án cố định và phương án Manual tốt nhất;</li><li>menu 513 phương án;</li><li>SHA-256 của config, `locked_protocol.json` và `severity_priors.json`.</li></ul> |
| Pipeline P5 đã khóa | `models/v5/final/` | Đã kiểm 30 hash ở mỗi lần chạy |
| Detector | `models/detector/yolo26s_bdd/` | |
| Kết quả khả thi | `experiments/v5/qc/feasibility.json`, `serving_parity.json` | |
| Kết quả cuối | `experiments/v5/qc_final/final_report.json`, `per_image_final_test.parquet` | Chỉ chạy một lần; lệnh tự từ chối chạy lại |
| P5 | `experiments/v5/p5/` | Baseline nghiên cứu |

**Bản sao lưu:** `E:\alce-backups\v5-research-final-20261213`.
- Gồm 1,5 GB, 503 file: models, experiments, configs, điểm số và bảng supervision đã lưu, cùng cache prediction, manifest và GT.
- Kiểm tra toàn vẹn bằng lệnh `sha256sum -c SHA256SUMS.txt` (đã đạt ngày 2026-12-13).
- Không chép đặc trưng DINOv3 (15 GB), vì tạo lại được bằng lệnh trích đặc trưng trên Kaggle.
- Không chép `.env` hay credential.

## Tái tạo

| Lệnh | Đọc | Kết quả mong đợi |
|---|---|---|
| `alce v5-qc-feasibility` | cal-B, estimator_val | `experiments/v5/qc/feasibility.json` |
| `alce v5-qc-lock` | chỉ cal-B | Protocol trùng bản khóa. Đã chạy lại vào thư mục tạm ngày 2026-12-13: mọi trường trùng, trừ commit và trạng thái cây lúc khóa |
| `alce v5-qc-parity` | estimator_val (40 ảnh) | Phương án trùng 100%; sai lệch ≤ 0,005 s mô phỏng (float16 của B2) |
| `alce v5-qc-final` | final_test | **Không chạy lại.** Lệnh từ chối nếu kết quả đã tồn tại. Kết quả đã lưu là kết quả chính thức |

**Ghi chú về nguồn gốc:**
- Lúc khóa, code v5-qc chưa được commit, nên protocol ghi commit `3a12d2f` kèm danh sách file đang sửa.
- Toàn bộ code đó nằm trong `9508e3d`, và việc chạy lại từ commit này cho protocol trùng khớp.

## Ràng buộc từ nay

- Không đổi μ, menu, model, ngưỡng hay cách đo chất lượng.
- Sản phẩm chỉ đọc protocol đã khóa và các kết quả đã lưu.
- Giây là chi phí mô phỏng, không phải thời gian người đo thật.
- final_test là historical holdout đã dùng lại hai lần (P5, v5-qc).
