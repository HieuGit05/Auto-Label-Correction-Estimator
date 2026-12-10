# ROADMAP — ALCE

Lịch 10 tuần theo `PROJECT_PLAN.md` mục 11.1. Cập nhật bảng khi xong việc.

## Đang ở đâu (10/12/2026)

**Bản đang chạy là V3 hai luồng** (commit `9b6d79c`, 09/12/2026). Hệ thống chọn **AI_ASSISTED**
(kiểm tra + sửa khung YOLO) hoặc **MANUAL** (gán từ đầu) theo chi phí mô phỏng ước tính. Chi tiết
trong `ALCE_ARCHITECTURE_V3.md` và `EXPERIMENT_REPORT_V3.md`.

Pipeline đã **chạy trên dữ liệu thật** (BDD100K đầy đủ, YOLO26s fine-tune, ngưỡng pre-label 0,25,
target, đặc trưng YOLO/thống kê/DINOv3, estimator B4–B7). Dữ liệu và checkpoint nằm ngoài Git.

Vì sao chuyển sang V3: bản ba nhánh theo plan v2.1 (ACCEPT / CORRECTION / MANUAL, gate Jev,
fusion) chọn CORRECTION cho cả 10.000 ảnh final_test, ACCEPT = 0, Jev = 0 (`audit_v3`). Bản này vẫn
chạy lại được bằng `alce serve --legacy`, nhưng chỉ để đối chiếu.

### Kết quả V3 trên final_test (10.000 ảnh, profile `base_v1`)

- Chi phí ALCE 124,82 giây mô phỏng/ảnh, so với 190,53 khi luôn gán từ đầu (tiết kiệm 34,49%).
- **Bằng đúng mốc "luôn AI hỗ trợ"** (tiết kiệm thêm 0%). ALCE chọn 9.991 AI_ASSISTED + 9 MANUAL;
  cả 9 là ca hòa. Bắt được 0/22 ca gán từ đầu rẻ hơn thật. Regret 143 giây tổng.
- Ước lượng tốt: MAE Δ 8,79 giây, Spearman 0,94; MAE chi phí AI hỗ trợ 25,81 giây.
- DINOv3 (B6/B7) không hơn B5 có ý nghĩa (KTC bootstrap chứa 0) mà chậm hơn ~3,5 lần
  (572 so với 151 ms/ảnh trên CPU) → phục vụ bằng **B5**.
- CQR khoảng Δ: phủ 90,75% (mục tiêu 90%), nhóm Khó chỉ 84,44%.

## Các phase của V3

| Phase | Việc | Lệnh | Trạng thái |
|---|---|---|---|
| 0 | Pipeline gốc: prepare, fine-tune YOLO26s, pre-label, target, đặc trưng, B4–B7 | `alce prepare` … `alce train-estimator` | xong, đã chạy thật |
| 1 | Kiểm toán bản ba nhánh: chạy lại quyết định cũ, rò rỉ, bất biến target, ca MANUAL của oracle | `python -m alce.evaluation.audit_v3` | xong |
| 2 | Kiểm tra khung, matching lại 4 tập downstream, thêm `oracle_route_v3` | `python -m alce.evaluation.rematch_v3` | xong |
| 3 | Thực nghiệm hai luồng: 5 ablation đặc trưng, đối thủ C/D/E, chọn trên estimator_val, CQR trên calibration, final_test một lần, chấm lại độc lập, độ nhạy 3 profile | `python -m alce.evaluation.binary_v3 [--limit 150]` | xong |
| 4 | Benchmark một ảnh trên CPU (B5/B6/B7) | `python -m alce.evaluation.benchmark_v3 --device cpu` | xong |
| 5 | Phục vụ: API V3 + `/web/*`, frontend React, dashboard Streamlit (lô ảnh, CVAT, nhập số phút thật), Jev theo yêu cầu | `alce serve --web`, `npm run dev`, `streamlit run dashboard/app.py` | xong code; CVAT và Jev chưa chạy với server/key thật |
| 6 | Test logic: hợp đồng, metamorphic, V3 | `pytest -m "not slow"` | xong (204 passed, 10/12/2026) |

## Bảng tuần (plan 11.1)

| Tuần | Nhiệm vụ | Trạng thái |
|---|---|---|
| 1 | Manifest, class mapping, chia tập | xong; sha256 chia tập đã chốt (`5335b2b`) |
| 2 | Fine-tune YOLO26s | xong (mAP50 0,532) |
| 3 | Pre-label, Hungarian, cost simulator | xong; matching lại ở V3 |
| 4 | Đặc trưng thủ công + DINOv3 global/dense | xong; ngưỡng pre-label 0,25 khóa (`51e3696`) |
| 5 | LightGBM direct / operation-aware, OOF | xong (B4–B7) |
| 6 | Jev benchmark | adapter xong; **chưa** đánh giá ghép cặp, không nằm trong quyết định V3 |
| 7 | Fusion, gate, fallback | code xong cho bản cũ; tắt ở V3 (`fusion_enabled: false`) |
| 8 | CQR, test cuối | xong ở V3 (khoảng Δ, final_test một lần) |
| 9 | Độ nhạy, ablation, domain | xong ở V3 (3 profile, 5 ablation, coverage theo độ khó) |
| 10 | Dashboard, CVAT, tài liệu | dashboard + frontend + tài liệu V3 xong; CVAT cần server thật |

Mốc: **V1** (tuần 5) YOLO26s + đặc trưng + LightGBM + routing · **V2** (tuần 7) Jev + fusion ·
**V3** (tuần 10) hai luồng, đánh giá, demo.

## Việc tiếp theo

1. **Thống nhất với trưởng nhóm**: V3 thay chính thức phần routing của plan v2.1? Nếu có, cập nhật
   `PROJECT_PLAN.md` (mục routing/gate/baseline).
2. **Trình bày kết quả**: ALCE chưa hơn "luôn AI hỗ trợ". Cần nêu rõ lý do (MANUAL hiếm với bảng chi
   phí gốc: 32/10.000 ảnh, trong đó 10 ca hòa) và hướng đi tiếp.
3. **Jev trên web vẫn đề xuất 3 route** (`service/jev.py`: ACCEPT/CORRECTION/MANUAL). Kiểm tra cách ánh
   xạ sang 2 route V3 khi người dùng chọn theo Jev.
4. Đưa các lệnh `*_v3` vào CLI `alce` và ghi `compute_log.jsonl` như các lệnh khác.
5. Báo số ảnh bị sửa đặc trưng do khung lỗi trong cache (`repaired_feature_images` trong report khi
   chạy `--audit-retrain`).
6. CVAT: dựng server (Docker Compose, bản 2.74.1 khớp SDK), thử `alce serve --web --web-cvat` với
   **Dùng dự án thử nghiệm**, tối đa 100 ảnh/lượt.
7. Jev: đặt `TYPESAFE_API_KEY` trong `.env`, kiểm điều khoản gửi ảnh BDD100K, thử `--web-jev`.

## Chưa làm

- Dữ liệu thời gian thao tác thật của người gán nhãn (mọi chi phí hiện là giây mô phỏng; QA coi như
  bằng nhau ở hai nhánh).
- Đánh giá Jev/fusion ghép cặp: gate chốt trên validation, tập hỏi có nhãn chuẩn, log
  latency/chi phí/lỗi, lợi ích tăng thêm theo ngân sách gọi.
- Tập kiểm tra từ detector hoặc miền triển khai khác.
- Bootstrap theo chuyến (hiện theo ảnh, chưa hiệu chỉnh phụ thuộc trong cùng session).
- Từ plan gốc: TTA, detector thứ hai, object-level estimator, gate theo value-of-information,
  API `POST /batch` / `GET /jobs/{id}`, Docker Compose.

## Câu hỏi còn mở

- Có giữ hướng ba nhánh (ACCEPT) cho báo cáo cuối, hay chỉ trình bày V3?
- Quy đổi chi phí gọi Jev sang giây mô phỏng (tạm 0).
- Có chạy thêm profile/kịch bản pre-label nhiễu để tìm vùng MANUAL có lợi không?
