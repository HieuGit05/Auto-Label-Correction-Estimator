# CLAUDE.md — ALCE (Auto-Label Correction Estimator)

**Bản đang chạy: V3 hai luồng** (commit `9b6d79c`, 09/12/2026). Với mỗi ảnh BDD100K: YOLO26s (fine-tune trên BDD, ngưỡng pre-label 0,25) sinh pre-label → đặc trưng YOLO + thống kê ảnh → LightGBM **B5** đoán số thao tác ADD/DELETE/RESIZE/RELABEL và chất lượng → bộ mô phỏng tính `C_AI` và `C_MANUAL` → chọn bên rẻ hơn: **AI_ASSISTED** (kiểm tra + sửa khung YOLO) hoặc **MANUAL** (gán từ đầu); hòa → MANUAL → CVAT adapter tạo task. Jev và fusion **không** vào quyết định V3 (chỉ xem tham khảo trên web khi người dùng bấm). **Không dùng người thật**: mọi thời gian là giây mô phỏng từ GT, không phải thời gian đo.

Bản ba luồng cũ (ACCEPT / CORRECTION / MANUAL, gate Jev, fusion, plan v2.1) vẫn còn trong code và chạy lại được (`alce serve --legacy`, các lệnh `alce tune-gate/calibrate/evaluate/decide`), nhưng chỉ là lịch sử: trên final_test nó chọn CORRECTION cho cả 10.000 ảnh.

Nguồn sự thật:

- V3: `ALCE_ARCHITECTURE_V3.md` (luồng, chi phí, oracle, API) và `EXPERIMENT_REPORT_V3.md` (thiết lập, kết quả, lệnh chạy lại).
- Pipeline gốc (prepare → detector → target → đặc trưng → estimator, CVAT): `PROJECT_PLAN.md` (plan v2.0/v2.1; taxonomy mục 4, quy trình mục 7, CVAT mục 9, cấu trúc mục 10). Phần routing ba nhánh trong plan đã được V3 thay.
- Tiến độ: `docs/ROADMAP.md`. Code plan v1 (Student, VLM teacher, pilot đo thời gian): tag git `plan-v1-final`.

## Cấu trúc
```
configs/        dataset, detector, dinov3, matching, cost_profiles, estimator, routing, jev, cvat, paths,
                web (ngưỡng độ khó theo mật độ)
src/alce/
  data/         đọc nhãn BDD, prepare (manifest + GT sạch), splits (nhóm theo session + hash), schema
  detectors/    train (xuất dataset YOLO, fine-tune, đánh giá), infer (pre-label -> parquet theo phần)
  matching/     iou, hungarian (gán có dummy), taxonomy (ADD/DELETE/RESIZE/RELABEL/KEEP, điểm Q)
  simulator/    cost (C_c, C_m, kiểm tra trọng số/số đếm không âm, oracle 3 nhánh cũ), targets
  features/     handcrafted, dinov3 (global), dense_pooling, extract (theo phần, chạy tiếp được)
  estimators/   base (LightGBM, PCA trong fold, OOD), estimator (direct / operation, OOF), counts,
                uncertainty (CQR), probability_calibration (isotonic), fusion (chỉ bản cũ)
  judges/       jev_adapter (HTTP, retry, fallback), questions, overlay, cache
  routing/      binary (V3: cost_route, BinaryRoutingPolicy, khoảng Δ) ;
                policy, gate, budget (bản 3 nhánh cũ) ; decide (dùng chung)
  annotation/   cvat_adapter, formats, uploaded_batch (lô ảnh tải lên -> CVAT, ghi số phút thật)
  evaluation/   V3: audit_v3, rematch_v3, binary_v3, benchmark_v3, logic_reference (chấm lại độc
                lập), logic_checks, cleaned_features ; cũ: metrics, policy_replay (B0–B11),
                bootstrap, sensitivity
  service/      inference (một ảnh qua pipeline đã khóa; mặc định V3, `legacy=True` = bản cũ),
                api (/health /predict /metrics), web (/web/*: danh mục, ảnh, đánh giá, handoff),
                jev (Jev theo yêu cầu trên web, không vào quyết định; giới hạn lượt gọi), schema,
                public (mật khẩu, phục vụ frontend build, giới hạn), demo_bundle (gói demo)
  pipeline.py   lệnh `alce` = `python -m alce.pipeline`
dashboard/app.py  Streamlit: "Kiểm tra ảnh", "Lô gán nhãn" (gọi API qua ALCE_API_URL)
frontend/       React + Vite (Tổng quan, Phân tích ảnh, Kho dữ liệu, Kết quả); gọi `/api` -> FastAPI
kaggle/         detector_finetune.ipynb, predict_and_features.ipynb (notebook mỏng gọi `alce ...`)
tests/          pytest; tests/fixtures/bdd/ = 20 ảnh mẫu; test_pipeline_end_to_end chạy cả pipeline;
                test_binary_v3, test_logic_contracts, test_logic_metamorphic cho V3
```

Artifact V3 (ngoài Git): `experiments/v3/rematched_targets.parquet`, `experiments/v3/audit/`,
`experiments/v3/final_test/report.json`, `experiments/v3/decisions_final_test.parquet`,
`experiments/v3/inference_benchmark.json`, `models/policy/binary_v3.json` (biến thể đã chọn, khoảng
CQR, thang mật độ, sha256 nguồn gốc). Chạy thử `--limit` ghi vào `experiments/v3_smoke`.

## Lệnh (thứ tự mục 10.3)
```
pip install -e ".[dev]"             # thêm .[vision] (YOLO/DINOv3), .[cvat], .[dashboard] khi cần
ruff format . ; ruff check .
pytest -m "not slow"
alce prepare                        # manifest + GT + chia tập (cần nhãn train + val)
alce export-yolo-dataset ; alce train-detector --time-limit-hours 11 [--resume-from last.pt]
alce evaluate-detector              # khóa ngưỡng pre-label trong configs/detector.yaml
alce predict-detector --shard 1/2   # -> data/predictions/<split>/
alce build-targets                  # -> data/targets/targets.parquet
alce extract-features --shard 1/2   # --no-with-dinov3 để chỉ chạy đặc trưng thủ công
alce train-estimator                # B4–B7, OOF 5 fold, dự đoán đóng băng cho val/cal/test

# V3 (cần pip install -e ".[api,vision,research,dev]"; chưa có trong CLI `alce`)
python -m alce.evaluation.audit_v3            # chạy lại quyết định cũ + kiểm rò rỉ/bất biến
python -m alce.evaluation.rematch_v3          # matching lại -> experiments/v3/rematched_targets
python -m alce.evaluation.binary_v3 --limit 150   # smoke -> experiments/v3_smoke
python -m alce.evaluation.binary_v3           # chọn trên val, CQR trên cal, final_test 1 lần,
                                              #   ghi models/policy/binary_v3.json
python -m alce.evaluation.benchmark_v3 --device cpu
alce serve --web [--web-cvat] [--web-jev] --device cpu   # API V3 + /web/*, chỉ localhost
python -m alce.evaluation.jev_v3 --split estimator_val --budget 50   # Jev có sửa được lỗi route?
alce build-demo-bundle --output dist/demo-bundle      # gói demo 300 ảnh (~60 MB)
docker build -t alce-demo .                           # demo công khai, xem docs/DEPLOY.md
cd frontend ; npm ci ; npm run dev            # http://localhost:5173 ; npm run typecheck / build
streamlit run dashboard/app.py                # chạy từ gốc repo (.streamlit/config.toml)
alce export-cvat --batch-id demo --limit 50 ; alce cvat-round-trip
alce cvat-status --batch-id demo ; alce cvat-export --batch-id demo

# Bản ba nhánh cũ (lịch sử, đọc bằng alce serve --legacy)
alce collect-jev --limit 100 ; alce train-fusion    # cần TYPESAFE_API_KEY
alce tune-gate ; alce calibrate ; alce evaluate ; alce sensitivity ; alce decide
```

## Quy tắc code
- **Python 3.11** tương thích (Kaggle); CI chạy 3.11 và 3.13. Ruff dòng tối đa 100 ký tự.
- **Đặt tên đầy đủ, nói rõ làm gì** cho file, hàm, biến, lệnh CLI, khóa config. Không viết tắt (`cfg`, `gt`, `img`, `pred`, `n_`…). Được giữ: thuật ngữ chuẩn (TP/FP/FN, IoU, BDD, YOLO, CVAT, CQR, OOF, OOD, PCA, API) và tên cột schema mục 7.2 (`n_add`, `proxy_corr`, `oracle_route`, `p_bad`…).
- Code, comment, docstring, commit message bằng **tiếng Anh**.
- Đường dẫn chỉ qua `alce.configuration.resolve_path(...)` + `configs/paths.yaml` (`ALCE_ENV` = local | kaggle | server; `ALCE_PATH_<KHÓA>` ghi đè). Tham số đặt trong `configs/*.yaml`. Đường dẫn ảnh trong manifest là của nơi chạy `prepare`; đọc manifest qua `load_manifest()` (pipeline) để tự đổi sang thư mục `bdd_images_*` của môi trường hiện tại.
- Mỗi lệnh `alce` ghi thời gian chạy vào `experiments/compute_log.jsonl`; `evaluate` gom thành mục `compute` trong `report.json`. Các module `python -m alce.evaluation.*_v3` hiện chưa ghi log này.
- (Bản cũ) `evaluate` ghi đường risk–coverage (`risk_coverage_curves.csv`, AURC trong `report.json`) và độ phủ ở từng mức rủi ro `accept.risk_coverage_levels` (`risk_coverage_levels.csv`; ngưỡng chọn trên `calibration` bằng SGR).
- Gói nặng (torch, ultralytics, transformers, cvat-sdk, streamlit) import trong hàm hoặc nằm trong extra.
- API và `extract-features` dùng chung `build_feature_frame` + `YoloDetector`: đổi cách tính đặc trưng ở đó, đừng viết bản riêng cho API (`tests/test_service.py` đối chiếu hai đường).
- Job dài phải chạy tiếp được: ghi theo phần (part file, ghi nguyên tử), `--shard i/N`, `--resume-from`, `--time-limit-hours`.

## Quy tắc chống rò rỉ (plan mục 3.1, 7)
- GT chỉ dùng để tạo target và chấm offline; đặc trưng, gate, policy, `decide`, API không đọc GT.
- Detector chỉ thấy `detector_train`/`detector_val`. Estimator fit trên `estimator_train`; chọn biến thể/ngưỡng baseline trên `estimator_val`; CQR (khoảng Δ) trên `calibration`; `final_test` (= official val) chạy một lần theo protocol đã khóa và không dùng để chọn cấu hình.
- Nhóm cảnh/thời tiết/ngày đêm trong manifest chỉ để phân tích, không làm input estimator.
- PCA, chuẩn hóa, tham chiếu OOD fit trong từng lần fit (trong fold). Fusion dùng dự đoán OOF.
- Jev: không gửi GT, target, oracle, tên file chứa nhãn; không tự bịa output; khóa model `jev-1.14.0`.
- Sau lần `prepare` đầu: dán sha256 chia tập vào `configs/dataset.yaml` (`expected_split_sha256`). Đổi chia tập, ngưỡng matching, bảng chi phí gốc hay ngưỡng pre-label = phải tạo lại target và báo trưởng nhóm.

## Quy tắc V3 (phải giữ trong code)
- Chi phí: `C_AI = scan + verify×N_pred + add×N_add + delete×N_delete + resize×N_resize + relabel×N_relabel`,
  `C_MANUAL = scan + add×N_GT` (create = add), `Δ = C_MANUAL − C_AI`. Trọng số và số đếm phải hữu hạn,
  không âm (`simulator/cost.py` báo lỗi). Chi phí QA coi như bằng nhau ở hai nhánh và bỏ khỏi số giây.
- Oracle và inference dùng **cùng** `routing.binary.cost_route`: rẻ hơn thắng, hòa → MANUAL. Inference
  dùng chi phí ước tính, giữ số thực (float64) đến hết bước tính chi phí; `N_est = N_pred − E[Delete] + E[Add]`.
- Khoảng Δ chứa 0 chỉ là cảnh báo "chưa rõ", không đổi route. Profile khác profile huấn luyện → khoảng rỗng.
- Jev/fusion không vào quyết định V3; lỗi hoặc thiếu phản hồi Jev giữ nguyên route LightGBM.
  Jev V3 (template `v3`, `configs/jev.yaml` mục `v3`) trả số thao tác theo khoảng → đi qua cùng
  công thức chi phí → "ý kiến thứ hai" Δ_Jev, chỉ hiển thị. Không gửi số LightGBM (chống neo).
  Gợi ý hỏi Jev khi |Δ| ≤ 15 s hoặc khoảng Δ chứa 0 (chọn trên estimator_val). Muốn cho Jev chạm
  vào route: chọn luật bằng `python -m alce.evaluation.jev_v3` trên estimator_val, rồi chạy
  final_test một lần với `--locked`.
- `alce serve --web*` chỉ chạy trên localhost, trừ khi có `--public` (docs/DEPLOY.md): khi đó
  CVAT tắt, không đổi route, ảnh tải lên không được liệt kê, giới hạn lượt upload/Jev, mật khẩu
  qua `ALCE_DEMO_ACCESS_CODE`. Không bao giờ bật `--web-cvat` với `--public`.
- Mô hình phục vụ chọn trong B5/B6/B7 theo regret trên `estimator_val` (hiện là B5). Đổi biến thể,
  profile hay ngưỡng = chạy lại `binary_v3` và cập nhật `EXPERIMENT_REPORT_V3.md`.
- `binary_v3` chấm mọi phương án hai lần (vector hóa và `logic_reference` theo từng ảnh); lệch = dừng.
  Giữ kiểm tra này khi sửa metric.

## Quy tắc bản ba nhánh cũ (plan v2.1, chỉ áp dụng cho đường `--legacy`)
- Plan v2.1 (mục 13.3), các điểm phải giữ trong code:
  - `bad` = lỗi nghiêm trọng (object ≥ 32×32 px, hoặc pedestrian/rider ≥ 16×16 px; RESIZE thô khi IoU < 0,5), dùng cho oracle, p_bad và false acceptance. `bad_any` chỉ để báo cáo.
  - ACCEPT sai tính rework × `false_acceptance_penalty_factor` (λ = 2). Đừng để λ = 1: khi đó always-ACCEPT có chi phí bằng oracle.
  - Policy luôn chặn ACCEPT khi `p_critical_miss` > 0,10 hoặc khi không có ước lượng này. Ngưỡng này không đưa vào lưới tune.
  - `critical_miss`: pedestrian/rider quan trọng không được đóng khung là người (sót, bị gán lớp khác, hoặc IoU < 0,5).
  - Mọi nơi dùng policy đã khóa (`decide`, `evaluate`, `sensitivity`, API) phải đi qua `locked_routing_policy(locked)`, không gọi `RoutingPolicy(**locked["policy"])`: ACCEPT chỉ bật cho nguồn ước lượng (`base` / `fused`) có `accept_checks` do `calibrate` ghi.

## Test
- Viết test cùng code. Test cần dữ liệu thật/trọng số: `@pytest.mark.slow` và tự `skip` khi thiếu. CI chỉ cài `.[dev]` (không torch).
- Jev và CVAT test bằng transport/đối tượng giả: không bao giờ gọi API thật trong test.

## Git
- Trước mỗi commit: `ruff format .`, `ruff check .`, `pytest -m "not slow"` — **chỉ commit khi tất cả qua**.
- Commit thẳng vào `dev` (`git pull --rebase` trước khi push). `main` chỉ nhận `dev` qua PR ở mốc V1/V2/V3.
- Commit message: `W3: <mô tả>` (tuần trong roadmap mục 11.1) hoặc `docs:`/`fix:`.
- Không commit dữ liệu BDD, trọng số, cache, `data/`, `models/`, `experiments/`, `outputs/`, `.claude/`, `.env`. Ngoại lệ: `tests/fixtures/bdd/`.

## Lưu ý kỹ thuật đã gặp
- YOLO26: dùng API công khai (`model.predict`, `boxes.xyxy/conf/cls`); end-to-end, không NMS. Không giả định có logits.
- DINOv3 ViT-S/16: `last_hidden_state = [CLS, 4 register, patch]`; resize thẳng 640x352 → lưới 22 x 40. LayerNorm/attention giữ fp32.
- Jev API: `POST https://api.typesafe.ai/v1/systemone`, header `Authorization: Bearer`, ảnh cần header `TypeSafe-Danger-Zone-Images: true`, ảnh 280–1568 px mỗi cạnh; retry chỉ 429/529.
- Windows: script Python dài ghi ra file rồi chạy; đặt `PYTHONIOENCODING=utf-8` khi in tiếng Việt. Cache Hugging Face ở `E:\huggingface` (`HF_HOME`).
- Máy không có Python hệ thống: `uv venv .venv --python 3.11` rồi `uv pip install --python .venv\Scripts\python.exe -e ".[dev]"`. Nếu pytest báo `PermissionError` ở `AppData\Local\Temp\pytest-of-...`, thêm `--basetemp <thư mục ghi được>`.
- DINOv3 khóa `facebook/dinov3-vits16-pretrain-lvd1689m` revision `114c137…`; benchmark dùng `HF_HUB_OFFLINE=1` để đọc cache.
- Notebook trong `kaggle/` đang mở trong VS Code có thể bị lưu đè bằng bản cũ: kiểm `git diff` trước khi commit.
- Kaggle: repo private → clone bằng secret `GITHUB_TOKEN` (xóa khỏi git config ngay sau clone); DINOv3 cần `HF_TOKEN`; dataset đặc trưng để Private.

## Làm việc với người dùng
- Trả lời bằng tiếng Việt, giải thích bằng lời thường.
- Báo rõ khi cần người dùng làm: tải dữ liệu, chạy notebook Kaggle, tạo token/secret (không bao giờ dán token vào chat), dựng CVAT, mở PR.
- Kaggle: mỗi người chỉ dùng tài khoản của mình.
