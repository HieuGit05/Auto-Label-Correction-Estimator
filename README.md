# ALCE — Auto-Label Correction Estimator

Với một ảnh BDD100K chưa có nhãn và bộ pre-label từ YOLO26s: nên **giữ nguyên** (ACCEPT), **sửa**
(CORRECTION) hay **gán từ đầu** (MANUAL)? Hệ thống ước lượng chất lượng, số thao tác sửa từng loại
và chi phí mô phỏng, có thể hỏi thêm mô hình đánh giá Jev, rồi tạo task CVAT theo ba nhánh.

> Mọi thời gian/chi phí là **mô phỏng từ GT** (bảng đơn giá giả định + phân tích độ nhạy), không
> phải thời gian người gán nhãn đo được.

- Kế hoạch và tiến độ: [docs/PLAN_V5.md](docs/PLAN_V5.md) (plan cũ xem trong lịch sử git)

## Cài đặt

Python ≥ 3.11.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"            # lõi: matching, simulator, LightGBM, đánh giá
pip install -e ".[vision]"         # YOLO26s + DINOv3 (GPU)
pip install -e ".[cvat,dashboard,api]" # CVAT SDK, Streamlit, FastAPI
cp .env.example .env               # điền TYPESAFE_API_KEY, HF_TOKEN, thông tin CVAT
```

## Chạy theo stage

```bash
alce prepare                  # manifest, GT sạch, chia tập chống rò rỉ
alce export-yolo-dataset
alce train-detector           # fine-tune YOLO26s (Kaggle: kaggle/detector_finetune.ipynb)
alce evaluate-detector
alce predict-detector         # pre-label cho estimator_train/val, calibration, final_test
alce build-targets            # Hungarian + taxonomy + Q + chi phí mô phỏng
alce extract-features         # thủ công + DINOv3 (Kaggle: kaggle/predict_and_features.ipynb)
alce train-estimator          # B4 direct, B5 operation, B6 +DINOv3 global, B7 +dense
alce collect-jev --limit 100  # thử Jev trên 50–100 ảnh trước
alce train-fusion             # biến thể Jev: --no-send-image (chỉ chữ), --no-include-base-scores
alce tune-gate                # chọn ngưỡng + gate trên estimator_val, khóa policy
alce calibrate                # CQR + cận false acceptance trên calibration
alce evaluate                 # chạy một lần trên final_test: B0–B11, bootstrap, subgroup, risk–coverage
alce sensitivity              # 1.000 bộ trọng số chi phí
alce decide ; alce export-cvat --batch-id demo --limit 50
alce cvat-round-trip          # sandbox: đưa GT lên, xuất về, so khớp
alce cvat-status --batch-id demo ; alce cvat-export --batch-id demo
streamlit run dashboard/app.py
```

## Demo: API + dashboard

Sau khi đã có detector fine-tune, estimator và policy đã khóa (`tune-gate`, `calibrate`):

```bash
alce serve --device cuda          # http://127.0.0.1:8000, tài liệu API ở /docs
streamlit run dashboard/app.py    # "Kiểm tra ảnh" hoặc "Lô gán nhãn"
```

- `POST /predict` (ảnh JPEG/PNG, tùy chọn `image_id`, `cost_profile`) → JSON theo PROJECT_PLAN mục 9.3.
- `GET /metrics?split=final_test` → báo cáo `evaluate` / `sensitivity` đã lưu.
- Dashboard tìm API qua biến `ALCE_API_URL`. Demo không gọi Jev. Khi API chưa chạy, ảnh mẫu BDD hiện
  kết quả tính sẵn của `alce decide` (gắn nhãn "Kết quả mẫu"). Chạy từ gốc repo để dùng giao diện
  trong `.streamlit/config.toml`.

Dashboard mở ở **Lô gán nhãn → Lô mẫu BDD100K**. Chọn một ảnh để xem chất lượng nhãn,
công sửa dự kiến và đề xuất. Bật **Đối chiếu nhãn chuẩn** để xem số thao tác tham chiếu.

Trong **Tải nhiều ảnh**, chọn nhiều ảnh JPEG/PNG và chọn **Phân luồng bằng ALCE** hoặc
**Đối chứng · luôn kiểm tra và sửa**. Dashboard lưu ảnh và kết quả trong
`data/uploaded_batches/`, cho tải CSV và gửi các ảnh phân tích thành công sang CVAT.
Để thử, giữ tùy chọn **Dùng dự án thử nghiệm**. Khi xử lý xong, nhập số phút thao tác
thực tế và kết quả duyệt để so sánh các lô đã ghi nhận.

`python -m alce.pipeline <stage>` tương đương `alce <stage>`.

| Biến môi trường | Ý nghĩa | Mặc định |
|---|---|---|
| `ALCE_ENV` | profile trong `configs/paths.yaml` (`local`, `kaggle`, `server`) | `local` |
| `ALCE_ROOT` | gốc để giải đường dẫn tương đối | thư mục hiện tại |
| `ALCE_PATH_<KHÓA>` | ghi đè một đường dẫn, vd `ALCE_PATH_DETECTOR_WEIGHTS` | — |

## Kiểm tra

```bash
ruff check . && ruff format --check .
pytest -m "not slow"
```

## License

AGPL-3.0 (do phụ thuộc Ultralytics YOLO26). DINOv3 theo DINOv3 License; BDD100K và Jev theo điều
khoản riêng. Xem [LICENSE](LICENSE).
