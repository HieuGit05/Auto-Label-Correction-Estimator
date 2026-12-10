# Đưa web demo ALCE V3 lên mạng

Bản demo gồm API FastAPI và giao diện React, chạy chung trong một container (CPU, không cần GPU).
Khi chạy ở chế độ `--public`:

- Tắt chức năng gửi ảnh sang CVAT và tắt đổi luồng xử lý.
- Ảnh khách tải lên không hiện trong kho dữ liệu, chỉ mở được bằng mã ngẫu nhiên của ảnh đó. Server giữ tối đa 200 ảnh gần nhất.
- Giới hạn số lượt: mỗi khách tối đa 30 ảnh tải lên mỗi giờ, cả server tối đa 300 ảnh mỗi giờ. Ảnh bị từ chối (sai định dạng, quá 25 MB) không tính lượt. Lượt Jev chỉ bị trừ khi thật sự có cuộc gọi tốn token. Jev tối đa 40 lượt gọi mỗi ngày và 5 lượt mỗi khách mỗi giờ (chỉnh trong `configs/web.yaml` và `configs/jev.yaml`).
- Nếu đặt biến `ALCE_DEMO_ACCESS_CODE`, trình duyệt sẽ hỏi mật khẩu khi mở trang (tên đăng nhập gõ gì cũng được). Riêng `/health` luôn mở để nền tảng kiểm tra server còn sống.

## 1. Tạo bộ dữ liệu demo (một lần, trên máy có đủ artifact V3)

```
alce build-demo-bundle --output dist/demo-bundle --image-count 300
```

Lệnh này chép vào `dist/demo-bundle/` (khoảng 60 MB với 300 ảnh):

- Toàn bộ file đánh giá V3, giữ nguyên để web kiểm tra sha256: manifest, decisions, oracle, report.
- Mô hình B5, YOLO `best.pt` và `binary_v3.json`.
- 300 ảnh final_test, chọn theo thứ tự ưu tiên:
  1. Mọi ảnh mà gán từ đầu rẻ hơn hoặc bằng, cùng mọi ảnh mô hình chọn MANUAL.
  2. Ảnh nên hỏi Jev.
  3. Ảnh ngẫu nhiên cho đủ số lượng (seed cố định).

Các trang thống kê vẫn tính trên đủ 10.000 ảnh. Kho dữ liệu chỉ hiện những ảnh có trong bundle.

**Bản quyền:** ảnh BDD100K thuộc giấy phép BDD100K. Nên để demo ở chế độ riêng tư hoặc đặt mật khẩu, trừ khi giấy phép cho phép chia sẻ công khai.

## 2. Chạy thử trên máy

```
# không cần Docker
set ALCE_ROOT=dist\demo-bundle
set ALCE_DEMO_ACCESS_CODE=mat-khau-demo
cd frontend && npm run build && cd ..
alce serve --web --web-jev --public --host 0.0.0.0 --port 8001 --frontend-dist frontend/dist --available-images-only
# mở http://localhost:8001

# bằng Docker
docker build -t alce-demo .
docker run -p 7860:7860 -e ALCE_DEMO_ACCESS_CODE=mat-khau-demo alce-demo
# mở http://localhost:7860
```

Muốn bật Jev thì thêm `-e TYPESAFE_API_KEY=...` khi chạy. Không bao giờ ghi khóa vào Dockerfile, repo hay chat.

## 3. Hugging Face Spaces (miễn phí, có chế độ Private)

1. Tạo Space mới, loại **Docker**, chế độ **Private** (hoặc Public kèm mật khẩu).
2. Trong mục Settings → Variables and secrets, thêm secret `ALCE_DEMO_ACCESS_CODE`, và thêm `TYPESAFE_API_KEY` nếu muốn bật Jev.
3. Đẩy lên repo của Space các thứ sau:
   - Dockerfile, `.dockerignore`, `pyproject.toml`, `README.md`, `LICENSE`, `configs/`, `src/`, `frontend/` (bỏ `node_modules` và `dist`), `tests/fixtures/bdd/` và `dist/demo-bundle/`.
   - Đặt `best.pt`, `*.pkl`, `*.parquet` và `*.jpg` dưới Git LFS (`git lfs track ...`).
   - Đầu file README của Space cần có:
     ```
     ---
     title: ALCE V3 demo
     sdk: docker
     app_port: 7860
     ---
     ```
4. Space tự build từ Dockerfile, mất khoảng 10 phút cho lần đầu. Mô hình mất khoảng 30 giây để nạp xong.
5. Thêm biến (Variable, không cần secret) `ALCE_TRUSTED_PROXIES=10.0.0.0/8,172.16.0.0/12,192.168.0.0/16` để giới hạn theo từng khách nhận đúng địa chỉ thật sau proxy của Space. Không đặt biến này thì mọi khách bị tính chung một địa chỉ (vẫn an toàn, chỉ là giới hạn chặt hơn).

## 4. Máy chủ bất kỳ có Docker (VPS của trường, Render, Railway, Fly.io…)

```
docker build -t alce-demo .
docker save alce-demo | gzip > alce-demo.tar.gz      # chép sang máy chủ, rồi: docker load < ...
docker run -d --restart unless-stopped -p 80:7860 \
  -e ALCE_DEMO_ACCESS_CODE=... -e TYPESAFE_API_KEY=... alce-demo
```

Nền tảng nào tự đặt biến `PORT` thì container sẽ nghe trên cổng đó. Nếu có proxy hay load balancer đứng trước, đặt `ALCE_TRUSTED_PROXIES` là địa chỉ (hoặc dải CIDR) của proxy đó. Đừng đặt `*`: khi đó ai cũng tự khai được địa chỉ của mình qua header `X-Forwarded-For` và né được giới hạn. Ảnh tải lên và kết quả Jev được ghi trong container. Muốn giữ lại khi container khởi động lại, gắn volume vào `/srv/alce/data/web_uploads` và `/srv/alce/data/jev`.

## Kiểm tra sau khi lên mạng

- `GET /health` trả về `"public": true`, `"cvat": "Disabled"`, `"model_version": "B5_operation@v3"`.
- Mở trang khi chưa đăng nhập phải bị hỏi mật khẩu (lỗi 401), nếu đã đặt `ALCE_DEMO_ACCESS_CODE`.
- Tải một ảnh lên rồi mở lại trang Kho dữ liệu: ảnh đó không được hiện trong danh sách.
