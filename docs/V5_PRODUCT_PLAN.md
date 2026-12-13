# ALCE V5: kế hoạch hoàn thiện sản phẩm (tích hợp v5-qc và UI/UX cuối)

**Trạng thái:** đề xuất, chờ trưởng nhóm review. Chưa sửa code hay giao diện.

**Phạm vi:**
- Không mở hướng nghiên cứu mới, không train, không đổi phương pháp đã khóa (`v5-qc-protocol-1`).
- Giây luôn là chi phí mô phỏng.

## 0. Bảo toàn kết quả nghiên cứu (đã làm)

| Việc | Kết quả |
|---|---|
| Tái tạo protocol | Chạy lại bước khóa vào thư mục tạm từ code hiện tại (commit `9508e3d`). Mọi nội dung trùng bản khóa, trừ hai trường ghi nhận lúc khóa (commit, trạng thái cây). Bản khóa thật không bị ghi đè. |
| Ghi chú nguồn gốc | Lúc khóa, code v5-qc chưa commit: protocol ghi commit `3a12d2f` kèm danh sách file đang sửa. Nay toàn bộ code đó nằm trong `9508e3d`, và đã chứng minh tái tạo khớp. |
| Sao lưu | `E:\alce-backups\v5-research-final-20261213` (1,5 GB, 503 file, `SHA256SUMS.txt`, kiểm tra lại đạt), gồm: <ul><li>`models/v5`, `models/detector`</li><li>`experiments/v5`</li><li>`configs/`</li><li>`data/derived/v5/{p4,p5,p6,error_supervision,heads,box_features}`</li><li>`data/predictions`, `data/manifests`, `data/targets`</li></ul>Không chép đặc trưng DINOv3 (15 GB, tạo lại được qua Kaggle) và không chép `.env`. |
| Commit nghiên cứu | `1ae8224` (review), `3a12d2f` (khả thi), `9508e3d` (khóa + đánh giá cuối). Chưa push. |

**Đề xuất thêm (cần duyệt):**
- Gắn git tag cục bộ `v5-research-final` vào `9508e3d`.
- Thêm `docs/V5_RESEARCH_FREEZE.md`: danh sách artifact, hash và lệnh tái tạo (`v5-qc-lock`, `v5-qc-parity`; `v5-qc-final` chỉ ghi chú, không chạy lại).
- Thêm một test đánh dấu `slow` để kiểm tra "lock tái tạo khớp".

## 1. Đánh giá tích hợp: luồng thực tế vẫn dùng quyết định P5 ở đâu

| Thành phần | Hiện trạng | Cần làm |
|---|---|---|
| API đang chạy | Process khởi động trước commit `9508e3d`, nên chưa có khối `quality_constrained` | Khởi động lại sau khi tích hợp. `/v5/health` báo phiên bản protocol và hash |
| Payload từng ảnh | Đã có `quality_constrained` (3 mục tiêu). Khối `decision` vẫn là policy P5 | Giữ `decision` cũ nhưng đổi tên ý nghĩa thành `legacy_p5_decision`; thêm `decision` chính lấy từ v5-qc ở mục tiêu được chọn. Đổi `predicted_saving_vs_manual` thành `manual_option_workload` kèm lỗi còn lại, vì hai bên không cùng chất lượng (mục 4) |
| Danh mục ảnh `/v5/images` | Lọc theo `decision` P5 | Đọc `experiments/v5/qc_final/per_image_final_test.parquet`; lọc theo quyết định v5-qc của mục tiêu đang chọn |
| Kế hoạch cho lô ảnh | **Chưa có.** Phương pháp đảm bảo chất lượng ở cấp lô, nhưng sản phẩm chỉ có từng ảnh | Endpoint mới `/v5/plan`. Với một tập ảnh và một mục tiêu, trả về: <ul><li>phân bổ quyết định;</li><li>tổng workload dự đoán (mô phỏng);</li><li>tỉ lệ lỗi dự đoán của lô;</li><li>so sánh với phương án cố định đã khóa và với Manual, **cả workload lẫn lỗi**.</li></ul>Cần thêm lệnh nhẹ, không dùng GT, `alce v5-qc-catalog` để lưu workload / lỗi dự đoán của phương án cố định và phương án Manual cho từng ảnh final_test |
| Evaluation Mode (GT) | So sánh 4 workflow P5 và regret J | Hiển thị: <ul><li>workload và lỗi có trọng số **thực đạt** của phương án v5-qc (đã lưu trong parquet cuối);</li><li>phương án oracle;</li><li>số liệu P5 trong mục "baseline cũ".</li></ul>Không tính lại gì trên final_test, chỉ đọc kết quả đã lưu |
| Ảnh tiêu biểu `/v5/demo-cases` | Chọn theo route P5 và sai số effort | Luật mới khai báo trước, chỉ dùng giá trị dự đoán: với mỗi quyết định ở mục tiêu 5%, lấy ảnh có workload dự đoán ở trung vị và ở phân vị 90; cộng thêm các nhóm thách thức sẵn có (dày, đêm…). GT chỉ dùng để hiển thị |
| Bằng chứng nghiên cứu `/v5/research` | 6 so sánh lấy từ P5 (`v5_research.py`, chưa commit) | Thêm mục v5-qc lấy từ `final_report.json` và `feasibility.json`. Policy P5 chuyển thành baseline lịch sử |
| **Tạo task CVAT** | `plan_task` đọc `decision.internal_workflow` của P5. Trường hợp Targeted có 0 cờ box. Manual chỉ là fixture kỹ thuật | Ánh xạ mới từ phương án v5-qc (bảng ngay dưới). Tên task (khóa idempotent) gồm ảnh, quyết định, mục tiêu và `v5-qc-protocol-1`. Test lại round-trip trên **sandbox ID 6** (cần duyệt quyền ghi khi chạy) |
| Upload ảnh | Một ảnh. Ảnh khác 1280×720 chỉ có ghi chú nhỏ | Cho phép upload nhiều ảnh để tạo một lô và áp dụng `/v5/plan`. Ảnh khác kích thước có cảnh báo rõ |
| Test | Test hợp đồng API và test CVAT đang theo P5 | Cập nhật test hợp đồng; thêm test ánh xạ CVAT, test `/v5/plan` (tổng của lô bằng tổng từng ảnh) và test "không đọc GT" |

**Ánh xạ phương án v5-qc sang task CVAT:**

| Quyết định | Phương án | Nội dung task |
|---|---|---|
| Duyệt nhanh | Quét ≤ 12 s, kiểm ≤ 1 s/box | Pre-label |
| Chỉnh sửa, duyệt đồng đều | Quét S s, kiểm C s/box | Pre-label. Mỗi box có thuộc tính xác suất lỗi để sắp thứ tự |
| Chỉnh sửa, dẫn hướng vùng | Thêm top-R vùng | Pre-label + đúng R vùng ưu tiên dưới dạng `alce_check_region`, theo cùng thứ tự mà phương pháp dùng |
| Gán từ đầu | Manual | Task rỗng. Nay là quyết định thật, không còn chỉ là fixture |

Thời gian khuyến nghị (S, C) ghi trong mô tả task, có nhãn "mô phỏng". CVAT không ép được thời gian.

**Nguyên tắc tích hợp:**
- Chỉ đọc protocol đã khóa và kết quả đã lưu; không đổi μ, menu hay model.
- Cấu hình `serving.yaml` (nằm trong manifest hash) giữ nguyên.
- Mục tiêu mặc định là 5%. Có thể chọn 10% hoặc 2%, cũng đã khóa.

## 2. Nhìn lại trải nghiệm hiện tại

Các vấn đề trưởng nhóm đã nêu đều xác nhận được trong code:

- **Thuật ngữ nội bộ lộ ra giao diện:** "J", "λ", "cal-B", "B1/B2", "final_test", "quick_review", "targeted_model", "LightGBM", "P5"… xuất hiện hơn 100 lần trong `frontend/src/v5`. Riêng trang Thực nghiệm khoảng 60 lần.
- **Chữ nhỏ:** nhiều nhãn ở 0,74–0,8 rem (khoảng 12–13 px).
- **Lỗi zoom bằng con lăn chuột** (`AnnotationViewer.tsx`):
  1. React gắn `onWheel` ở chế độ passive, nên không chặn được việc cuộn trang: trang trôi trong lúc zoom.
  2. Zoom luôn quanh tâm khung, không quanh vị trí con trỏ.
  3. Không giới hạn vùng kéo, ảnh có thể trôi ra khỏi khung.
  4. Nét box phóng to theo ảnh.
  5. Chưa hỗ trợ pinch trên touchpad, double-click hay phím tắt.
- **Kết quả chính không nổi bật:** quyết định và thời gian bị chia đều với hàng chục chỉ số phụ (PQS, effort, correction ratio…).
- **Không có góc nhìn "lô ảnh",** trong khi đảm bảo chất lượng của phương pháp chỉ đúng ở cấp lô.
- **Thực nghiệm trình bày bằng bảng số;** chưa có hình ảnh cho thấy đánh đổi giữa thời gian và chất lượng.
- **Phản hồi thị giác ít:** không có bước tiến trình khi phân tích, không có chuyển cảnh, số không có hiệu ứng.

## 3. Thiết kế đề xuất: kể lại đúng bài toán

**Ý tưởng chính.** Sản phẩm trả lời 4 câu hỏi theo đúng thứ tự người gán nhãn quan tâm:

1. Nhãn AI tốt đến đâu?
2. Sai ở đâu?
3. Nên xử lý thế nào để cả lô đạt chất lượng?
4. Gửi sang CVAT.

Mọi màn hình bám theo chuỗi này. Chi tiết kỹ thuật nằm trong ngăn "Cách tính" mở khi cần.

### 3.1 Cấu trúc điều hướng (5 mục thay cho 6 trang hiện tại)

| Mục | Vai trò | Thay cho |
|---|---|---|
| **1. Kế hoạch lô ảnh** (trang chủ) | Chọn lô (mẫu BDD hoặc ảnh tải lên) và mục tiêu chất lượng → kế hoạch xử lý của cả lô | Mới |
| **2. Kiểm tra ảnh** | Không gian làm việc một ảnh: ảnh lớn, lỗi ước lượng, vùng cần kiểm, phương án | Phân tích ảnh |
| **3. Chuyển sang CVAT** | Xem trước task, tạo task, theo dõi trạng thái, xuất kết quả | CVAT |
| **4. Kết quả nghiên cứu** | Câu chuyện bằng hình, kèm giới hạn | Thực nghiệm + Kiến trúc |
| **5. Cách hoạt động** | Sơ đồ pipeline có hoạt ảnh, bảng thuật ngữ, thông tin hệ thống | Kiến trúc + Cài đặt |

Ảnh tiêu biểu trở thành bộ lọc "Ảnh tiêu biểu" trong mục 1, kèm nút "Trình diễn" chạy tour có hướng dẫn cho buổi bảo vệ.

### 3.2 Màn hình chính

Các con số trong wireframe chỉ để minh họa bố cục.

**Kế hoạch lô ảnh**

```
┌───────────────────────────────────────────────────────────────────────────┐
│ Lô: 200 ảnh BDD (mẫu cố định)  ▾     Mục tiêu chất lượng của lô:          │
│                                      [ 10% ] [● 5% ] [ 2% ] lỗi còn lại   │
├───────────────────────────────────────────────────────────────────────────┤
│  NHÃN AI BAN ĐẦU        SAU KẾ HOẠCH (dự đoán)      THỜI GIAN MÔ PHỎNG    │
│  ~39% lỗi có trọng số → ~4,5% lỗi                    ~9,4 giờ cho cả lô   │
│  (số lớn, đếm dần)                                   ⓘ không phải giờ đo  │
├───────────────────────────────────────────────────────────────────────────┤
│  Phân bổ:  ████████████████████████████░░░  Chỉnh sửa 91%                 │
│            ██░  Gán từ đầu 9%   ·  Duyệt nhanh <1%                        │
├───────────────────────────────────────────────────────────────────────────┤
│  So với cách làm cố định (cùng mục tiêu):   [biểu đồ 2 trục, mục 3.4]     │
├───────────────────────────────────────────────────────────────────────────┤
│  Danh sách ảnh (thumbnail + nhãn quyết định + thời gian dự đoán) → click  │
│                                            [ Tạo task CVAT cho lô ▸ ]     │
└───────────────────────────────────────────────────────────────────────────┘
```

**Kiểm tra ảnh**

```
┌──────────────────────────────────────────────┬────────────────────────────┐
│                                              │ PHƯƠNG ÁN (mục tiêu 5%)    │
│        ẢNH LỚN (nền tối, overlay rõ)         │ ▌Chỉnh sửa, kiểm 5 vùng    │
│   box nghi lỗi · vùng có thể sót · heatmap   │  ~170 s mô phỏng           │
│                                              │  lỗi còn lại dự kiến ~4%   │
│   zoom theo con trỏ · kéo · phím + − 0       ├────────────────────────────┤
│                                              │ NHÃN AI CỦA ẢNH NÀY        │
│                                              │ 50 box · ước lượng:        │
│                                              │ ▓▓▓ thiếu ~14 ▓ thừa ~6    │
│                                              │ ▓▓ lệch ~15  ▏sai lớp ~1   │
├──────────────────────────────────────────────┼────────────────────────────┤
│ Lớp: [Lỗi box] [Vùng sót] [Heatmap] [Nhãn]   │ VÙNG CẦN KIỂM (1→5) list   │
└──────────────────────────────────────────────┴────────────────────────────┘
```

Khi bật Đánh giá (GT), panel thêm phần "Thực tế": lỗi thật, kết quả thực đạt của phương án và phương án oracle. Phần này có huy hiệu GT riêng, không trộn với dự đoán.

### 3.3 Hệ thống thị giác

- **Bố cục.**
  - Trong không gian làm việc, ảnh là trung tâm, chiếm 60–65% chiều ngang.
  - Sân khấu ảnh nền tối; khung giao diện sáng.
  - Có chế độ tối đầy đủ cho trình chiếu.
- **Chữ.**
  - Inter (đã có, hỗ trợ tiếng Việt). Chữ thân tối thiểu 15 px; nhãn phụ ≥ 13 px.
  - Số chính 40–56 px, chữ số đều (tabular).
  - Bỏ chữ in hoa nhỏ dày đặc.
- **Màu theo vai trò.**
  - Một màu nhấn thương hiệu.
  - Ba màu riêng cho ba quyết định, luôn đi kèm icon và chữ.
  - Màu cảnh báo / lỗi chỉ dùng cho trạng thái.
  - Bảng màu chạy qua trình kiểm tra mù màu trước khi dùng.
- **Ít chữ hơn.**
  - Mỗi khối một câu kết luận bằng lời thường.
  - Số phụ đưa vào "Cách tính".
  - Thuật ngữ nội bộ chỉ còn ở trang Cách hoạt động, kèm giải thích. Ví dụ: B2 → "vùng có thể sót vật"; J → bỏ.
- **Animation và phản hồi.** Chỉ dùng CSS và Web Animations, không thêm thư viện; tôn trọng `prefers-reduced-motion`.
  - Phân tích ảnh có 4 bước tiến trình: Phát hiện → Ước lượng lỗi → Tìm vùng sót → Chọn phương án.
  - Box và vùng xuất hiện lần lượt.
  - Số đếm dần.
  - Đổi mục tiêu thì thanh phân bổ chuyển mượt.
  - Hover vào box trong danh sách thì box trên ảnh sáng lên, và ngược lại.
  - Có trạng thái tải dạng skeleton; tạo task CVAT có toast xác nhận.
- **Image Viewer viết lại phần tương tác.**
  - Lắng nghe wheel trực tiếp với `passive: false`; zoom quanh con trỏ; giới hạn vùng kéo.
  - Hỗ trợ pinch, double-click, phím `+ − 0 F`.
  - Nét box không phóng to theo zoom.
  - Có minimap khi zoom lớn hơn 2×.

### 3.4 Trình bày kết quả nghiên cứu trung thực

**Hình chính: mặt phẳng "lỗi còn lại – thời gian mô phỏng".**
- Trục ngang là tỉ lệ lỗi thực đạt, trục dọc là giây/ảnh. Đường dọc đánh dấu mục tiêu.
- Mỗi phương pháp là một điểm: ALCE, phương án cố định, chỉ Manual, policy P5, oracle.
- Người xem thấy cùng lúc thời gian **và** chất lượng. Ví dụ: Manual nằm xa bên trái nghĩa là "dư chất lượng", không phải "chậm hơn ở cùng chất lượng"; P5 nhanh nhưng nằm ngoài mục tiêu.

**Câu kết luận chỉ dùng những gì dữ liệu hỗ trợ:**

| Câu được phép | Cơ sở |
|---|---|
| "Ở mục tiêu 5%, ALCE tốn ít hơn 7% thời gian mô phỏng so với cách làm cố định tốt nhất, và lỗi còn lại thấp hơn" | 169,8 s, 4,53% so với 183,2 s, 4,84% |
| "Ở mục tiêu 10%, ít hơn khoảng một nửa so với gán từ đầu, ở chất lượng gần bằng" | 101,0 s, 9,71% so với 209,4 s, 9,62% |
| "Ở mục tiêu 2%, ít hơn 17% so với cách làm cố định; cách cố định đạt chất lượng tốt hơn một chút" | 1,85% so với 1,75% |

**Câu không được dùng:**
- "Tiết kiệm X% so với gán từ đầu" ở mục tiêu 5% và 2%: hai bên không cùng chất lượng.
- Mọi con số tiết kiệm cho **từng ảnh**: mục tiêu chỉ đảm bảo cho cả lô.

**Nhãn cố định trên mọi con số thời gian:** "mô phỏng" kèm ⓘ, giải thích "ước lượng theo mô hình chi phí, chưa đo với người thật".

**Câu chuyện trang Kết quả, 6 phần cuộn dọc, mỗi phần một hình:**
1. Bài toán: nhãn AI sai 39%; sửa hết hay vẽ lại?
2. Phát hiện box lỗi (so với chỉ dùng độ tin cậy).
3. Tìm vật bị sót: vùng ưu tiên tìm được bao nhiêu vật trong 10% diện tích ảnh.
4. Chọn phương án theo mục tiêu chất lượng: mặt phẳng ở trên, có nút chọn 10/5/2%.
5. Mức thu được so với cận trên oracle: 30–54%.
6. **Giới hạn**, hiển thị rõ, không giấu:
   - thời gian mô phỏng;
   - holdout đã dùng lại;
   - chỉ đảm bảo ở cấp lô;
   - Manual được giả định vẽ hoàn hảo;
   - GT BDD có thiếu nhãn;
   - ảnh khác kích thước nằm ngoài phân phối.

## 4. Lộ trình thực hiện (sau khi duyệt)

| Bước | Nội dung | Ước lượng |
|---|---|---|
| I1 | **Tích hợp backend.** <ul><li>`decision` chính theo v5-qc; `/v5/plan`; `v5-qc-catalog`;</li><li>danh mục và Evaluation Mode đọc kết quả v5-qc; luật ảnh tiêu biểu mới;</li><li>mục v5-qc trong `/v5/research`; health;</li><li>ánh xạ CVAT mới; test</li></ul> | 1,5–2 ngày |
| I2 | **Round-trip CVAT** trên sandbox ID 6, một task cho mỗi quyết định (kiểm tra project ID trước mỗi lần ghi). **Cần duyệt quyền ghi khi chạy** | 0,5 ngày |
| U1 | **Nền tảng giao diện:** token màu / chữ / khoảng cách, khung điều hướng mới, viết lại tương tác Image Viewer | 1,5 ngày |
| U2 | **Kế hoạch lô ảnh + Kiểm tra ảnh,** gồm animation và tiến trình phân tích | 2 ngày |
| U3 | **Kết quả nghiên cứu** (mặt phẳng và 6 phần) **+ Cách hoạt động** (sơ đồ, thuật ngữ) | 1,5 ngày |
| U4 | **Hoàn thiện:** kiểm tra hiển thị sáng/tối và màn chiếu, accessibility, tour trình diễn, ảnh chụp cho báo cáo; chạy gate và commit theo từng bước | 1 ngày |

**Kiểm tra trong từng bước:**
- ruff, pytest, `tsc` và build frontend.
- Chạy app thật bằng trình duyệt: zoom, đổi mục tiêu, tạo task trên sandbox.
- So từng con số hiển thị với artifact gốc.

**Xử lý phần UI chưa commit hiện có:**
- Phần frontend, `v5_api.py`, `v5_research.py` và `test_p6_research.py` đang dở.
- Đề xuất dùng lại phần còn hợp (endpoint research, một số component) trong U1–U3 rồi commit theo bước mới, không commit riêng bản cũ.

## 5. Cần trưởng nhóm quyết định

1. **Trang chủ:** "Kế hoạch lô ảnh" (đề xuất, vì đúng bản chất phương pháp cấp lô) hay giữ "Phân tích một ảnh"?
2. **Mục tiêu chất lượng trên UI:** cho chọn 10/5/2% với mặc định 5% (đề xuất), hay chỉ hiện 5%?
3. **CVAT:**
   - một task cho mỗi ảnh (đề xuất; ổn định, đã kiểm thử), hay gộp theo quyết định (một task "Chỉnh sửa" nhiều ảnh)?
   - giới hạn số ảnh mỗi lần tạo cho lô trình diễn (đề xuất ≤ 10).
4. **Quyết định P5 trong payload:** giữ dưới tên `legacy_p5_decision`, ẩn khỏi luồng chính, chỉ xuất hiện ở trang Kết quả làm baseline (đề xuất)?
5. **Ảnh tiêu biểu:** chấp nhận luật chọn mới ở mục 1 (theo giá trị dự đoán, khai báo trước)?
6. **Bảo toàn:** đồng ý gắn tag `v5-research-final` và thêm `docs/V5_RESEARCH_FREEZE.md`?
7. **Phần UI dở dang chưa commit:** đồng ý cách xử lý ở mục 4?
