# CHECKPOINT — Trạng thái hiện tại

Cập nhật: 11/12/2026.

## Bài toán đang thực hiện

Project hiện đang thực hiện **MLQA-TSR — Subtask 1**: truy xuất các điều luật liên quan từ corpus pháp luật cho câu hỏi bằng văn bản và ảnh đi kèm. Đầu ra là danh sách các cặp `law_id`, `article_id` trong `relevant_articles`.

## Subtask 2 — Baseline Vintern-3B-beta (In progress)

Đã triển khai pipeline trả lời câu hỏi đa phương thức và tính Accuracy trên public test theo baseline chính thức. Đang chờ người dùng chạy đánh giá và xác nhận kết quả.

## Subtask 2 — Vintern-3B-beta với điều luật tham chiếu chuẩn (In progress)

Đã triển khai cấu hình oracle dùng nhãn `relevant_articles` của public test để bổ sung nội dung điều luật từ structured corpus. Pipeline xuất dự đoán và Accuracy riêng. Đang chờ người dùng chạy đánh giá và xác nhận kết quả.

## Tiêu chí hoàn thành một hướng

Một hướng được tính là **đã hoàn thành khi đã được evaluate, có kết quả F2 và được người dùng xác nhận**. Việc đã viết code, chuẩn bị dữ liệu hoặc tạo prediction chưa đủ để đánh dấu hoàn thành, hãy trình bày ngắn gọn hướng đó đang làm đến đâu vào đây và đánh dấu "In progress", sau khi đánh giá và có kết quả thì cho vào bảng và bỏ phần trình bày đi.

Trạng thái hoàn thành dưới đây áp dụng cho từng hướng đã đánh giá, không có nghĩa toàn bộ Subtask 1 đã hoàn thành.

## Kết quả đã xác nhận

Bảng tổng hợp F2 trung bình theo câu hỏi và Recall@1/5/10 trên public test. Nguồn là các tệp trong `outputs/metrics/` có hậu tố `_metrics.json`. Hai cấu hình `structured_*` dùng tiền tố tệp `structured_reranker_`. Mỗi bảng được sắp theo F2 giảm dần.

### Public test — Dùng K tối ưu cố định

| Cấu hình | F2 | Recall@1 | Recall@5 | Recall@10 | ΔF2 so với cấu hình không dùng K tối ưu |
| --- | ---: | ---: | ---: | ---: | ---: |
| `finetune_visual_bge_optimal_k` | 0.30231990 | 0.27309524 | 0.30226190 | 0.46035714 | +0.06386191 |
| `img_to_txt_optimal_k_dense` | 0.27486631 | 0.09583333 | 0.30583333 | 0.49750000 | +0.04180516 |
| `structured_optimal_k_dense` | 0.15713564 | 0.06250000 | 0.21500000 | 0.35559524 | -0.00225604 |
| `official_baseline_optimal_k` | 0.13782738 | 0.08083333 | 0.17833333 | 0.22833333 | +0.00110889 |

### Public test — Không dùng K tối ưu cố định

| Cấu hình | F2 | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| `train_data_assisted_img_to_txt` | 0.58802555 | 0.27226190 | 0.67642857 | 0.70892857 |
| `train_data_assisted_img_to_txt_dynamic_k` | 0.54917231 | 0.27226190 | 0.67642857 | 0.70892857 |
| `train_data_assisted_txt` | 0.41486505 | 0.21666667 | 0.50976190 | 0.58226190 |
| `finetune_visual_bge` | 0.23845799 | 0.27309524 | 0.30226190 | 0.46035714 |
| `yolo_dual_retrieval` | 0.23747652 | 0.07833333 | 0.29416667 | 0.43642857 |
| `img_to_txt_dense` | 0.23306115 | 0.09583333 | 0.30583333 | 0.49750000 |
| `structured_dense` | 0.15939168 | 0.06250000 | 0.21500000 | 0.35559524 |
| `official_baseline` | 0.13671849 | 0.08083333 | 0.17833333 | 0.22833333 |

Dense Image-to-text dùng caption JSONL. Cấu hình mặc định dùng K=5. Cấu hình K=10 đánh giá đủ 100 câu, trong đó 2 câu thiếu caption dùng văn bản câu hỏi.

### Chọn K cố định trên validation

K được chọn trong phạm vi 1–10 trên 108 câu validation từ manifest fine-tune. Bảng lấy K và F2 từ các báo cáo `runs/find_optimal_k/*_validation_k.json`. Recall@1/5/10 trên public test được tính từ ranking trước khi cắt K.

| Hướng | K chọn trên validation | F2 validation |
| --- | ---: | ---: |
| Official baseline | 4 | 0.12191358 |
| Image-to-text — dense, caption JSONL | 10 | 0.22054848 |
| Structured corpus — dense | 6 | 0.15508257 |
| Fine-tune Visualized-BGE | 2 | 0.24595826 |
