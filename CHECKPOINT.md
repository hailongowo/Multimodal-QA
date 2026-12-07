# CHECKPOINT — Trạng thái hiện tại

Cập nhật: 22/11/2026.

## Bài toán đang thực hiện

Project hiện đang thực hiện **MLQA-TSR — Subtask 1**: truy xuất các điều luật liên quan từ corpus pháp luật cho câu hỏi bằng văn bản và ảnh đi kèm. Đầu ra là danh sách các cặp `law_id`, `article_id` trong `relevant_articles`.

## Tiêu chí hoàn thành một hướng

Một hướng được tính là **đã hoàn thành khi đã được evaluate, có kết quả F2 và được người dùng xác nhận**. Việc đã viết code, chuẩn bị dữ liệu hoặc tạo prediction chưa đủ để đánh dấu hoàn thành, hãy trình bày ngắn gọn hướng đó đang làm đến đâu vào đây và đánh dấu "In progress", sau khi đánh giá và có kết quả thì cho vào bảng và bỏ phần trình bày đi.

Trạng thái hoàn thành dưới đây áp dụng cho từng hướng đã đánh giá, không có nghĩa toàn bộ Subtask 1 đã hoàn thành.

## In progress — YOLO và truy hồi ảnh, văn bản

Đã bổ sung pipeline YOLO11s crop biển, DINOv2 truy hồi ảnh và BGE-M3 truy
hồi văn bản từ structured corpus. Weighted RRF chọn trọng số và K trên
validation trước khi đánh giá public test. Chờ người dùng chạy và xác
nhận kết quả. Đã thêm mở rộng truy vấn BGE-M3 theo tên biển tiếng Việt và
đối chiếu trên validation với cùng K. Output mang tiền tố `yolo_dual_retrieval`.

## In progress — Train data assisted img to txt

Đã thêm pipeline truy hồi BGE-M3 từ structured corpus và ví dụ train, dùng
caption JSONL có sẵn và fusion theo ngưỡng cosine. Output mang tiền tố
`train_data_assisted_img_to_txt`. Chờ người dùng chạy và xác nhận kết quả.

## In progress — Train data assisted txt

Đã thêm pipeline BGE-M3 dùng văn bản từ structured corpus và câu hỏi train,
với cùng cách trộn điểm theo ngưỡng cosine như bản dùng caption. Output mang
tiền tố `train_data_assisted_txt`. Chờ người dùng chạy và xác nhận kết quả.

## In progress — Image-to-text với caption mới

Pipeline `img_to_txt` đã chuyển sang đọc caption JSONL. Người dùng báo F2 public test tại K=5 là 0.23306115 cho dense và 0.14263523 cho reranker. Đã cập nhật luồng chọn K để dùng index caption mới và caption JSONL của validation. Chờ người dùng chạy và xác nhận kết quả optimal K. Các điểm Image-to-text bên dưới phản ánh lần đánh giá trước khi đổi nguồn caption.

## Các hướng đã hoàn thành

### Find optimal K — Đã hoàn thành theo xác nhận người dùng

22/11/2026: cả bốn hướng đã có báo cáo chọn K trên validation và kết quả
đánh giá đủ 100 câu public test được người dùng xác nhận.

K được chọn trên cùng 108 câu validation từ manifest fine-tune, phạm vi 1..10.
Kết quả đối chiếu từ runs/find_optimal_k/{approach}_validation_k.json và
outputs/metrics/{approach}_optimal_k[_stage]_metrics.json, không chạy lại đánh giá.

| Hướng / stage | K chọn trên validation | F2 validation | F2 public test K tối ưu | F2 public test trước đó |
| --- | ---: | ---: | ---: | ---: |
| Official baseline | 4 | 0.12191358 | 0.13782738 | 0.13671849 |
| Image-to-text — dense | 9 | 0.18650634 | 0.22312197 | 0.21825867 |
| Image-to-text — reranker | 9 | 0.15792174 | 0.16126642 | 0.14670008 |
| Structured — dense | 6 | 0.15508257 | 0.15713564 | 0.15939168 |
| Structured — reranker | 10 | 0.19646763 | 0.22011844 | 0.19352547 |
| Fine-tune Visualized-BGE | 2 | 0.24595826 | 0.30231990 | 0.23845799 |

| Hướng / stage với K tối ưu | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| Official baseline | 0.08083333 | 0.17833333 | 0.22833333 |
| Image-to-text — dense | 0.04000000 | 0.28916667 | 0.41309524 |
| Image-to-text — reranker | 0.04166667 | 0.19750000 | 0.35166667 |
| Structured — dense | 0.06250000 | 0.21500000 | 0.35559524 |
| Structured — reranker | 0.08000000 | 0.25500000 | 0.40083333 |
| Fine-tune Visualized-BGE | 0.27309524 | 0.30226190 | 0.46035714 |

Recall giữ nguyên vì tính trên ranking trước cắt K. Baseline tuning dùng top K
điều luật duy nhất theo score, còn baseline cũ chọn top 5 vector nên so sánh F2
không chỉ phản ánh thay cutoff. Fine-tune với K=2 hiện có F2 public test cao nhất
trong các metrics đã lưu: 0.30231990. Không chọn lại K từ kết quả public test.

### Kết quả đã xác nhận

Các kết quả dưới đây được lấy từ metric đã lưu trên cùng 100 câu public test tại `data/public_test data/vlsp_2025_public_test.json`. Metric là F2 tính cho từng câu hỏi rồi lấy trung bình.

| Hướng | Biến thể / stage đã evaluate | F2 | Recall@1 | Recall@5 | Recall@10 | Ngày đánh giá |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Official baseline — Visualized-BGE | Final | 0.13671849 | 0.08083333 | 0.17833333 | 0.22833333 | 21/11/2026 |
| Image-to-text — BGE-M3 | Dense | 0.21825867 | 0.04000000 | 0.28916667 | 0.41309524 | 21/11/2026 |
| Image-to-text — BGE-M3 | BGE reranker | 0.14670008 | 0.04166667 | 0.19750000 | 0.35166667 | 21/11/2026 |
| Structured corpus + reranker | Dense | 0.15939168 | 0.06250000 | 0.21500000 | 0.35559524 | 21/11/2026 |
| Structured corpus + reranker | Reranked | 0.19352547 | 0.08000000 | 0.25500000 | 0.40083333 | 21/11/2026 |
| Fine-tune Visualized-BGE | Final — public test | 0.23845799 | 0.27309524 | 0.30226190 | 0.46035714 | 21/11/2026 |

Có **4 hướng đã hoàn thành** theo tiêu chí trên; dense và reranked là các stage của cùng một hướng. Người dùng xác nhận đã chạy lại từng hướng và có đánh giá; kết quả hiện tại được đối chiếu với metric và log pipeline ngày 21/11/2026.

Nguồn kết quả:

- Official baseline: `outputs/metrics/official_baseline_metrics.json`.
- Image-to-text: `outputs/metrics/img_to_txt_dense_metrics.json` và `outputs/metrics/img_to_txt_reranker_metrics.json`.
- Structured corpus + reranker: `outputs/metrics/structured_reranker_dense_metrics.json` và `outputs/metrics/structured_reranker_reranker_metrics.json`.
- Fine-tune Visualized-BGE: `outputs/metrics/finetune_visual_bge_metrics.json`.

Các file metric hiện tại không chứa ngày đánh giá. Ngày đánh giá được đối chiếu từ `runs/{hướng}/pipeline.log`; cả bốn pipeline đều ghi `PIPELINE SUCCEEDED` ngày 21/11/2026:

| Hướng | Thời điểm hoàn tất ghi trong log |
| --- | --- |
| Official baseline | 13:57:38 |
| Image-to-text | 16:43:15 |
| Structured corpus + reranker | 17:14:19 |
| Fine-tune Visualized-BGE | 18:59:22 |

F2 của ba hướng chạy lại (Official baseline, Image-to-text và Structured corpus + reranker) giữ nguyên so với checkpoint trước; bảng trên bổ sung đầy đủ Recall@1/5/10 từ các file metric hiện tại.

Trong các kết quả đã lưu ở trên, Fine-tune Visualized-BGE có F2 cao nhất: **0.23845799**.

Checkpoint này tổng hợp các kết quả có sẵn; không chạy lại code, đánh giá, benchmark hoặc thí nghiệm.
