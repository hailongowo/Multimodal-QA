# Subtask 2 — Vintern-3B-beta với điều luật tham chiếu chuẩn

Cấu hình oracle dùng nhãn `relevant_articles` trong `data/public_test data/vlsp_2025_public_test.json` để bổ sung căn cứ pháp lý vào prompt. Accuracy đo khả năng trả lời trong điều kiện đã biết các tham chiếu chuẩn. Nhãn `answer` được giữ riêng để chấm điểm.

1. Đọc câu hỏi, ghép ảnh theo `image_id` và kiểm tra dữ liệu như baseline. Tra mỗi cặp `(law_id, article_id)` trong `data/structured_corpus/structured_corpus.jsonl` theo `(document_id, id)`. Khi tra trực tiếp thất bại, chuẩn hóa hai tham chiếu đã đối chiếu với corpus là `36/2024/QH15 · 11.0` thành `11` và `QCVN 41:2024/BGTVT · F5` thành `F.5`. Bỏ tham chiếu trùng và ghi log theo ID câu hỏi nếu tham chiếu chưa có bản khớp. Mã `D.11` hiện chưa có mục điều tương ứng trong structured corpus.
2. Tạo văn bản theo thứ tự các tham chiếu trong nhãn, gồm mã nguồn, tiêu đề, đoạn văn, nội dung ô bảng và mô tả hình theo tên file nếu có trong `data/img_to_txt/corpus_image_captioning_transformers/image_captions.jsonl`. Chia ngân sách token còn lại cho các điều còn lại, cắt phần cuối của mục vượt hạn mức. Ghép văn bản vào sau `<image>` và trước câu hỏi, phương án cùng chỉ dẫn trả lời. Câu thiếu toàn bộ ngữ cảnh dùng prompt baseline.
3. Dùng chung tiền xử lý ảnh và suy luận với baseline. Ảnh RGB được chia thành các ô 448 × 448, thêm thumbnail khi có nhiều ô và chuẩn hóa ImageNet. Vintern xử lý từng câu độc lập, tắt sampling và sinh tối đa 5 token mới.
4. Ghi đáp án nguyên văn theo thứ tự public test vào `outputs/predictions/subtask2_oracle_context_predictions.json` dưới dạng danh sách `{id, answer}`. Ghi Accuracy đối chiếu chuỗi chính xác theo `id` trên toàn tập vào `outputs/metrics/subtask2_oracle_context_metrics.json`.

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--device` | `cuda` | GPU dùng BF16 nếu hỗ trợ, FP16 nếu thiếu BF16 gốc. CPU dùng FP32. |
| `--model` | `5CD-AI/Vintern-3B-beta` | ID checkpoint hoặc đường dẫn checkpoint cục bộ. |
| `--max-tiles` | `12` | Số ô ảnh tối đa từ 1 đến 12 trước khi thêm thumbnail. |
| `--context-tokens` | `2048` | Ngân sách token dương cho các đoạn điều luật trên mỗi câu, tính bằng tokenizer Vintern. |
