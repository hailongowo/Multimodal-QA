# Train data assisted img to txt

Hướng này tái lập phần truy hồi điều luật của [`text_based_rag` nguồn](https://github.com/trungnguyennhat/multimodal-legal-qa/tree/main/src/text_based_rag) cho Subtask 1, với structured corpus và caption đã có trong workspace.

## Chuẩn bị và embedding

- Đọc `data/structured_corpus/structured_corpus.jsonl`, tạo bằng preprocessor hiện có nếu thiếu. Mỗi điều được biểu diễn bằng tiêu đề, đoạn văn, nội dung ô bảng và caption ảnh tại vị trí figure. Caption corpus lấy theo `filename` từ `data/img_to_txt/corpus_image_captioning_transformers/image_captions.jsonl`.
- Chia phần thân điều luật thành các cửa sổ token có overlap, lặp lại tiêu đề và ID điều trong mỗi chunk. Cách chia cửa sổ thích ứng với schema structured corpus của workspace.
- Đọc toàn bộ `data/train data/vlsp_2025_train.json` làm kho ví dụ và `data/public_test data/vlsp_2025_public_test.json` để truy hồi rồi đánh giá. Ghép caption tương ứng từ `query_image_captioning_train/image_captions.jsonl` và `query_image_captioning_public_test/image_captions.jsonl` trong `data/img_to_txt` theo `query_id`, đối chiếu câu hỏi và tên ảnh. Nối các trường mô tả của item có `is_relevant: true` vào câu hỏi. Caption JSON có hàng rào Markdown được đọc sau khi bỏ hàng rào. Khi caption thiếu, không đọc được hoặc không có item phù hợp, dùng câu hỏi gốc.
- Dùng chung BGE-M3 cho corpus, train và public test. Lấy vector token CLS, chuẩn hóa L2 và giữ embedding trong bộ nhớ cho lần chạy. Model và phép tính cosine chạy trên device đã chọn.

## Truy hồi và đánh giá

1. Nhánh corpus tính cosine cho từng chunk rồi lấy điểm lớn nhất theo cặp `(law_id, article_id)`. Giữ top 5 điều làm ứng viên ban đầu.
2. Nhánh ví dụ lấy top 5 câu train theo cosine rồi chuyển nhãn của các câu này thành ứng viên. Một điều nhận điểm cao nhất trong số các ví dụ gán nhãn điều đó. Nhãn train ngoài structured corpus bị loại khỏi ứng viên. Nhãn public test được đọc để chấm kết quả.
3. Với cosine cao nhất của ví dụ train từ 0,82 trở lên, tập ứng viên là toàn bộ điều hợp lệ từ 3 ví dụ đầu và trọng số nhánh ví dụ là 0,9. Với cosine dưới 0,70, trọng số là 0,3. Khoảng giữa dùng 0,6 mặc định. Hai khoảng dưới 0,82 dùng hợp của top 5 corpus và ứng viên nhánh ví dụ. Nếu tập ứng viên ở ngưỡng cao rỗng, dùng tập hợp và trọng số mức giữa.
4. Trộn điểm theo trọng số, với mỗi cosine được đổi sang `(cosine + 1) / 2`. Tính điểm corpus cho mọi ứng viên và dùng 0 cho nhánh ví dụ khi ứng viên vắng mặt. Xuất toàn bộ tập ứng viên đã xếp hạng ở ngưỡng cao và tối đa 5 điều ở các trường hợp khác. Pipeline dùng một bộ điểm fusion làm kết quả cuối.
5. F2 tính trên danh sách xuất ra. Recall@1, @5 và @10 tính trên xếp hạng fusion trước khi cắt danh sách xuất, với độ sâu giới hạn bởi số ứng viên. Kết quả ghi vào `outputs/predictions/train_data_assisted_img_to_txt_predictions.json` và `outputs/metrics/train_data_assisted_img_to_txt_metrics.json`.

## Cấu hình

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--device` | `cuda` | Device cho encoder và cosine. Hỗ trợ `cpu`. |
| `--model` | `BAAI/bge-m3` | Model hoặc thư mục checkpoint tương thích BGE-M3. |
| `--batch-size` | `1` | Số văn bản mỗi lượt forward. |
| `--max-tokens` | `1024` | Giới hạn token của chunk và query, tính cả special tokens. |
| `--overlap-tokens` | `128` | Số token thân điều lặp lại giữa các chunk liên tiếp. |
| `--example-weight` | `0.6` | Trọng số nhánh ví dụ ở khoảng giữa và khi ngưỡng cao cần fallback. |
