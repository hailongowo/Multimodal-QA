# Train data assisted txt

Pipeline dùng BGE-M3 để truy hồi điều luật từ văn bản pháp luật và các câu hỏi train tương tự. Hai nhánh dùng cùng cách xếp hạng và trộn điểm với `train_data_assisted_img_to_txt`.

## Chuẩn bị dữ liệu và embedding

- Đọc `data/structured_corpus/structured_corpus.jsonl`. Nếu thiếu, preprocessor tạo corpus từ JSON luật gốc. Văn bản đưa vào encoder gồm ID, tiêu đề, đoạn văn và nội dung ô bảng. Pipeline bỏ qua block hình và không đọc tệp ảnh hay caption sinh từ ảnh. Chú thích gốc nằm trong đoạn văn vẫn được giữ.
- Chia thân điều thành cửa sổ token có overlap và lặp lại ID, tiêu đề ở đầu mỗi chunk.
- Đọc `data/train data/vlsp_2025_train.json` làm kho ví dụ và `data/public_test data/vlsp_2025_public_test.json` làm tập đánh giá. Chỉ trường `question` đi vào encoder. Loại khỏi kho ứng viên các nhãn train ngoài corpus. Trường `image_id` được sao chép vào prediction theo định dạng của repo.
- BGE-M3 lấy vector CLS chuẩn hóa L2 cho chunk và câu hỏi. Embedding giữ trong bộ nhớ của lần chạy. Encoder và phép tính cosine dùng device đã chọn.

## Truy hồi và đánh giá

1. Nhánh corpus lấy cosine lớn nhất giữa câu hỏi và các chunk của mỗi điều luật, rồi giữ 5 điều đầu làm ứng viên.
2. Nhánh ví dụ tìm 5 câu train gần nhất theo cosine. Mỗi điều nhận điểm của câu gần nhất có gán nhãn điều đó.
3. Nếu cosine của câu train gần nhất đạt ít nhất 0,82, dùng nhãn hợp lệ của 3 câu train đầu làm tập ứng viên và đặt trọng số nhánh ví dụ là 0,9. Nếu tập này rỗng, hợp nhất ứng viên của hai nhánh và dùng `--example-weight`. Với cosine dưới 0,82, hợp nhất ứng viên của hai nhánh và dùng trọng số 0,3 khi dưới 0,70 hoặc `--example-weight` khi từ 0,70 trở lên.
4. Đổi điểm cosine sang `(cosine + 1) / 2` rồi tính tổng có trọng số. Mọi ứng viên đều dùng điểm corpus. Điều vắng ở nhánh ví dụ nhận 0 cho nhánh đó. Xuất toàn bộ ứng viên đã xếp hạng khi ngưỡng cao áp dụng thành công và tối đa 5 điều trong các trường hợp khác.
5. F2 tính trên danh sách prediction. Recall@1, @5 và @10 tính trên xếp hạng trước khi cắt prediction, với độ sâu tối đa bằng số ứng viên. Nhãn public test dùng để chấm điểm.

Kết quả ghi vào `outputs/predictions/train_data_assisted_txt_predictions.json` và `outputs/metrics/train_data_assisted_txt_metrics.json`.

## Cấu hình

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--device` | `cuda` | Device cho encoder và cosine. Hỗ trợ `cpu`. |
| `--model` | `BAAI/bge-m3` | Tên model hoặc thư mục checkpoint tương thích BGE-M3. |
| `--batch-size` | 1 | Số văn bản mỗi lượt forward, tối thiểu 1. |
| `--max-tokens` | 1024 | Giới hạn token của chunk và câu hỏi, gồm special tokens. Tối đa 8192. |
| `--overlap-tokens` | 128 | Số token thân điều lặp giữa các chunk, từ 0 đến dưới `max-tokens - 2`. |
| `--example-weight` | 0.6 | Trọng số nhánh ví dụ ở khoảng giữa và khi tập ứng viên ngưỡng cao rỗng. Giá trị trong khoảng (0, 1). |
