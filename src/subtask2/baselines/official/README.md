# Baseline chính thức Subtask 2 — Vintern-3B-beta

Pipeline triển khai baseline trả lời câu hỏi của VLSP 2025 bằng `5CD-AI/Vintern-3B-beta`. Mỗi lượt suy luận dùng một ảnh, một câu hỏi và các lựa chọn nếu có. Mô hình dùng checkpoint có sẵn để suy luận zero-shot, độc lập với huấn luyện, corpus luật và kết quả Subtask 1. [Mã baseline VLSP](https://github.com/sonlam1102/VLSP2025-MLQA-TSR/blob/main/qa.py)

## Chuẩn bị dữ liệu và suy luận

1. Đọc `data/public_test data/vlsp_2025_public_test.json` và ghép mỗi `image_id` với `{image_id}.jpg` trong `data/public_test data/public_test_images/`. Pipeline kiểm tra mã câu hỏi trùng, ảnh thiếu và nhãn hợp lệ trước khi tải mô hình. Trường `answer` được giữ riêng để chấm điểm.
2. Chuyển ảnh sang RGB, chọn lưới gần nhất theo tỷ lệ rộng/cao và dùng diện tích ảnh để xử lý trường hợp bằng nhau như baseline chính thức. Resize bicubic rồi cắt thành các ô `448 × 448` theo thứ tự trái sang phải, trên xuống dưới. Khi có nhiều ô, thêm một thumbnail toàn ảnh vào cuối. Chuyển pixel thành tensor và chuẩn hóa theo mean/std ImageNet.
3. Dùng prompt tiếng Việt theo `qa.py`. Câu `Multiple choice` liệt kê các lựa chọn `A`, `B`, `C`, `D` theo thứ tự. Câu `Yes/No` yêu cầu trả lời `Đúng` hoặc `Sai`. Mỗi câu dùng một lượt `model.chat` với `<image>`, lịch sử rỗng, tối đa 5 token mới và `do_sample=False`.
4. Lưu `id` và nguyên văn `answer` do mô hình trả về theo thứ tự public test. Accuracy là tỷ lệ đáp án khớp chính xác với nhãn theo `id`. Câu trả lời có thêm nội dung, dấu câu hoặc khác chữ hoa/thường được tính sai nếu chuỗi khác nhãn. Đây là metric của Subtask 2.

Với Transformers 4.51.3, pipeline đặt attention `eager` trực tiếp trên cấu hình Qwen2 và giữ `use_sliding_window=False` theo checkpoint. Pipeline bỏ tham số `return_dict` do lớp Vintern cũ chuyển vào `generate`, vì Transformers đã tự truyền tham số này khi gọi lớp Qwen2.

## Cấu hình

| Mục | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--model` | `5CD-AI/Vintern-3B-beta` | ID checkpoint trên Hugging Face hoặc đường dẫn checkpoint cục bộ. Loader dùng `trust_remote_code=True`, tokenizer chậm và attention `eager` theo baseline. |
| `--device` | `cuda` | Dùng BF16 trên GPU hỗ trợ, tự chọn FP16 trên GPU thiếu BF16 gốc. Setting `cpu` dùng FP32. |
| `--max-tiles` | `12` | Số ô ảnh tối đa, từ 1 đến 12. Thumbnail là ô bổ sung khi có nhiều ô. Giá trị nhỏ hơn giảm số token ảnh. |
| Môi trường | Python `3.13`, Transformers `4.51.3`, Tokenizers `0.21.4` | `requirements2.txt` gốc ghim cặp Transformers/Tokenizers. Tokenizers có wheel `abi3` cho Windows x64. Transformers 4.51.3 nhận diện FlashAttention là import tùy chọn trong mã Vintern khi chạy `eager`. [Wheel Tokenizers](https://pypi.org/project/tokenizers/0.21.4/#files) · [Bộ tải mã](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/dynamic_module_utils.py#L129) |

## Kết quả

- `outputs/predictions/subtask2_official_baseline_predictions.json` chứa danh sách `{id, answer}`.
- `outputs/metrics/subtask2_official_baseline_metrics.json` chứa `accuracy` trong khoảng `[0, 1]`.
