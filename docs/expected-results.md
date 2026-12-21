# Kết quả dự kiến (MỤC TIÊU, CHƯA CHẠY)

> Không chép bất kỳ số nào trong tệp này vào bảng kết quả hay bản thảo. Đây chỉ là mục tiêu để đặt cổng quyết định trong `PLAN.md`.

## So với GAAMA gốc (cùng LLM GPT-4o-mini, cùng giám khảo, fractional reward)

| Chỉ số | GAAMA (số bài báo) | Mục tiêu GAAMA-TQ | Thành phần chịu trách nhiệm |
|---|---|---|---|
| LoCoMo tổng | 79,1 | 80,5 đến 81,5 | C1 + C2 |
| LoCoMo thời gian | 74,3 | 77 đến 79 | C2 |
| LoCoMo nhiều bước | 72,4 | 73,5 đến 75 | C1 |
| LoCoMo miền mở | 47,0 | 49 đến 52 | C1 (kéo episode gốc) |
| LoCoMo một bước | 86,8 | giữ quanh mức này | |
| LongMemEval tổng | chưa có, phải tự chạy | hơn GAAMA 2 đến 4 điểm | chủ yếu C2 |
| LongMemEval cập nhật kiến thức, thời gian | chưa có | hơn GAAMA 3 đến 5 điểm | C2 |
| MemoryArena trung bình | 62,6 | không thấp hơn; tăng 0,5 đến 1,5 | C1 |
| Token ngữ cảnh mỗi câu | đến 1.000 từ | giảm 20 đến 30% | C1 (dừng sớm) |
| Chi phí ghi | 2 lượt LLM mỗi phiên | thêm khoảng 1 lời gọi nhỏ mỗi fact mới có ứng viên trùng | C2 |

## Cơ sở đặt mục tiêu

- Đồ thị của GAAMA chỉ hơn tìm kiếm thuần 1,3 điểm, nên các thay đổi ở tầng truy xuất thường cho mức tăng cỡ 1 đến 2 điểm.
- REALM tăng khoảng 2 điểm nhờ chỉnh lại cạnh.
- Bài Q1 của thầy Thiện thường tăng khoảng 1 điểm so với mô hình gốc, kèm trục hiệu quả.

## Kế hoạch dự phòng

- Nếu LoCoMo tăng dưới 1 điểm: dựa vào LongMemEval (nhóm cập nhật kiến thức, thời gian) và mức giảm token làm trục thắng chính, như các bài của thầy dùng trục hiệu quả.
- Nếu Qwen3-8B cho mức tăng lớn hơn GPT-4o-mini: nhấn mạnh trong bài rằng ngữ cảnh gọn có lợi hơn cho mô hình nhỏ (đây là giả thuyết, phải kiểm chứng).
