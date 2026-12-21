# Dàn bài (ESWA, bài dài khoảng 9.000 đến 11.000 từ)

Theo khuôn rút ra từ bài của thầy Thiện (xem `writing-style.md`). Kiểm tra lại hướng dẫn tác giả của ESWA trước khi viết (giới hạn từ, highlights, định dạng tài liệu tham khảo).

## 1. Introduction (khoảng 1.200 từ)

Phễu năm tầng:
1. Tác tử LLM cần nhớ dài hạn qua nhiều phiên (ứng dụng: trợ lý cá nhân, chăm sóc khách hàng, tác tử doanh nghiệp).
2. Hướng cũ: cửa sổ ngữ cảnh dài, RAG phẳng, bộ nhớ trích fact (Mem0, A-Mem).
3. Hướng mới: bộ nhớ dạng đồ thị (HippoRAG 2, GAAMA) cho kết quả tốt nhất trên LoCoMo.
4. Hai vấn đề còn lại, mỗi "However" có lý do kỹ thuật:
   - Hạn mức đóng gói cố định, không theo câu hỏi → thừa token, thiếu chi tiết ở câu mở và nhiều bước.
   - Coi mọi fact là còn đúng → sai ở câu thời gian và thông tin đã thay đổi.
   - Câu gom: "Overall, these methods lack ...".
5. "To address the two abovementioned problems, we propose GAAMA-TQ ..."

Bốn đóng góp (khuôn của thầy: cả mô hình, khối 1, khối 2, đánh giá):
1. GAAMA-TQ: mở rộng GAAMA, không đổi cách dựng đồ thị gốc.
2. QACB (C1): cách làm và lợi ích.
3. TVC (C2): cách làm và lợi ích.
4. Đánh giá trên ba bộ, hai LLM, ablation, phân tích chi phí; lần đầu báo GAAMA trên LongMemEval.

Đoạn lộ trình: "The rest of this article is organized as follows."

## 2. Related Work (khoảng 1.500 từ)

Bốn nhóm, nhóm gần nhất để cuối (xem `related-work.md`). Có thể thêm một bảng so sánh tính năng các hệ (học hay luật, có thời gian không, có gọi LLM lúc truy vấn không, bộ dữ liệu).

## 3. Preliminaries: GAAMA (khoảng 600 từ)

Ôn lại cách dựng đồ thị, PPR, công thức điểm, đóng gói. Đặt ký hiệu dùng chung.

## 4. Proposed Method (khoảng 2.000 từ)

- 4.1 Tổng quan (một hình tổng quan).
- 4.2 QACB: phân loại câu hỏi, chính sách phân bổ, mở rộng fact → episode, dừng sớm (một hình, công thức, câu "X is suitable for ..., as ...").
- 4.3 TVC: trường thời gian, dò và phân loại quan hệ khi lưu, cạnh SUPERSEDES, hạ điểm khi truy xuất (một hình, thuật toán dạng mã giả).
- 4.4 Độ phức tạp và chi phí.

## 5. Experimental Setup (khoảng 1.000 từ)

Đoạn lộ trình (First, Then, Finally). Ba bộ dữ liệu kèm số câu từng tập và seed chia; LLM, nhúng, giám khảo, phần cứng (Colab GPU), số lần chạy; chỉ số (fractional reward, token, độ trễ, USD); câu về so sánh công bằng.

## 6. Results and Discussion (khoảng 2.500 từ)

- 6.1 Kết quả chính trên ba bộ (bảng, số tốt nhất in đậm).
- 6.2 Theo loại câu hỏi.
- 6.3 Ablation ("In summary, the ablation study ...").
- 6.4 Độ nhạy siêu tham số, giải thích giá trị chọn bằng đánh đổi.
- 6.5 Chi phí và hiệu quả ("đạt x% điểm với y% token").
- 6.6 Đổi LLM (Qwen3-8B).
- 6.7 Phân tích lỗi và ví dụ minh hoạ; chỗ thua nêu bằng số.

## 7. Conclusion (khoảng 280 từ)

Ba đoạn: tóm lại, hạn chế (đã xuất hiện ở phần kết quả), hướng tiếp theo có tên kỹ thuật cụ thể (ví dụ kiểm chứng trước khi ghi ngược, học chính sách bằng phản hồi).
