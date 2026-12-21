# Văn phong và bảng kiểm (rút từ bài Q1 của thầy Huỳnh Thế Thiện)

Bản đầy đủ, có câu trích thật và mẫu câu cho từng phần: `reference/hoc-viet-q1-thay-thien.md`. Tệp này chỉ giữ ý chính và bảng kiểm để dùng nhanh khi viết.

## Ý chính

- Tên mô hình viết tắt có nghĩa, mỗi khối mới một tên riêng (ví dụ QACB, TVC), dùng thống nhất.
- Abstract 7 bước: tầm quan trọng, hướng hiện tại, "we introduce", gốc ý tưởng, các khối, số liệu gắn tên bộ dữ liệu, câu chốt.
- Mở đầu là phễu 5 tầng; mỗi "However" phải có lý do kỹ thuật; mỗi khoảng trống khớp một đóng góp.
- Phương pháp: mỗi khối nói khối cũ thiếu gì, khối mới làm gì, vì sao.
- Kết quả: mỗi đoạn có số, lý do, cái giá, kết luận nhỏ. Chỗ thua nêu bằng số rồi chuyển sang thước đo hiệu quả.
- Từ mạnh chỉ đi với số liệu; lý giải chưa kiểm chứng dùng "potentially", "likely", "may".
- Không có số ước lượng trong bảng. (Bài CosPoint có vài số ghi "estimated" trong ablation; đừng bắt chước.)

## Bảng kiểm trước khi nộp bài

Em đặt bài của mình cạnh danh sách này. Dòng nào chưa đánh dấu được thì sửa xong rồi mới nộp.

### Tiêu đề và tên

- [ ] Tiêu đề có tên mô hình, cách làm chính, bài toán và loại dữ liệu.
- [ ] Tên mô hình là viết tắt có nghĩa, đọc lên được, giải thích đầy đủ một lần ở lần đầu nhắc tới.
- [ ] Mỗi khối mới có tên viết tắt riêng và dùng thống nhất từ đầu đến cuối.
- [ ] Từ khoá không sai chính tả và có chứa ý tưởng chính.

### Abstract

- [ ] Đủ bảy bước: tầm quan trọng, hướng hiện tại, “we introduce”, gốc ý tưởng, các khối, số liệu, câu chốt.
- [ ] Có ít nhất một con số kết quả gắn với tên bộ dữ liệu.
- [ ] Có số tham số nếu mô hình nhẹ là điểm mạnh.
- [ ] Có tên các đối thủ bị vượt, hoặc câu cân bằng độ chính xác và hiệu quả nếu không đứng đầu mọi nơi.
- [ ] Khoảng 200 đến 250 từ cho bài dài, khoảng 100 từ cho thư ngắn.

### Mở đầu

- [ ] Đủ năm tầng phễu: bài toán, hướng cũ, hướng mới, vấn đề còn lại, “To address”.
- [ ] Mỗi “However” nói lý do kỹ thuật, không chỉ nói “còn hạn chế”.
- [ ] Số vấn đề nêu ra được đếm rõ (“the two abovementioned problems”).
- [ ] Có một câu gom khoảng trống (“Overall, these methods lack...”).
- [ ] Mỗi vế của khoảng trống khớp với một đóng góp.
- [ ] Bốn đóng góp: cả mô hình, khối 1, khối 2, đánh giá. Mỗi đóng góp khối có cách làm và lợi ích.
- [ ] Có đoạn lộ trình “The rest of this article is organized as follows” (bài dài).

### Related Work

- [ ] Chia thành nhóm có tên, nhóm gần mình nhất để cuối.
- [ ] Mỗi công trình có việc nó làm, điểm mạnh, và một điểm yếu viết mềm.
- [ ] Nhóm cuối kết bằng câu “motivating the need for... such as the proposed \[tên\]”.
- [ ] Có một hình so sánh kiến trúc nếu đề xuất kiến trúc mới.

### Phương pháp

- [ ] Mở bằng câu đặt mô hình vào dòng nghiên cứu, hoặc mục ôn lại mô hình gốc.
- [ ] Có một hình tổng quan và mỗi khối quan trọng một hình.
- [ ] Mỗi khối: khối cũ thiếu gì, khối mới làm gì, vì sao làm vậy.
- [ ] Ký hiệu nào cũng được giải thích ngay sau công thức, hoặc gom trong một bảng ký hiệu.
- [ ] Sau công thức quan trọng có một câu nói vì sao (“X is suitable for..., as...”).
- [ ] Ý tưởng chưa có chứng minh toán học được nói là giả thuyết, có ví dụ cụ thể, và hẹn kiểm chứng bằng ablation.

### Thiết lập thí nghiệm

- [ ] Có đoạn lộ trình đầu phần thí nghiệm (First, Then, Finally).
- [ ] Ba bộ dữ liệu cho bài dài, có số lớp và số mẫu từng tập, có mã mẫu nếu tự chia.
- [ ] Ghi phần cứng, phần mềm, siêu tham số, hàm mất mát, tăng cường dữ liệu, số lần chạy lấy trung bình.
- [ ] Viết đầy đủ tên chỉ số ở lần đầu, có cả chỉ số độ phức tạp (tham số, thời gian, FLOPs).
- [ ] Có câu về so sánh công bằng (giữ siêu tham số của mô hình gốc, hoặc đánh giá cả điều kiện lý tưởng và thực tế).
- [ ] Đã giải thích trước nếu điều kiện dữ liệu khiến số thấp hơn số trong bài khác.

### Ablation, so sánh, độ phức tạp

- [ ] Ablation bỏ từng khối một, tên biến thể nhìn là hiểu.
- [ ] Mỗi đoạn kết quả có đủ: số, lý do, cái giá, kết luận nhỏ.
- [ ] Có đoạn “In summary, the ablation study...” chốt phần ablation.
- [ ] Giá trị siêu tham số được chọn có giải thích bằng đánh đổi.
- [ ] Chỗ thua đối thủ được nêu bằng số, rồi đổi sang thước đo hiệu quả.
- [ ] Độ phức tạp nói bằng tỷ lệ “gấp k lần” hoặc “đạt x% với y% tham số”.
- [ ] Có bảng theo từng lớp và hình minh họa có khoanh vùng chỗ khác biệt.
- [ ] Số tốt nhất in đậm và chân bảng nói rõ điều đó.
- [ ] Không có số nào là ước lượng. Số nào vào bảng cũng đã chạy thật.

### Kết luận

- [ ] Ba đoạn: tóm lại, hạn chế, hướng tiếp theo. Khoảng 280 từ cho bài dài.
- [ ] Hạn chế ở kết luận đã xuất hiện trong phần so sánh, kèm nguyên nhân có thể.
- [ ] Mỗi hạn chế có một hướng tiếp theo, có tên kỹ thuật cụ thể.

### Văn phong và soát lỗi

- [ ] Dùng “we”, “our” chủ động. Hiện tại cho mô hình của mình, quá khứ cho công trình của người khác.
- [ ] Từ mạnh chỉ đi với số liệu. Lý giải chưa kiểm chứng dùng “potentially”, “likely”, “may”.
- [ ] Đã soát chính tả tiêu đề mục, từ khoá, tên riêng.
- [ ] Đã đối chiếu mọi câu “as mentioned in Section X” với đúng mục.
- [ ] Đã chuẩn bị sẵn phần reviewer hay đòi thêm: bộ dữ liệu thứ ba, phân tích độ phức tạp, đoạn giải thích vì sao cơ chế mới tốt hơn.
