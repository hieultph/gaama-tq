# Gói bàn giao bài báo GAAMA-TQ

Gói này mang toàn bộ bối cảnh bài báo (mục tiêu, hướng đã chốt, số liệu bài gốc, đối thủ, kế hoạch, văn phong) sang một phiên Claude Code trên máy khác.

## Cách dùng

1. Giải nén vào thư mục dự án, ví dụ `~/research/gaama-tq/`.
2. (Nên làm) `git init` rồi commit gói này làm commit đầu tiên.
3. Mở Claude Code ở thư mục đó. Claude Code tự đọc `CLAUDE.md` khi bắt đầu.
4. Gõ lời nhắn đầu tiên, ví dụ:

   > Đọc CLAUDE.md, PLAN.md và các tệp trong docs/. Tóm tắt lại cho mình bài báo đang làm gì và bước tiếp theo, rồi bắt đầu Giai đoạn 0: fork và dựng GAAMA, tái lập kết quả LoCoMo.

5. Mã GAAMA sẽ được clone vào `work/gaama` (xem `scripts/setup_colab.sh`). Nên fork sang GitHub của bạn trước để lưu nhánh `tq`.

## Nội dung

- `CLAUDE.md`: bối cảnh, những gì đã chốt, quy tắc làm thí nghiệm, cách trao đổi.
- `PLAN.md`: kế hoạch theo giai đoạn, cổng quyết định, ma trận chạy, chi phí, mốc thời gian, rủi ro.
- `docs/`: lịch sử chọn hướng, GAAMA đọc kỹ, đối thủ, abstract nháp, kết quả dự kiến (chỉ là mục tiêu), dàn bài, văn phong.
- `docs/reference/`: bản xuất hai tài liệu đã làm trước (tổng hợp 33 bài Agentic AI trên ESWA/EAAI; học viết Q1 theo thầy Thiện).
- `results/`: sổ ghi kết quả thật, hiện trống.
- `scripts/setup_colab.sh`: dựng môi trường, chưa chạy thử.

Lập ngày 17/12/2026.
