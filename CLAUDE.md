# GAAMA-TQ: bối cảnh cho phiên Claude Code

Tệp này để một phiên Claude Code mới hiểu ngay bài báo đang làm, những gì đã quyết, và cách làm việc với Andrew. Đọc hết tệp này trước khi làm gì khác, rồi đọc `PLAN.md`.

## 1. Cách làm việc với Andrew

- Trả lời bằng tiếng Việt tự nhiên, thẳng, không khen xã giao. Xưng "mình", gọi "bạn". Hạn chế chèn tiếng Anh khi có từ thay thế (thuật ngữ kỹ thuật và tên mô hình thì giữ nguyên).
- Andrew là kỹ sư AI, có nền tảng backend, Docker, cloud. Không cần giải thích cơ bản về Python hay Git.
- Khi hỏi ý kiến: trả lời thẳng, đưa một khuyến nghị, không liệt kê mọi phương án.
- Hỏi trước khi chạy việc tốn hơn khoảng 20 USD API trong một lần, hoặc trước khi đổi hướng đã chốt ở mục 3.

## 2. Mục tiêu

- Viết một bài tạp chí Q1, nộp **Expert Systems with Applications (ESWA)** hoặc **Engineering Applications of Artificial Intelligence (EAAI)**, dự kiến nộp quý 1 hoặc quý 2 năm 2027. ESWA hợp hơn vì có nhiều bài RAG và bộ nhớ tác tử; EAAI có số chuyên đề Agentic AI.
- Mảng: Agentic AI, cụ thể là **bộ nhớ dài hạn dạng đồ thị cho tác tử LLM**.
- Kiểu bài: lấy một mô hình SOTA có mã nguồn (GAAMA), cải tiến kiến trúc, rồi so trực tiếp với bản gốc trong cùng điều kiện. Andrew chọn kiểu này vì nó chứng minh được rõ "bản của mình hơn bản gốc".
- Tài nguyên: Google Colab (có GPU), API OpenAI. Không dùng được dữ liệu nội bộ của công ty.

## 3. Những gì đã chốt (17/12/2026)

- **Bài gốc:** GAAMA, "Graph Augmented Associative Memory for Agents", arXiv 2603.27910 (Paul, Sharma, Sareen, Nagarro). Mã MIT: https://github.com/swarna-kpaul/gaama
- **Tên tạm của bản cải tiến:** GAAMA-TQ (T = temporal, Q = query-adaptive). Có thể đổi tên khi viết.
- **Hai đóng góp chính:**
  - **C1. Bộ dựng ngữ cảnh theo câu hỏi.** Thay hạn mức cố định của GAAMA (60 fact, 20 reflection, 80 episode, 1.000 từ) bằng chính sách chọn độ chi tiết bằng chứng theo loại câu hỏi: lúc nào dùng fact gọn, lúc nào kéo nguyên đoạn hội thoại gốc (episode) qua cạnh fact → episode, và dừng sớm khi điểm bằng chứng giảm để tiết kiệm token.
  - **C2. Hiệu lực thời gian và gộp fact mâu thuẫn.** Mỗi fact có mốc bắt đầu và kết thúc hiệu lực. Khi lưu fact mới, dò fact cũ giống hoặc mâu thuẫn, gộp hoặc đánh dấu bị thay thế (cạnh SUPERSEDES), thay vì giữ song song. Lúc truy xuất, hạ điểm fact đã hết hiệu lực và gắn mốc thời gian vào ngữ cảnh.
- **Trục thí nghiệm phụ:** chạy cả GPT-4o-mini (như bài gốc) và mô hình mở Qwen3-8B (Colab, vLLM).
- **Thành phần phụ nếu còn thời gian:** học trọng số truy xuất có giám sát (không RL). Không làm điểm chính vì HAGE đã làm bằng RL.
- **Để sau:** kiểm chứng trước khi GRAFT ghi ngược.

## 4. Quy tắc bắt buộc khi làm thí nghiệm

1. **Không bịa số.** Mọi con số trong `docs/expected-results.md` là MỤC TIÊU, chưa chạy. Không bao giờ chép chúng vào bảng kết quả hay bản thảo như kết quả thật. Bảng kiểm của thầy Thiện ghi rõ: "Không có số nào là ước lượng."
2. **Ghi lại mọi lần chạy** vào `results/RESULTS_LOG.md`: ngày, lệnh, commit, mô hình LLM, mô hình nhúng, giám khảo, seed, số câu, điểm, chi phí, thời gian.
3. **So sánh công bằng:** GAAMA gốc và GAAMA-TQ phải dùng cùng LLM, cùng mô hình nhúng (text-embedding-3-small), cùng giám khảo (GPT-4o-mini), cùng cách chấm điểm (fractional reward của GAAMA). Điểm này không so được với điểm J của bài khác, nên mọi hệ phải chạy lại theo cùng cách chấm.
4. **Không chỉnh tham số trên tập kiểm tra.** Chỉnh trên một phần LongMemEval (tập dev tự chia, ghi seed chia), báo cáo trên LoCoMo và phần còn lại của LongMemEval.
5. **Mỗi cấu hình chạy 3 lần**, báo trung bình, độ lệch chuẩn, và kiểm định như GAAMA làm: bootstrap ghép cặp theo câu và kiểm định t ghép cặp theo 10 hội thoại LoCoMo.
6. **Giữ bản gốc chạy lại được:** mọi thay đổi nằm sau cờ cấu hình (ví dụ `context_policy=fixed|adaptive`, `temporal=off|on`). Tắt cả hai cờ phải ra đúng GAAMA gốc.
7. Các runner MemoryArena trong repo GAAMA có `cleanup()` xoá thư mục output mặc định: **luôn truyền `--output`**.
8. Không commit khoá API. Dùng biến môi trường `OPENROUTER_API_KEY` (hoặc `OPENAI_API_KEY`).
9. **Cập nhật `JOURNAL.md` sau mỗi thí nghiệm hoặc mỗi quyết định** (vấn đề, ý tưởng, cách làm, lệnh và commit, kết quả đo được kèm run_id, nhận xét, bước tiếp). Số trong nhật ký chỉ là số đã đo; số mục tiêu ghi rõ là mục tiêu.

## 5. Số liệu bài gốc cần nhớ (LoCoMo-10, giám khảo GPT-4o-mini, fractional reward)

| Hệ | Tổng | Nhiều bước | Thời gian | Miền mở | Một bước |
|---|---|---|---|---|---|
| GAAMA | 79,1 | 72,4 | 74,3 | 47,0 | 86,8 |
| GAAMA + GRAFT | 79,4 | | | | |
| HippoRAG 2 | 78,2 | | | | |
| Bỏ đồ thị, chỉ tương đồng | 77,8 | | | | |
| RAG | 74,9 | | | | |
| Mem0 | 68,6 | | | | |
| MAGMA | 66,5 | | | | |
| A-Mem | 61,7 | | | | |

- Đồ thị chỉ góp +1,3 điểm so với tìm kiếm thuần (khoảng tin cậy 0,2 đến 2,3).
- MemoryArena trung bình: GAAMA 62,6, HippoRAG 2 61,2.
- GAAMA chưa chạy LongMemEval: đó là chỗ trống C2 nhắm vào.
- Chi tiết thêm: `docs/gaama-baseline.md`.
- **Số tự chạy lại (23/12/2026, run `20261223-070611_full`, qua OpenRouter):** GAAMA 80,19 tổng; Multi-hop 75,94; Temporal 77,47; Open Domain 46,54; Single Hop 86,50 (n = 1.540). **Đây là baseline GAAMA dùng cho mọi so sánh**, không dùng 79,1 của bài khi so với GAAMA-TQ.

## 6. Bản đồ tệp

- `PLAN.md`: kế hoạch đầy đủ (các giai đoạn, cổng quyết định, ma trận thí nghiệm, chi phí, mốc thời gian, dàn bài).
- `docs/context-history.md`: các hướng đã xét và vì sao bỏ. Đọc khi Andrew hỏi "sao không làm X".
- `docs/gaama-baseline.md`: GAAMA đọc kỹ, siêu tham số, lệnh chạy.
- `docs/related-work.md`: đối thủ phải trích và so, kèm chỗ còn hở.
- `docs/abstract-draft.md`: abstract nháp tiếng Việt và tiếng Anh.
- `docs/expected-results.md`: mục tiêu số liệu (CHƯA CHẠY).
- `docs/paper-outline.md`: dàn bài ESWA.
- `docs/writing-style.md`: tóm tắt cách viết rút ra từ bài Q1 của thầy Huỳnh Thế Thiện (người hướng dẫn của Andrew), kèm bảng kiểm.
- `docs/reference/`: bản xuất đầy đủ của hai tài liệu đã làm trước đó (tổng hợp Agentic AI trên ESWA/EAAI; học viết Q1 theo thầy Thiện).
- `JOURNAL.md`: nhật ký nghiên cứu và thực nghiệm theo ngày.
- `results/RESULTS_LOG.md`: sổ ghi kết quả thật.
- `scripts/setup_colab.sh`: lệnh dựng môi trường (chưa chạy thử).
- `gaama/`: mã GAAMA gốc (upstream commit 94b261c), sửa ở đây sau cờ cấu hình.
- `notebooks/00_reproduce_gaama_locomo.ipynb`: notebook Colab tái lập GAAMA trên LoCoMo (Giai đoạn 0).
- `notebooks/01_longmemeval_prepare_pilot.ipynb` và `gaama/evals/longmemeval/`: LongMemEval-S (thống kê, chia tập, dựng mỗi câu một đồ thị, chấm bằng hai giám khảo, ghi token). Đồ thị đã dựng ở Drive `longmemeval/ltm/<BUILD_ID>/`, dùng lại cho mọi nhánh chỉ đổi truy xuất.

## 7. Nơi chạy và lưu (chốt 21/12/2026)

- Máy của Andrew yếu (không GPU, RAM 7,6 GB): **mọi thí nghiệm chạy trên Google Colab**, đầu ra (đồ thị SQLite, kết quả thô, log) lưu ở Google Drive `MyDrive/gaama-tq/`.
- Mã và tài liệu ở GitHub `https://github.com/hieultph/gaama-tq` (nhánh `main`). **Làm xong việc gì thì commit và push.**
- **API qua OpenRouter (chốt 22/12/2026):** chat, giám khảo và nhúng đều đi qua OpenRouter với `openai/gpt-4o-mini` và `openai/text-embedding-3-small`, ghim nguồn phục vụ OpenAI. Không đổi mô hình nhúng khác. Khi báo kết quả và viết bài, ghi rõ chạy qua OpenRouter (có thể lệch nhẹ so với bài gốc gọi thẳng OpenAI); GAAMA gốc và GAAMA-TQ phải cùng nhà cung cấp.
- Khoá trong Colab Secrets: `OPENROUTER_API_KEY` (hoặc `OPENAI_API_KEY` nếu gọi thẳng), tuỳ chọn `GH_TOKEN`.

## 8. Đang ở đâu

- Giai đoạn 0 xong ngày 23/12/2026: tái lập GAAMA trên LoCoMo được 80,19 (bài báo 79,1 nằm trong khoảng tin cậy 95%). Xem `JOURNAL.md`.
- Tiếp theo: Giai đoạn 1 (LongMemEval). Kế hoạch đã nghiên cứu và ước chi phí: `docs/longmemeval-plan.md`. Đo thử vài câu trước khi chạy lớn.
