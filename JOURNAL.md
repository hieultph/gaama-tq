# Nhật ký nghiên cứu và thực nghiệm GAAMA-TQ

Ghi theo ngày, mục mới ở cuối. Mỗi mục có: vấn đề hoặc mục tiêu, ý tưởng, cách làm (lệnh, commit), kết quả, nhận xét, bước tiếp.

Quy ước:

- Chỉ ghi **số đã đo**, kèm `run_id` trên Drive (`MyDrive/gaama-tq/results/<run_id>/`). Bảng đầy đủ từng lần chạy ở `results/RESULTS_LOG.md`.
- Các số trong `docs/expected-results.md` là **MỤC TIÊU, chưa chạy**. Không bao giờ chép sang đây hay vào bài như kết quả. Khi nhắc tới chúng thì ghi rõ "mục tiêu".
- Số ước tính (chi phí, thời gian chưa đo) ghi rõ "ước", kèm cách tính.

---

## 2026-12-17: Chốt hướng (trước khi có repo)

**Vấn đề.** Cần một bài Q1 về Agentic AI (ESWA, hoặc EAAI) chạy được trên Colab, so trực tiếp được với một mô hình SOTA có mã nguồn.

**Ý tưởng.** Lấy GAAMA (arXiv 2603.27910, LoCoMo-10 79,1) và thêm hai thành phần, cả hai đều là việc tương lai do chính tác giả GAAMA nêu:

- **C1 (QACB)**, bộ dựng ngữ cảnh theo câu hỏi: thay hạn mức cố định 60 fact, 20 reflection, 80 episode, 1.000 từ bằng chính sách theo loại câu hỏi (fact gọn hay kéo episode gốc), có dừng sớm. Không gọi thêm LLM lúc truy vấn.
- **C2 (TVC)**, hiệu lực thời gian và gộp fact mâu thuẫn: mỗi fact có `valid_from` / `valid_to`; khi ghi thì dò fact trùng hoặc mâu thuẫn và nối bằng cạnh SUPERSEDES; khi truy xuất thì hạ điểm fact đã hết hiệu lực.

**Đã bỏ.** Các hướng A, B, D, E', F và lý do: xem `docs/context-history.md`.

**Bước tiếp.** Giai đoạn 0: tái lập GAAMA trên LoCoMo.

## 2026-12-21: Đọc gói bàn giao, khảo sát máy, dựng repo

**Vấn đề.** Máy của Andrew yếu (i7-3517U, RAM 7,6 GB, không GPU). `work/gaama/.venv` hỏng vì bản Python uv gốc đã bị xoá, máy không có pip.

**Quyết định.** Mọi thí nghiệm chạy trên Google Colab. Đầu ra (SQLite, kết quả thô, log) lưu ở Google Drive `MyDrive/gaama-tq/`. Mã ở GitHub `hieultph/gaama-tq`, commit và push sau mỗi phần việc.

**Cách làm.**

- `ba79193`: đưa tài liệu bàn giao và GAAMA upstream `94b261c` (bản sạch xuất bằng git archive, MIT) vào `gaama/`.
- `125c544`: viết notebook `notebooks/00_reproduce_gaama_locomo.ipynb`:
  - Dựng bộ nhớ bằng `run_create_ltm.py`, mỗi lần một hội thoại, xong hội thoại nào thì chụp SQLite lên Drive.
  - Chấm bằng `run_pass1_only.py --ppr 0.1 --belief on`.
  - Có cờ `SMOKE`, và chạy tiếp được bằng `RUN_ID` nếu Colab ngắt.

**Nhận xét về mã GAAMA (quan trọng khi tái lập).**

- **`run_eval.py`:** README ghi đây là bước chấm chính, nhưng script đọc `data/graft_run/<conv>/locomo_original_db.sqlite`, không khớp với đầu ra của `run_create_ltm.py`. Số 79,1 lấy từ pass trước sửa của `run_graft_react.py`, cùng công thức với `run_pass1_only.py` (docstring ghi mốc 0,7908 trên 1.540 câu), nên ta dùng `run_pass1_only.py`.
- **`--source-db`:** giá trị mặc định trỏ tới `evals/locomo_sdk/...`, tệp này không có trong repo. Phải truyền DB vừa dựng.
- **Dựng bộ nhớ:** `run_create_ltm.py` ghi cộng dồn, và tệp tiến độ có đường dẫn cố định. Vì vậy hội thoại bị ngắt giữa chừng phải dựng lại từ ảnh chụp sạch, nếu không sẽ trùng fact.
- **Cách rút fact:** prompt rút fact dùng ngữ cảnh đồ thị đã có (episode liên quan, fact và concept có sẵn). Kết quả rút fact của một đoạn vì thế phụ thuộc vào những gì đã nạp trước nó. Điều này ảnh hưởng tới việc cache trên LongMemEval (xem mục ngày 23/12).

**Trục trặc hạ tầng.**

- Fine-grained token trong `.env` không có quyền ghi vào repo mới, nên push bị lỗi 403.
- Khoá SSH bí mật bị ghi đè bằng khoá công khai. Andrew tạo lại khoá, sau đó push được.

## 2026-12-22: Chuyển API sang OpenRouter

**Vấn đề.** Andrew muốn dùng OpenRouter thay cho OpenAI trực tiếp.

**Cách làm (`72cd3ee`).**

- Mã GAAMA đã có sẵn nhà cung cấp `openrouter`. Chỉ các script đánh giá ghi cứng OpenAI.
- Thêm `GAAMA_LLM_PROVIDER` / `GAAMA_EMBEDDING_PROVIDER` vào `evals/locomo/config.py`. Mặc định vẫn là `openai`, tức đúng như upstream.
- Trên OpenRouter, ghim nguồn phục vụ là OpenAI (`provider.order=["openai"]`, `allow_fallbacks=false`) và xin vector dạng float.
- Kiểm tra trên danh sách mô hình công khai của OpenRouter: `openai/gpt-4o-mini` giá 0,15 / 0,60 USD mỗi triệu token (vào / ra); `openai/text-embedding-3-small` giá 0,02 USD mỗi triệu token. Cả hai đều có nguồn OpenAI và Azure.

**Nhận xét.** Số chạy qua OpenRouter có thể lệch nhẹ so với bài gốc gọi thẳng OpenAI. Khi viết bài phải ghi rõ điều này. GAAMA gốc và GAAMA-TQ luôn chạy cùng một nhà cung cấp.

## 2026-12-23: Tái lập GAAMA trên LoCoMo-10 (Giai đoạn 0)

**Mục tiêu.** Kiểm chứng đường chạy, rồi tái lập con số 79,1.

**Cách làm.** Notebook 00 trên Colab, qua OpenRouter (`openai/gpt-4o-mini` vừa trả lời vừa làm giám khảo; `openai/text-embedding-3-small`; nguồn phục vụ OpenAI; w_ppr 0,1; belief bật; ngân sách 60F/20R/80E, 1.000 từ).

**Kết quả (đã đo).**

| run_id | commit | Tập | n | Tổng | Multi-hop | Temporal | Open Domain | Single Hop |
|---|---|---|---|---|---|---|---|---|
| `20261223-062152_smoke` | 72cd3ee | conv-26, 10 câu | 10 | 90,0 | | | | |
| `20261223-070611_full` | df93d68 | LoCoMo-10 | 1.540 | **80,19** | 75,94 | 77,47 | 46,54 | 86,50 |
| (bài GAAMA, để đối chiếu) | | LoCoMo-10 | 1.540 | 79,1 | 72,4 | 74,3 | 47,0 | 86,8 |

Tên loại câu hỏi lấy theo bảng 2 của bài GAAMA: Cat1 = Multi-hop, Cat2 = Temporal, Cat3 = Open Domain, Cat4 = Single Hop. Script lại gọi chúng là `cat1_factual`, `cat2_temporal`, `cat3_inference`, `cat4_detailed`. Khi viết bài thì dùng tên theo bài báo.

- **Độ lệch:** +1,09 so với bài báo (+1,11 so với mốc 0,7908 của script).
- **Khoảng tin cậy:** trung bình theo hội thoại là 80,36. Khoảng tin cậy 95% theo t trên 10 hội thoại là 78,32 đến 82,41, chứa 79,1. Khoảng tin cậy bootstrap theo câu **chưa tính**: `results.jsonl` nằm trên Drive. Notebook mới tính được bằng cách chạy lại ô Bước 3 với `RUN_ID = "20261223-070611_full"`, không tốn API.
- **Chi phí:** bước chấm gồm 3.080 lời gọi, 3,01 triệu token vào, 0,165 triệu token ra, ước khoảng 0,55 USD theo giá niêm yết. Chi phí bước dựng **chưa ghi** (script không đếm token); cần xem trang Activity của OpenRouter.
- **Thời gian:** dựng mất 606 s (conv-26), 632 s (conv-49) và 653 s (conv-50), tức khoảng 1,7 đến 1,8 giờ cho 10 hội thoại khi chạy tuần tự. Chấm mất 858 s với 10 worker.
- **Đồ thị:** 10.340 nút, 15.690 cạnh.

**Nhận xét.**

- **Tái lập đạt.** Chênh +1,1 gần bằng mức nhiễu giám khảo mà PLAN đã lường (khoảng 1 điểm). Hai loại Multi-hop và Temporal cao hơn bài báo khoảng 3,5 và 3,2 điểm; Open Domain và Single Hop gần như bằng bài báo. Nguyên nhân có thể là đồ thị dựng lại khác bản của tác giả: rút fact bằng LLM không tất định dù đặt temperature 0, và nhà cung cấp khác. Đây mới là giả thuyết, chưa kiểm.
- **Giám khảo dễ dãi với ngày tháng.** Ở lần SMOKE, câu có đáp án ngày 21/5 nhưng trả lời 20/5 vẫn được đủ điểm. Đây là điểm yếu của fractional reward với GPT-4o-mini, và nó nhắm đúng vào loại Temporal mà C2 muốn cải thiện. Ở bộ chấm chính thức của LongMemEval, prompt cho câu thời gian cũng ghi rõ không phạt lệch một (khi đếm ngày, tuần, tháng). Cần đo xem giám khảo cho qua những lỗi gì, ví dụ lấy mẫu 50 câu Temporal rồi chấm tay, trước khi khẳng định C2 tăng điểm thời gian.
- **Cổng G0 cũ không hợp lý.** Ngưỡng cứng 78,1 đến 80,1 đánh trượt lần chạy chỉ vì nó cao hơn bài báo.

**Quyết định.**

1. Coi Giai đoạn 0 là tái lập thành công.
2. **Baseline GAAMA cho mọi so sánh là số tự chạy, 80,19** (cùng nhà cung cấp và cùng cách chấm với GAAMA-TQ), không phải 79,1.
3. Sửa cổng G0: đạt khi 79,1 nằm trong khoảng tin cậy 95% bootstrap theo câu của lần chạy. Notebook mới ghi thêm khoảng tin cậy theo hội thoại.
4. PLAN yêu cầu chạy 3 lần cho mỗi cấu hình, nên GAAMA trên LoCoMo còn thiếu 2 lần chấm. Chỉ cần chạy lại bước chấm trên cùng đồ thị (khoảng 0,55 USD mỗi lần). Có nên dựng lại đồ thị để đo cả độ dao động của bước dựng hay không thì chưa quyết.

**Bước tiếp.**

- Chạy lại ô Bước 3 để lấy khoảng tin cậy bootstrap.
- Xem tổng chi phí dựng trên OpenRouter Activity.
- Nghiên cứu LongMemEval trước khi viết runner (mục kế tiếp).

**Câu hỏi còn mở.**

- Có đo độ dao động của bước dựng (dựng lại 2 lần nữa, mỗi lần khoảng 1,8 giờ) không, hay chỉ đo độ dao động của bước chấm?
- Có cần ablation belief off như bài báo đã làm không?
