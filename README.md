# GAAMA-TQ

Mã và tài liệu cho bài báo GAAMA-TQ: mở rộng GAAMA (bộ nhớ dài hạn dạng đồ thị cho tác tử LLM) bằng (C1) bộ dựng ngữ cảnh theo câu hỏi và (C2) hiệu lực thời gian cùng gộp fact mâu thuẫn. Bối cảnh đầy đủ: `CLAUDE.md`, kế hoạch: `PLAN.md`.

## Cấu trúc

- `gaama/`: mã GAAMA gốc, chép nguyên từ https://github.com/swarna-kpaul/gaama tại commit `94b261c2f7fdaa8f0e57fb887d31d0b076283772` (15/11/2026), giấy phép MIT (`gaama/LICENSE`). Mọi thay đổi của GAAMA-TQ sẽ nằm sau cờ cấu hình để tắt hết cờ vẫn ra đúng bản gốc.
- `notebooks/`: notebook chạy trên Google Colab.
- `docs/`: lịch sử chọn hướng, GAAMA đọc kỹ, đối thủ, abstract nháp, kết quả dự kiến (chỉ là MỤC TIÊU, chưa chạy), dàn bài, văn phong.
- `JOURNAL.md`: nhật ký nghiên cứu và thực nghiệm.
- `results/RESULTS_LOG.md`: sổ ghi kết quả thật. `results/notebook_runs/`: bản notebook đã chạy (có output) của từng lần chạy lớn. Đầu ra lớn (đồ thị SQLite, kết quả thô, log) để trên Google Drive, không đưa vào git.
- `scripts/setup_colab.sh`: dựng môi trường bằng dòng lệnh (Colab terminal hoặc Linux).
- `notebooks/01_longmemeval_prepare_pilot.ipynb`: LongMemEval-S. `STAGE="prepare"` để thống kê và chia tập (không tốn API); `STAGE="pilot"` để chạy thử 3 câu, có ghi token. Mã nằm ở `gaama/evals/longmemeval/` (`prepare_data.py`, `run_build.py`, `run_qa.py`).
- `scripts/make_nb_01_longmemeval.py`: sinh lại notebook 01.
- `scripts/make_nb_00_reproduce.py`: sinh lại notebook 00 (`python3 scripts/make_nb_00_reproduce.py notebooks/00_reproduce_gaama_locomo.ipynb`).

Thay đổi so với GAAMA gốc trong `gaama/` (đều có dấu `GAAMA-TQ` trong mã, mặc định tắt):
- `evals/locomo/config.py`, `run_create_ltm.py`, `run_graft_react.py`, `run_pass1_only.py`: chọn nhà cung cấp qua biến môi trường; `run_pass1_only.py` ghi thêm nhà cung cấp, mô hình nhúng và số token vào `summary.json`.
- `adapters/providers.py`, `openai_llm.py`, `openai_embedding.py`: trên OpenRouter, ghim nguồn phục vụ và xin vector dạng float. Không ảnh hưởng khi gọi OpenAI trực tiếp.

## Chạy trên Google Colab

1. Mở notebook từ GitHub trong Colab: File > Open notebook > GitHub, dán `hieultph/gaama-tq`, chọn `notebooks/00_reproduce_gaama_locomo.ipynb`.
2. Mục Secrets (biểu tượng chìa khoá): thêm `OPENROUTER_API_KEY` và bật quyền cho notebook. Thêm `GH_TOKEN` nếu repo để private. (Gọi thẳng OpenAI: đặt `PROVIDER = "openai"` trong notebook và thêm `OPENAI_API_KEY`.)
3. Chạy lần đầu với `SMOKE = True` (mặc định: 1 hội thoại, 10 câu, vài cent) để kiểm tra đường chạy.
4. Đặt `SMOKE = False` để tái lập đủ LoCoMo-10 (1.540 câu) và so với 79,1 (cổng G0: 79,1 nằm trong khoảng tin cậy 95% bootstrap của lần chạy). Đã chạy ngày 23/12/2026: 80,19, xem `JOURNAL.md`.
5. Nếu Colab ngắt: dán `RUN_ID` cũ vào ô cấu hình rồi chạy lại từ đầu; các hội thoại đã dựng và các nhánh đã chấm được bỏ qua.

**Nhà cung cấp API:** mặc định mọi lời gọi (rút fact, trả lời, giám khảo, nhúng) đi qua OpenRouter với đúng mô hình của bài gốc: `openai/gpt-4o-mini` và `openai/text-embedding-3-small`, ghim nguồn phục vụ là OpenAI (`GAAMA_OPENROUTER_PROVIDER=openai`, không cho chuyển sang Azure). Số có thể lệch nhẹ so với gọi thẳng OpenAI như bài gốc; ghi rõ nhà cung cấp khi báo kết quả. Công tắc nằm ở biến môi trường `GAAMA_LLM_PROVIDER` / `GAAMA_EMBEDDING_PROVIDER` (`openai` hoặc `openrouter`); không đặt gì thì chạy đúng như GAAMA gốc (OpenAI trực tiếp).

Không cần GPU cho GAAMA với GPT-4o-mini (chỉ gọi API). GPU chỉ cần khi phục vụ Qwen3-8B bằng vLLM.

Kết quả trên Drive, thư mục `MyDrive/gaama-tq/`:

- `ltm/<RUN_ID>/`: `locomo_memory.sqlite`, `blobs/`, `create_ltm_progress.json` (ảnh chụp sau mỗi hội thoại).
- `results/<RUN_ID>/`: `run_meta.json`, `<nhánh>/results.jsonl`, `<nhánh>/summary.json`, `run_summary.json`.
- `logs/<RUN_ID>/`: log đầy đủ của từng lệnh.

Sau mỗi lần chạy thật, chép một dòng vào `results/RESULTS_LOG.md`.

## Quy tắc

- Không commit khoá API hay `.env`.
- Không chép số trong `docs/expected-results.md` vào bảng kết quả: đó là mục tiêu, chưa chạy.
- Commit và push sau mỗi phần việc.
