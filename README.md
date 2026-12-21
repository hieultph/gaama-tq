# GAAMA-TQ

Mã và tài liệu cho bài báo GAAMA-TQ: mở rộng GAAMA (bộ nhớ dài hạn dạng đồ thị cho tác tử LLM) bằng (C1) bộ dựng ngữ cảnh theo câu hỏi và (C2) hiệu lực thời gian cùng gộp fact mâu thuẫn. Bối cảnh đầy đủ: `CLAUDE.md`, kế hoạch: `PLAN.md`.

## Cấu trúc

- `gaama/`: mã GAAMA gốc, chép nguyên từ https://github.com/swarna-kpaul/gaama tại commit `94b261c2f7fdaa8f0e57fb887d31d0b076283772` (15/11/2026), giấy phép MIT (`gaama/LICENSE`). Mọi thay đổi của GAAMA-TQ sẽ nằm sau cờ cấu hình để tắt hết cờ vẫn ra đúng bản gốc.
- `notebooks/`: notebook chạy trên Google Colab.
- `docs/`: lịch sử chọn hướng, GAAMA đọc kỹ, đối thủ, abstract nháp, kết quả dự kiến (chỉ là MỤC TIÊU, chưa chạy), dàn bài, văn phong.
- `results/RESULTS_LOG.md`: sổ ghi kết quả thật. Đầu ra lớn (đồ thị SQLite, kết quả thô, log) để trên Google Drive, không đưa vào git.
- `scripts/setup_colab.sh`: dựng môi trường bằng dòng lệnh (Colab terminal hoặc Linux).

## Chạy trên Google Colab

1. Mở notebook từ GitHub trong Colab: File > Open notebook > GitHub, dán `hieultph/gaama-tq`, chọn `notebooks/00_reproduce_gaama_locomo.ipynb`.
2. Mục Secrets (biểu tượng chìa khoá): thêm `OPENAI_API_KEY` và bật quyền cho notebook. Thêm `GH_TOKEN` nếu repo để private.
3. Chạy lần đầu với `SMOKE = True` (mặc định: 1 hội thoại, 10 câu, vài cent) để kiểm tra đường chạy.
4. Đặt `SMOKE = False` để tái lập đủ LoCoMo-10 (1.540 câu) và so với 79,1 (cổng G0: 78,1 đến 80,1).
5. Nếu Colab ngắt: dán `RUN_ID` cũ vào ô cấu hình rồi chạy lại từ đầu; các hội thoại đã dựng và các nhánh đã chấm được bỏ qua.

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
