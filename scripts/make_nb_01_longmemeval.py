"""Generate notebooks/01_longmemeval_prepare_pilot.ipynb (python3 make_nb_01_longmemeval.py <out>)."""
import json, sys

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
<a href="https://colab.research.google.com/github/hieultph/gaama-tq/blob/main/notebooks/01_longmemeval_prepare_pilot.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>
""")

md("""
# 01. LongMemEval-S: thống kê, chia tập, chạy thử, dev100 (Giai đoạn 1)

Kế hoạch và lý do: `docs/longmemeval-plan.md`. Notebook có ba chế độ, chọn bằng `STAGE`:

- **`STAGE = "prepare"`** (mặc định, **không tốn API**, chỉ CPU): tải `longmemeval_s_cleaned.json` (277 MB, MIT) từ Hugging Face về Drive, thống kê kích thước lịch sử, số đoạn GAAMA, độ trùng phiên, rồi chia tập phân tầng (dev 100, phần còn lại làm test pool, 3 câu chạy thử) với seed cố định.
- **`STAGE = "pilot"`** (**tốn API, ước 1 đến 3 USD**): dựng bộ nhớ GAAMA gốc cho 3 câu chạy thử (mỗi câu một DB riêng), trả lời, chấm bằng hai giám khảo:
  - giám khảo GAAMA (fractional reward, gpt-4o-mini), giống LoCoMo;
  - giám khảo chính thức của LongMemEval (prompt theo loại câu lấy thẳng từ `evaluate_qa.py`, commit đã ghim; mô hình `gpt-4o-2024-08-06`).
  Mọi lời gọi đều ghi token. Ô cuối tính chi phí và thời gian thật trên mỗi đoạn, rồi ngoại suy cho dev 100, test 200/400 và đủ 500 câu.
- **`STAGE = "dev"`** (**tốn API, ước ~18 USD, ~6,5 giờ với 12 tiến trình**, chỉ chạy khi đã được duyệt): dựng 100 câu dev (tập chia theo nhóm), rồi chấm mọi nhánh trong `ARMS` bằng hai giám khảo. **Giám khảo chính thức là chỉ số chính**; giám khảo GAAMA là phụ. Ngữ cảnh truy xuất của từng câu được lưu trong `results.jsonl`. Hiện chỉ có nhánh GAAMA gốc (C1/C2 chưa cài).
  Nếu Colab ngắt hoặc chạm `STOP_AFTER_HOURS`: mở lại, **dán RUN_ID cũ**, Run all. Câu đã dựng/đã chấm được bỏ qua. Ô chấm chỉ chạy khi đủ 100 câu đã dựng.

Đồ thị đã dựng lưu ở `MyDrive/gaama-tq/longmemeval/ltm/<BUILD_ID>/<question_id>/` và **không bị sửa** khi chấm (chấm trên bản sao). Mọi nhánh chỉ đổi truy xuất (C1, ablation) dùng lại các đồ thị này. Nếu C2 làm thành lượt gộp sau khi dựng thì cũng đọc từ đây; nếu C2 gộp ngay lúc ghi thì dựng vào một `BUILD_ID` khác.

**Chạy tiếp khi Colab ngắt:** chạy lại từ đầu với cùng `BUILD_ID` và `RUN_ID`. Câu đã dựng xong (có `build_meta.json`) và câu đã chấm xong (có trong `results.jsonl`) được bỏ qua.

Secrets cần có: `OPENROUTER_API_KEY` (khi `STAGE` là `"pilot"` hoặc `"dev"`); thêm `GH_TOKEN` nếu repo để private.
""")

code("""
# ===== Cấu hình =====
import datetime, os

STAGE = "prepare"            # "prepare" (không tốn API) | "pilot" (3 câu, ~1 USD) | "dev" (100 câu, ~18 USD, cần duyệt)
SPLIT = {"prepare": "pilot", "pilot": "pilot", "dev": "dev"}[STAGE]
BUILD_ID = "s_cleaned__gaama_v1"   # bộ đồ thị: dữ liệu + cách nạp (GAAMA gốc). C2 gộp lúc ghi sẽ dùng BUILD_ID khác.
RUN_ID = ""                  # trống = lần chấm mới; dán RUN_ID cũ để chạy tiếp
SEED = 2026
DEV_SIZE = 100
SPLIT_METHOD = "grouped"   # v2: câu anh em (X/X_abs, id liền kề cùng bằng chứng) luôn cùng một phía
PILOT_IDS = "7024f17c,945e3d21,gpt4_2c50253f"   # giữ cố định từ v1 để số đo chi phí so được

REPO_URL = "https://github.com/hieultph/gaama-tq.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/gaama-tq"
HF_REPO = "xiaowu0162/longmemeval-cleaned"
HF_FILE = "longmemeval_s_cleaned.json"
LME_REPO = "https://github.com/xiaowu0162/LongMemEval.git"
LME_COMMIT = "9e0b455f4ef0e2ab8f2e582289761153549043fc"   # ghim bản evaluate_qa.py đã đọc ngày 23/12/2026

PROVIDER = "openrouter"
EMBEDDING_PROVIDER = PROVIDER
OPENROUTER_UPSTREAM = "openai"
OFFICIAL_JUDGE = "gpt-4o-2024-08-06"
BUILD_PROCS = 12             # số câu dựng song song. Dựng bị giới hạn bởi độ trễ API (pilot: 3 tiến trình
                             # không làm chậm nhau), nên 12-16 là hợp lý; giữ số dư OpenRouter > ~20 USD để
                             # tránh lỗi 402 do ngân sách đang chạy dở (in-flight budget).
STOP_AFTER_HOURS = 10.5      # không bắt đầu câu mới sau ngần này giờ (Colab ~12 h); chạy lại để tiếp tục
QA_WORKERS = 8

# Các nhánh chấm (mỗi nhánh dùng lại cùng đồ thị). Hiện chỉ có GAAMA gốc, cấu hình bài báo
# (giống nhánh ppr0.1 của LoCoMo). C1/C2 sẽ thêm vào đây khi đã cài, sau cờ cấu hình.
ARMS = {
    "gaama_ppr0.1": ["--ppr", "0.1", "--belief", "on", "--date-in-answer", "on"],
}
ARM = "gaama_ppr0.1"         # nhánh dùng cho ô tổng hợp pilot
ARM_FLAGS = ARMS[ARM]

if not RUN_ID:
    RUN_ID = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S") + f"_lme_{SPLIT}"
print("STAGE =", STAGE, "| BUILD_ID =", BUILD_ID, "| RUN_ID =", RUN_ID)
""")

code("""
# ===== Drive và thư mục =====
from google.colab import drive
drive.mount("/content/drive")
LME = f"{DRIVE_ROOT}/longmemeval"
DATA_DRIVE = f"{LME}/data"
SPLITS = f"{LME}/splits/seed{SEED}_dev{DEV_SIZE}_{SPLIT_METHOD}"   # v1 cũ: seed2026_dev100 (có rò rỉ, giữ để đối chiếu)
STORE = f"{LME}/ltm/{BUILD_ID}"
RES = f"{LME}/results/{RUN_ID}"
LOGS = f"{LME}/logs/{RUN_ID}"
for d in (DATA_DRIVE, SPLITS, STORE, RES, LOGS):
    os.makedirs(d, exist_ok=True)
WORK = "/content/work/lme"
os.makedirs(WORK, exist_ok=True)
print(SPLITS, STORE, RES, sep="\\n")
""")

code("""
# ===== Khoá (chỉ cần khi STAGE="pilot" hoặc "dev") =====
from google.colab import userdata
try:
    GH_TOKEN = userdata.get("GH_TOKEN")
except Exception:
    GH_TOKEN = None
if STAGE != "prepare":
    KEY_ENV = {"openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY"}
    for prov in {PROVIDER, EMBEDDING_PROVIDER}:
        os.environ[KEY_ENV[prov]] = userdata.get(KEY_ENV[prov]) or ""
        assert os.environ[KEY_ENV[prov]], f"Thiếu {KEY_ENV[prov]} trong Colab Secrets"
os.environ["GAAMA_LLM_PROVIDER"] = PROVIDER
os.environ["GAAMA_EMBEDDING_PROVIDER"] = EMBEDDING_PROVIDER
os.environ["GAAMA_OPENROUTER_PROVIDER"] = OPENROUTER_UPSTREAM
print("provider:", PROVIDER, "| upstream:", OPENROUTER_UPSTREAM)
""")

code("""
# ===== Mã, thư viện, bộ chấm chính thức =====
import subprocess, sys, time, json, shutil
REPO = "/content/gaama-tq"
url = REPO_URL.replace("https://", f"https://x-access-token:{GH_TOKEN}@") if GH_TOKEN else REPO_URL
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "-q", "-b", BRANCH, url, REPO], check=True)
else:
    subprocess.run(["git", "-C", REPO, "pull", "-q", "--ff-only"], check=True)
subprocess.run(["git", "-C", REPO, "remote", "set-url", "origin", REPO_URL], check=True)
COMMIT = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
GAAMA = f"{REPO}/gaama"
LMEDIR = f"{GAAMA}/evals/longmemeval"
%pip install -q -e {GAAMA} huggingface_hub tqdm backoff numpy

LME_SRC = "/content/LongMemEval"
if not os.path.isdir(LME_SRC):
    subprocess.run(["git", "clone", "-q", LME_REPO, LME_SRC], check=True)
subprocess.run(["git", "-C", LME_SRC, "checkout", "-q", LME_COMMIT], check=True)
OFFICIAL_EVAL = f"{LME_SRC}/src/evaluation/evaluate_qa.py"
print("commit:", COMMIT, "| LongMemEval:", LME_COMMIT[:7])

def run(cmd, log_name):
    print("$", " ".join(cmd), flush=True)
    t0 = time.time()
    with open(f"{LOGS}/{log_name}", "a") as log:
        log.write(f"\\n# {datetime.datetime.now(datetime.timezone.utc).isoformat()} $ {' '.join(cmd)}\\n")
        p = subprocess.Popen(cmd, cwd=LMEDIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end=""); log.write(line)
        rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Lệnh lỗi (rc={rc}), xem {LOGS}/{log_name}. Chạy lại ô này để tiếp tục.")
    return time.time() - t0
""")

code("""
# ===== Dữ liệu: tải một lần về Drive, chép ra ổ cục bộ =====
DATA_FILE = f"{DATA_DRIVE}/{HF_FILE}"
if not os.path.exists(DATA_FILE):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE, repo_type="dataset", local_dir="/content/hf")
    shutil.copy(p, DATA_FILE)
LOCAL_DATA = f"/content/{HF_FILE}"
if not os.path.exists(LOCAL_DATA):
    shutil.copy(DATA_FILE, LOCAL_DATA)
print(DATA_FILE, round(os.path.getsize(LOCAL_DATA) / 2**20, 1), "MiB")
""")

code("""
# ===== Thống kê và chia tập (không tốn API) =====
if not os.path.exists(f"{SPLITS}/split_dev.json"):
    run(["python", "prepare_data.py", "--data", LOCAL_DATA, "--out-dir", SPLITS,
         "--seed", str(SEED), "--dev-size", str(DEV_SIZE), "--split", SPLIT_METHOD,
         "--pilot-ids", PILOT_IDS], "prepare.log")
stats = json.load(open(f"{SPLITS}/stats.json"))
for k in ("n_questions", "by_type", "abstention", "sessions_per_question", "words_per_question",
          "gaama_chunks_per_question", "session_slots_total", "unique_session_ids", "unique_session_contents"):
    print(k, ":", stats[k])
print("pilot:", json.load(open(f"{SPLITS}/split_pilot.json")))
leak = json.load(open(f"{SPLITS}/split_dev.json"))["leakage_check"]
print("leakage_check:", {k: v for k, v in leak.items() if k != "cross"})
assert leak["ok"], "dev/test còn câu anh em nằm hai phía"
if STAGE == "prepare":
    print("\\nSTAGE=prepare: dừng ở đây. Gửi stats.json cho Claude; đặt STAGE='pilot' khi đã duyệt chạy thử.")
""")

code("""
# ===== Dựng bộ nhớ GAAMA cho tập SPLIT (tốn API) =====
assert STAGE in ("pilot", "dev"), "STAGE='prepare': bỏ qua ô này"
IDS = f"{SPLITS}/split_{SPLIT}.json"
json.dump({"run_id": RUN_ID, "commit": COMMIT, "build_id": BUILD_ID, "split": SPLIT, "ids_file": IDS,
           "provider": PROVIDER, "upstream": OPENROUTER_UPSTREAM, "answer_model": "openai/gpt-4o-mini",
           "judge_gaama": "openai/gpt-4o-mini", "judge_official": f"openai/{OFFICIAL_JUDGE}",
           "embedding_model": "openai/text-embedding-3-small", "lme_commit": LME_COMMIT, "arm": ARM,
           "arm_flags": ARM_FLAGS, "arms": ARMS, "primary_metric": "official_accuracy",
           "build_procs": BUILD_PROCS, "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()},
          open(f"{RES}/run_meta.json", "w"), indent=2)
run(["python", "run_build.py", "--data", LOCAL_DATA, "--ids", IDS, "--store-dir", STORE,
     "--work-dir", f"{WORK}/build_{BUILD_ID}", "--procs", str(BUILD_PROCS),
     "--stop-after-hours", str(STOP_AFTER_HOURS)], "build.log")
""")

code("""
# ===== Trả lời và chấm mọi nhánh (tốn API, nhỏ) =====
assert STAGE in ("pilot", "dev"), "STAGE='prepare': bỏ qua ô này"
ids_needed = json.load(open(IDS))["question_ids"]
not_built = [q for q in ids_needed if not os.path.exists(f"{STORE}/{q}/build_meta.json")]
assert not not_built, (f"{len(not_built)} câu chưa dựng xong (ví dụ {not_built[:3]}). "
                       "Chạy lại notebook với cùng RUN_ID để dựng tiếp, rồi mới chấm.")
for arm, flags in ARMS.items():
    run(["python", "run_qa.py", "--data", LOCAL_DATA, "--ids", IDS, "--store-dir", STORE,
         "--work-dir", f"{WORK}/qa_{RUN_ID}_{arm}", "--out-dir", f"{RES}/{arm}", *flags,
         "--judges", "gaama,official", "--official-eval", OFFICIAL_EVAL,
         "--official-judge-model", OFFICIAL_JUDGE, "--workers", str(QA_WORKERS)], f"qa_{arm}.log")
""")

code("""
# ===== Tổng hợp dev (không tốn API). Chỉ số chính: giám khảo chính thức LongMemEval =====
if STAGE == "dev":
    b = json.load(open(f"{STORE}/build_summary_split_{SPLIT}.json"))
    arms = {}
    for arm in ARMS:
        q = json.load(open(f"{RES}/{arm}/summary.json"))
        arms[arm] = {"n": q["n"], "official_accuracy": q["official_accuracy"],
                     "gaama_fractional": q["gaama_fractional"], "judge_agreement": q.get("judge_agreement"),
                     "memory_words_mean": q["memory_words_mean"],
                     "cost_usd_est_cumulative": q["cost_usd_est_cumulative"]}
    summary = {"run_id": RUN_ID, "commit": COMMIT, "build_id": BUILD_ID, "split": SPLIT, "splits_dir": SPLITS,
               "primary_metric": "official_accuracy (LongMemEval evaluate_qa.py prompts, gpt-4o-2024-08-06)",
               "build": b, "arms": arms,
               "note": "dev split: for tuning C1/C2 only; report final numbers on the test pool",
               "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    json.dump(summary, open(f"{RES}/run_summary.json", "w"), indent=2)
    print("build:", json.dumps({k: b.get(k) for k in ("n_built", "failed", "chunks_total", "cost_usd_est",
                                                       "seconds_total", "per_chunk")}, indent=1))
    for arm, a in arms.items():
        oa, gf = a["official_accuracy"], a["gaama_fractional"]
        print(f"\\n== {arm}: official {oa and oa['mean']} | gaama {gf and gf['mean']} | n={a['n']}")
        for t, v in (oa or {}).get("by_type", {}).items():
            print(f"   {t:32s} official {v['mean']:6.2f} (n={v['n']})")
        print("   judge_agreement:", json.dumps(a["judge_agreement"]))
    print("\\nGửi run_summary.json cho Claude; ghi vào results/RESULTS_LOG.md và JOURNAL.md.")
""")

code("""
# ===== Tổng hợp pilot: chi phí thật trên mỗi đoạn, ngoại suy (không tốn API) =====
if STAGE == "pilot":
    b = json.load(open(f"{STORE}/build_summary_split_{SPLIT}.json"))
    q = json.load(open(f"{RES}/{ARM}/summary.json"))
    per_q = {json.loads(l)["question_id"]: json.loads(l) for l in open(f"{SPLITS}/per_question.jsonl")}
    def chunks_of(split):
        return sum(per_q[i]["chunks"] for i in json.load(open(f"{SPLITS}/split_{split}.json"))["question_ids"])
    pc = b["per_chunk"]
    n_q = max(1, q["n"])
    qa_cost_per_q = q["cost_usd_est_cumulative"] / n_q
    extrap = {}
    test_ids = json.load(open(f"{SPLITS}/split_test_pool.json"))["question_ids"]
    for name, ch, nq in (("dev100", chunks_of("dev"), DEV_SIZE),
                         ("test_pool_all", chunks_of("test_pool"), len(test_ids)),
                         ("all500", stats["gaama_chunks_per_question"]["sum"], stats["n_questions"])):
        extrap[name] = {"questions": nq, "chunks": ch,
                        "build_cost_usd_est": round(ch * pc["cost_usd_est"], 2),
                        "build_hours_sequential": round(ch * pc["seconds"] / 3600, 1),
                        f"build_hours_with_{BUILD_PROCS}_procs": round(ch * pc["seconds"] / 3600 / BUILD_PROCS, 1),
                        "qa_cost_usd_est_per_arm": round(nq * qa_cost_per_q, 2)}
    summary = {"run_id": RUN_ID, "commit": COMMIT, "build_id": BUILD_ID, "split": SPLIT,
               "build": b, "qa": {k: q[k] for k in ("n", "gaama_fractional", "official_accuracy",
                                                    "memory_words_mean", "usage_cumulative", "cost_usd_est_cumulative")},
               "extrapolation_from_pilot": extrap,
               "note": "pilot n=3: scores are a pipeline check only, not results; cost per chunk is the measured quantity",
               "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    json.dump(summary, open(f"{RES}/run_summary.json", "w"), indent=2)
    print(json.dumps(summary["build"]["per_chunk"], indent=2))
    print(json.dumps(extrap, indent=2))
    print("điểm (chỉ để kiểm tra đường chạy):", q["gaama_fractional"] and q["gaama_fractional"]["mean"],
          q["official_accuracy"] and q["official_accuracy"]["mean"])
    print("Ghi vào results/RESULTS_LOG.md và JOURNAL.md; gửi run_summary.json cho Claude.")
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
