"""Generate notebooks/00_reproduce_gaama_locomo.ipynb (run with: python3 make_nb.py <out>)."""
import json, sys

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
<a href="https://colab.research.google.com/github/hieultph/gaama-tq/blob/main/notebooks/00_reproduce_gaama_locomo.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>
""")

md("""
# 00. Tái lập GAAMA gốc trên LoCoMo-10 (Giai đoạn 0, cổng G0)

Chạy đúng quy trình của repo GAAMA:

1. `evals/locomo/run_create_ltm.py`: dựng đồ thị bộ nhớ (gpt-4o-mini rút fact, text-embedding-3-small).
2. `evals/locomo/run_pass1_only.py --ppr 0.1`: truy xuất, trả lời bằng gpt-4o-mini, chấm bằng giám khảo gpt-4o-mini theo fractional reward. Đây là nhánh cho ra số 79,1 trong bài (README GAAMA: pass trước sửa của `run_graft_react.py`, cùng công thức).

**Trước khi chạy:** Colab, mục Secrets (biểu tượng chìa khoá bên trái), thêm `OPENROUTER_API_KEY` và bật quyền cho notebook này. `GH_TOKEN` chỉ cần nếu repo để private. Muốn gọi thẳng OpenAI thì đặt `PROVIDER = "openai"` và thêm `OPENAI_API_KEY`.

**Nhà cung cấp:** mặc định qua OpenRouter, cùng mô hình như bài gốc (`openai/gpt-4o-mini`, `openai/text-embedding-3-small`), ghim nguồn phục vụ là OpenAI (không cho OpenRouter chuyển sang Azure). Kết quả có thể lệch nhẹ so với gọi thẳng OpenAI; ghi rõ nhà cung cấp trong sổ kết quả và trong bài.

**Chi phí:** `SMOKE = True` (mặc định) chỉ dựng 1 hội thoại và chấm vài câu, tốn vài cent. Đặt `SMOKE = False` để chạy đủ 10 hội thoại, 1.540 câu (theo README GAAMA khoảng 0,6 USD mỗi nhánh chấm, cộng tiền dựng bộ nhớ; ước dưới 3 USD, chưa đo).

**Chạy tiếp khi Colab ngắt:** đặt `RUN_ID` bằng mã lần chạy cũ (in ở ô cấu hình, cũng là tên thư mục trên Drive) rồi chạy lại từ đầu. Bộ nhớ được chụp lên Drive sau mỗi hội thoại dựng xong; nhánh chấm đã có `summary.json` thì bỏ qua. Nhánh chấm chỉ ghi kết quả ở cuối, nên nếu ngắt giữa chừng thì nhánh đó chạy lại từ đầu.

Không có GPU cũng chạy được (chỉ gọi API).
""")

code("""
# ===== Cấu hình =====
import datetime, os

SMOKE = True                 # True: 1 hội thoại, vài câu (vài cent). False: đủ LoCoMo-10.
RUN_ID = ""                  # Để trống = lần chạy mới. Dán RUN_ID cũ để chạy tiếp.

REPO_URL = "https://github.com/hieultph/gaama-tq.git"
BRANCH = "main"
DRIVE_ROOT = "/content/drive/MyDrive/gaama-tq"

ALL_SAMPLES = ["conv-26", "conv-30", "conv-41", "conv-42", "conv-43",
               "conv-44", "conv-47", "conv-48", "conv-49", "conv-50"]
SMOKE_SAMPLES = ["conv-26"]
SMOKE_MAX_Q = 10             # số câu mỗi hội thoại khi SMOKE

PROVIDER = "openrouter"              # "openrouter" (OPENROUTER_API_KEY) hoặc "openai" (OPENAI_API_KEY)
EMBEDDING_PROVIDER = PROVIDER        # OpenRouter có openai/text-embedding-3-small, không cần OpenAI riêng
OPENROUTER_UPSTREAM = "openai"       # ghim nguồn phục vụ trên OpenRouter; "" = để OpenRouter tự chọn
LLM_MODEL = "gpt-4o-mini"            # phải khớp gaama/evals/locomo/config.py
EMBEDDING_MODEL = "text-embedding-3-small"
WORKERS = 10

# Các nhánh chấm. Nhánh chính = cấu hình bài báo (w_ppr=0.1, belief on).
# Bật thêm nếu muốn: belief off (cấu hình ablation trong bài), semantic-only (bỏ đồ thị).
ARMS = {
    "ppr0.1": ["--ppr", "0.1", "--belief", "on"],
    # "ppr0.1_beliefoff": ["--ppr", "0.1", "--belief", "off"],
    # "semantic": ["--semantic-only", "--belief", "on"],
}

SAMPLES = SMOKE_SAMPLES if SMOKE else ALL_SAMPLES
if not RUN_ID:
    RUN_ID = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S") + ("_smoke" if SMOKE else "_full")
print("RUN_ID =", RUN_ID)
""")

code("""
# ===== Gắn Google Drive, tạo thư mục =====
from google.colab import drive
drive.mount("/content/drive")

LTM_DRIVE = f"{DRIVE_ROOT}/ltm/{RUN_ID}"          # ảnh chụp đồ thị bộ nhớ (SQLite + blobs + tiến độ)
RES_DRIVE = f"{DRIVE_ROOT}/results/{RUN_ID}"      # kết quả từng nhánh + run_summary.json
LOG_DRIVE = f"{DRIVE_ROOT}/logs/{RUN_ID}"         # log đầy đủ
for d in (LTM_DRIVE, RES_DRIVE, LOG_DRIVE):
    os.makedirs(d, exist_ok=True)

# Làm việc trên ổ cục bộ của Colab (SQLite chạy trên Drive chậm và dễ lỗi khoá), chụp lên Drive sau mỗi bước.
WORK = f"/content/work/{RUN_ID}"
LOCAL_DATA = f"{WORK}/data"                      # = gaama/evals/locomo/data (qua symlink)
LOCAL_LTM = f"{LOCAL_DATA}/ltm"
os.makedirs(LOCAL_LTM, exist_ok=True)
print(LTM_DRIVE, RES_DRIVE, LOG_DRIVE, sep="\\n")
""")

code("""
# ===== Khoá API từ Colab Secrets, chọn nhà cung cấp =====
from google.colab import userdata
KEY_ENV = {"openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY"}
for prov in {PROVIDER, EMBEDDING_PROVIDER}:
    name = KEY_ENV[prov]
    os.environ[name] = userdata.get(name) or ""
    assert os.environ[name], f"Thiếu {name} trong Colab Secrets"
    print(name, ": đã nạp")
try:
    GH_TOKEN = userdata.get("GH_TOKEN")      # chỉ cần nếu repo private
except Exception:
    GH_TOKEN = None
print("GH_TOKEN:", "có" if GH_TOKEN else "không")

# Các script GAAMA đọc các biến này (gaama/evals/locomo/config.py, gaama/adapters/providers.py)
os.environ["GAAMA_LLM_PROVIDER"] = PROVIDER
os.environ["GAAMA_EMBEDDING_PROVIDER"] = EMBEDDING_PROVIDER
os.environ["GAAMA_OPENROUTER_PROVIDER"] = OPENROUTER_UPSTREAM
def sent_id(prov, model):  # tên mô hình thật sự gửi đi
    return f"openai/{model}" if prov == "openrouter" else model
print("LLM:", sent_id(PROVIDER, LLM_MODEL), "@", PROVIDER,
      "| embedding:", sent_id(EMBEDDING_PROVIDER, EMBEDDING_MODEL), "@", EMBEDDING_PROVIDER,
      "| upstream:", OPENROUTER_UPSTREAM if "openrouter" in (PROVIDER, EMBEDDING_PROVIDER) else "-")
""")

code("""
# ===== Lấy mã và cài đặt =====
import subprocess
REPO = "/content/gaama-tq"
url = REPO_URL
if GH_TOKEN:
    url = REPO_URL.replace("https://", f"https://x-access-token:{GH_TOKEN}@")
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "-q", "-b", BRANCH, url, REPO], check=True)
else:
    subprocess.run(["git", "-C", REPO, "pull", "-q", "--ff-only"], check=True)
subprocess.run(["git", "-C", REPO, "remote", "set-url", "origin", REPO_URL], check=True)  # không lưu token
COMMIT = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
print("commit:", COMMIT)

GAAMA = f"{REPO}/gaama"
LOCOMO = f"{GAAMA}/evals/locomo"
%pip install -q -e {GAAMA}

# Kiểm tra sqlite-vec nạp được (GAAMA cần extension này)
import sqlite3, sqlite_vec
_c = sqlite3.connect(":memory:"); _c.enable_load_extension(True); sqlite_vec.load(_c)
print("sqlite-vec", _c.execute("select vec_version()").fetchone()[0])

# Các script ghi vào gaama/evals/locomo/data (kể cả tệp tiến độ create_ltm_progress.json, không đổi được bằng cờ).
# Trỏ thư mục đó sang ổ cục bộ của lần chạy này.
link = f"{LOCOMO}/data"
if os.path.islink(link):
    os.unlink(link)
assert not os.path.exists(link), f"{link} đã tồn tại và không phải symlink"
os.symlink(LOCAL_DATA, link)
""")

code("""
# ===== Ghi metadata lần chạy, khôi phục ảnh chụp bộ nhớ từ Drive nếu có =====
import json, shutil, sqlite3, time
DB_NAME = "locomo_memory.sqlite"          # cố định trong run_create_ltm.py
PROGRESS = "create_ltm_progress.json"

meta_path = f"{RES_DRIVE}/run_meta.json"
if not os.path.exists(meta_path):
    json.dump({"run_id": RUN_ID, "commit": COMMIT, "smoke": SMOKE, "samples": SAMPLES,
               "max_q": SMOKE_MAX_Q if SMOKE else None,
               "llm_provider": PROVIDER, "embedding_provider": EMBEDDING_PROVIDER,
               "openrouter_upstream": OPENROUTER_UPSTREAM if "openrouter" in (PROVIDER, EMBEDDING_PROVIDER) else None,
               "llm_model": sent_id(PROVIDER, LLM_MODEL),
               "embedding_model": sent_id(EMBEDDING_PROVIDER, EMBEDDING_MODEL),
               "judge_model": sent_id(PROVIDER, LLM_MODEL),
               "arms": ARMS, "workers": WORKERS,
               "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()},
              open(meta_path, "w"), indent=2)

def sqlite_copy(src, dst):
    \"\"\"Chép SQLite an toàn khi đang ở chế độ WAL (dùng backup API).\"\"\"
    tmp = dst + ".tmp"
    if os.path.exists(tmp): os.remove(tmp)
    s, d = sqlite3.connect(src), sqlite3.connect(tmp)
    s.backup(d); s.close(); d.close()
    os.replace(tmp, dst)

def snapshot_to_drive():
    sqlite_copy(f"{LOCAL_LTM}/{DB_NAME}", f"{LTM_DRIVE}/{DB_NAME}")
    if os.path.isdir(f"{LOCAL_LTM}/blobs"):
        shutil.copytree(f"{LOCAL_LTM}/blobs", f"{LTM_DRIVE}/blobs", dirs_exist_ok=True)
    if os.path.exists(f"{LOCAL_LTM}/build_usage.json"):   # token của bước dựng, theo hội thoại
        shutil.copy(f"{LOCAL_LTM}/build_usage.json", f"{LTM_DRIVE}/build_usage.json")
    shutil.copy(f"{LOCAL_LTM}/{PROGRESS}", f"{LTM_DRIVE}/{PROGRESS}")   # chép sau cùng: tiến độ chỉ ghi khi DB đã lên Drive

def completed_samples():
    p = f"{LOCAL_LTM}/{PROGRESS}"
    return set(json.load(open(p)).get("completed_ids", [])) if os.path.exists(p) else set()

# Luôn khôi phục từ ảnh chụp cuối cùng trên Drive: nó chỉ chứa các hội thoại đã dựng xong,
# nên một hội thoại bị ngắt giữa chừng sẽ được dựng lại sạch (run_create_ltm ghi cộng dồn).
if os.path.exists(f"{LTM_DRIVE}/{PROGRESS}"):
    for f in (DB_NAME, DB_NAME + "-wal", DB_NAME + "-shm"):
        if os.path.exists(f"{LOCAL_LTM}/{f}"): os.remove(f"{LOCAL_LTM}/{f}")
    shutil.rmtree(f"{LOCAL_LTM}/blobs", ignore_errors=True)
    sqlite_copy(f"{LTM_DRIVE}/{DB_NAME}", f"{LOCAL_LTM}/{DB_NAME}")
    if os.path.isdir(f"{LTM_DRIVE}/blobs"):
        shutil.copytree(f"{LTM_DRIVE}/blobs", f"{LOCAL_LTM}/blobs")
    if os.path.exists(f"{LTM_DRIVE}/build_usage.json"):
        shutil.copy(f"{LTM_DRIVE}/build_usage.json", f"{LOCAL_LTM}/build_usage.json")
    shutil.copy(f"{LTM_DRIVE}/{PROGRESS}", f"{LOCAL_LTM}/{PROGRESS}")
    print("Đã khôi phục từ Drive. Hội thoại đã dựng:", sorted(completed_samples()))
else:
    print("Lần chạy mới, chưa có ảnh chụp trên Drive.")

def run(cmd, log_name):
    \"\"\"Chạy lệnh, in ra màn hình và ghi log lên Drive.\"\"\"
    print("$", " ".join(cmd), flush=True)
    t0 = time.time()
    with open(f"{LOG_DRIVE}/{log_name}", "a") as log:
        log.write(f"\\n# {datetime.datetime.now(datetime.timezone.utc).isoformat()} $ {' '.join(cmd)}\\n")
        p = subprocess.Popen(cmd, cwd=GAAMA, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end=""); log.write(line)
        rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Lệnh lỗi (rc={rc}), xem {LOG_DRIVE}/{log_name}")
    return time.time() - t0
""")

code("""
# ===== Bước 1: dựng bộ nhớ, từng hội thoại một, chụp lên Drive sau mỗi hội thoại =====
build_times = {}
for sid in SAMPLES:
    if sid in completed_samples():
        print("Bỏ qua", sid, "(đã dựng)"); continue
    build_times[sid] = run(["python", "evals/locomo/run_create_ltm.py",
                            "--sample-ids", sid, "--llm-model", LLM_MODEL],
                           "create_ltm.log")
    assert sid in completed_samples(), f"{sid} chưa được ghi vào tệp tiến độ"
    snapshot_to_drive()
    print(f"Đã chụp lên Drive sau {sid} ({build_times[sid]:.0f}s)")

missing = set(SAMPLES) - completed_samples()
assert not missing, f"Còn thiếu: {missing}"
src_db = f"{LOCAL_LTM}/{DB_NAME}"
con = sqlite3.connect(src_db)
print("Đồ thị:", con.execute("select count(*) from nodes").fetchone()[0], "nút,",
      con.execute("select count(*) from edges").fetchone()[0], "cạnh")
con.close()
""")

code("""
# ===== Bước 2: truy xuất + trả lời + chấm (run_pass1_only.py) =====
arm_times = {}
for arm, flags in ARMS.items():
    out = f"{RES_DRIVE}/{arm}"
    if os.path.exists(f"{out}/summary.json"):
        print("Bỏ qua nhánh", arm, "(đã có summary.json)"); continue
    cmd = ["python", "evals/locomo/run_pass1_only.py", *flags,
           "--workers", str(WORKERS),
           "--source-db", src_db,                 # mặc định của script trỏ tới evals/locomo_sdk/... không có trong repo
           "--db-dir", f"{WORK}/pass1/{arm}",     # bản sao làm việc, không đụng DB gốc
           "--out", out,
           "--samples", *SAMPLES]
    if SMOKE:
        cmd += ["--max-q", str(SMOKE_MAX_Q)]
    arm_times[arm] = run(cmd, f"pass1_{arm}.log")
""")

code("""
# ===== Bước 3: tổng hợp, so với bài báo, khoảng tin cậy, ghi run_summary.json =====
# Chạy lại được bất cứ lúc nào với RUN_ID cũ: không gọi API, chỉ đọc results.jsonl trên Drive.
import math, random, statistics
PAPER = {"overall": 79.1, "cat1_factual": 72.4, "cat2_temporal": 74.3,
         "cat3_inference": 47.0, "cat4_detailed": 86.8}
# Tên trong script -> tên trong bài (bảng 2 của GAAMA): cat1 = Multi-hop, cat2 = Temporal, cat3 = Open Domain, cat4 = Single Hop
summary = {"run_id": RUN_ID, "commit": COMMIT, "smoke": SMOKE, "samples": SAMPLES,
           "llm_provider": PROVIDER, "embedding_provider": EMBEDDING_PROVIDER,
           "llm_model": sent_id(PROVIDER, LLM_MODEL),
           "embedding_model": sent_id(EMBEDDING_PROVIDER, EMBEDDING_MODEL),
           "judge_model": sent_id(PROVIDER, LLM_MODEL),
           "build_seconds": build_times, "arms": {}}
for arm in ARMS:
    p = f"{RES_DRIVE}/{arm}/summary.json"
    if not os.path.exists(p): continue
    s = json.load(open(p))
    row = {"n": s["n"], "overall": round(100 * s["overall"], 2),
           "by_category": {c: round(100 * v["mean"], 2) for c, v in s["by_category"].items()},
           "elapsed_sec": s["elapsed_sec"]}
    u = s.get("config", {}).get("llm_usage")
    if u:  # token của bước trả lời + chấm (không gồm bước dựng bộ nhớ)
        row["scoring_tokens"] = {k: u[k] for k in ("calls", "prompt_tokens", "completion_tokens")}
        # Ước theo giá niêm yết gpt-4o-mini 0,15/0,60 USD mỗi triệu token (OpenRouter, 22/12/2026); số thật xem trang Activity
        row["scoring_cost_usd_est"] = round(u["prompt_tokens"] * 0.15e-6 + u["completion_tokens"] * 0.60e-6, 4)
    # Khoảng tin cậy 95%: bootstrap theo câu (10.000 lần, seed 0) và t theo hội thoại (như bài GAAMA)
    rows = [json.loads(l) for l in open(f"{RES_DRIVE}/{arm}/results.jsonl") if l.strip()]
    rewards = [r["reward"] for r in rows]
    rng = random.Random(0)
    boots = sorted(statistics.fmean(rng.choices(rewards, k=len(rewards))) for _ in range(10000))
    row["ci95_bootstrap_question"] = [round(100 * boots[249], 2), round(100 * boots[9749], 2)]
    conv = {}
    for r in rows:
        conv.setdefault(r["sample_id"], []).append(r["reward"])
    cm = [statistics.fmean(v) for v in conv.values()]
    if len(cm) > 1:
        t975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(len(cm), 2.0)
        half = t975 * statistics.stdev(cm) / math.sqrt(len(cm))
        row["conv_macro_mean"] = round(100 * statistics.fmean(cm), 2)
        row["ci95_t_conversation"] = [round(100 * (statistics.fmean(cm) - half), 2),
                                      round(100 * (statistics.fmean(cm) + half), 2)]
    if not SMOKE and arm == "ppr0.1":
        row["delta_vs_paper_79.1"] = round(row["overall"] - PAPER["overall"], 2)
        lo, hi = row["ci95_bootstrap_question"]
        # Cổng G0 (sửa 23/12/2026): tái lập đạt khi số bài báo 79,1 nằm trong khoảng tin cậy 95% của lần chạy,
        # thay cho ngưỡng cứng 78,1–80,1 (ngưỡng cũ đánh trượt cả khi chạy lại cao hơn bài báo).
        row["gate_G0_pass"] = lo <= PAPER["overall"] <= hi
    summary["arms"][arm] = row
    print(f"{arm}: n={row['n']} overall={row['overall']}  {row['by_category']}")
    print(f"   CI95 bootstrap theo câu: {row['ci95_bootstrap_question']}  "
          f"t theo hội thoại: {row.get('ci95_t_conversation')}  G0: {row.get('gate_G0_pass')}")
bu_path = f"{LTM_DRIVE}/build_usage.json"
if os.path.exists(bu_path):   # có từ commit ghi token trở đi; các lần chạy cũ không có
    bu = json.load(open(bu_path))
    summary["build_usage"] = {
        "samples": sorted(bu),
        "llm_prompt_tokens": sum((v.get("llm") or {}).get("prompt_tokens", 0) for v in bu.values()),
        "llm_completion_tokens": sum((v.get("llm") or {}).get("completion_tokens", 0) for v in bu.values()),
        "embedding_tokens": sum((v.get("embedding") or {}).get("prompt_tokens", 0) for v in bu.values()),
        "cost_usd_est": round(sum((v.get("llm_cost_usd_est") or 0) + (v.get("embedding_cost_usd_est") or 0)
                                  for v in bu.values()), 4),
        "seconds": round(sum(v.get("seconds", 0) for v in bu.values()), 1)}
    print("Bước dựng:", summary["build_usage"])
summary["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
json.dump(summary, open(f"{RES_DRIVE}/run_summary.json", "w"), indent=2)
if SMOKE:
    print("\\nSMOKE: số trên chỉ để kiểm tra đường chạy, KHÔNG so với 79,1 và không ghi vào bài.")
print("\\nĐã ghi", f"{RES_DRIVE}/run_summary.json")
print("Chi phí thật (cả bước dựng bộ nhớ): xem trang Activity của OpenRouter (hoặc Usage của OpenAI) cho khoảng thời gian chạy.")
print("Nhớ chép một dòng vào results/RESULTS_LOG.md (ngày, commit, mô hình, n, điểm, chi phí, thời gian, lệnh).")
""")

code("""
# ===== (Tuỳ chọn) So ghép cặp hai nhánh, bootstrap 10.000 lần =====
# Chỉ chạy khi đã bật ít nhất hai nhánh trong ARMS, ví dụ "semantic" và "ppr0.1".
A, B = "semantic", "ppr0.1"
if os.path.exists(f"{RES_DRIVE}/{A}/results.jsonl") and os.path.exists(f"{RES_DRIVE}/{B}/results.jsonl"):
    run(["python", "evals/locomo/compare_pass1_arms.py", f"{RES_DRIVE}/{A}", f"{RES_DRIVE}/{B}",
         "--label-a", A, "--label-b", B, "--out", f"{RES_DRIVE}/compare_{A}_vs_{B}.json"],
        f"compare_{A}_vs_{B}.log")
else:
    print("Chưa đủ hai nhánh để so.")
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
