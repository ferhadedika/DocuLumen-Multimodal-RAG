import argparse, json, os, re, time, urllib.request

BASE = "http://127.0.0.1:8000"
key = os.environ.get("GEMINI_API_KEY")

parser = argparse.ArgumentParser()
parser.add_argument("backend", nargs="?", choices=("local", "gemini"), default="local")
parser.add_argument("--top-k", type=int, default=3)
args = parser.parse_args()
if args.top_k < 1:
    parser.error("--top-k must be at least 1")
backend = args.backend

def norm(s):
    return re.sub(r"[\s,$%]", "", s.lower())

def ask(body):
    req = urllib.request.Request(BASE + "/api/ask", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)

items = json.load(open("eval_questions.json", encoding="utf-8"))
if not items:
    raise SystemExit("eval_questions.json contains no evaluation questions.")
rows = []
for it in items:
    t = time.time()
    try:
        r = ask({"doc_id": it["doc_id"], "query": it["question"], "top_k": args.top_k,
                 "backend": backend, "api_key": key})
    except Exception as e:
        rows.append({"q": it["question"], "status": "ERROR", "rank": None, "answer": str(e), "secs": 0})
        print("ERROR      ", it["question"][:55], "-", e)
        continue
    pages = [int(re.sub(r"\D", "", h["page_name"])) + 1 for h in r["hits"]]
    exp = it.get("page")
    rank = pages.index(exp) + 1 if exp in pages else None
    ans = norm(r["answer"])
    ok = all(norm(x) in ans for x in it["answer_contains"])
    status = "PASS" if ok else ("MISREAD" if rank else "WRONG PAGE")
    secs = round(time.time() - t, 1)
    rows.append({"q": it["question"], "status": status, "rank": rank, "answer": r["answer"], "secs": secs})
    print(f"{status:<11}page-rank={rank}  {secs}s  {it['question'][:55]}")

n = len(rows)
good = [x for x in rows if x["status"] != "ERROR"]
m = len(good) or 1
r1 = sum(1 for x in good if x["rank"] == 1) / m
retrieved = sum(1 for x in good if x["rank"]) / m
acc = sum(1 for x in good if x["status"] == "PASS") / m
print("\n==== RESULTS (" + backend + ") ====")
print(f"Questions: {n}   Errors: {n - len(good)}")
print(f"Page found at #1 (Recall@1): {r1:.0%}")
print(f"Expected page found in returned top-{args.top_k}: {retrieved:.0%}")
print(f"Answer correct: {acc:.0%}")
print("WRONG PAGE =", sum(1 for x in good if x["status"] == "WRONG PAGE"),
      "| MISREAD =", sum(1 for x in good if x["status"] == "MISREAD"))
json.dump(
    rows,
    open(f"eval_results_{backend}_top{args.top_k}.json", "w", encoding="utf-8"),
    indent=2,
)
