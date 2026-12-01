import glob, json, os, sys, time
from PIL import Image
from google import genai

key = os.environ.get("GEMINI_API_KEY")
if not key:
    sys.exit("Set GEMINI_API_KEY first")
client = genai.Client(api_key=key)
pages = sorted(glob.glob("data/tatdqa_sample/pages/*.png"))
if not pages:
    sys.exit("No pages found in data/tatdqa_sample/pages")

prompt = (
    "Look at this document page. Write ONE question whose answer is a single number or a "
    "short phrase (max 4 words) clearly visible on this page. The question must be "
    "self-contained and include a specific keyword (company name, year, or metric) so it "
    "can be searched. Reply as JSON only: {\"question\": \"...\", \"answer\": \"...\"}"
)
items = []
for i, p in enumerate(pages):
    try:
        img = Image.open(p).convert("RGB")
        img.thumbnail((1600, 1600))
        res = client.models.generate_content(
            model=os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
            contents=[img, prompt],
            config={"response_mime_type": "application/json"},
        )
        d = json.loads(res.text)
        items.append({"doc_id": "tatdqa_sample", "question": d["question"],
                      "page": i + 1, "answer_contains": [str(d["answer"])]})
        print(f"page {i + 1}: {d['question']}  ->  {d['answer']}")
    except Exception as e:
        print(f"page {i + 1}: skipped ({e})")
    time.sleep(4)

json.dump(items, open("eval_questions.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("\nSaved eval_questions.json. Now CHECK each one against its page.")
