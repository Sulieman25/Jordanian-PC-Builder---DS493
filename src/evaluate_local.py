
import csv
import json
import time
import urllib.request
from pathlib import Path

folder = Path(r"C:\Users\ASUS\Downloads")
source = folder / "results_zeroshot.csv"
output = folder / "results_local_ollama.csv"
url = "http://127.0.0.1:11434/api/generate"

with source.open("r", encoding="utf-8-sig", newline="") as f:
    questions = list(csv.DictReader(f))

assert len(questions) == 30, f"Expected 30 questions, found {len(questions)}"

results = []

for i, row in enumerate(questions, start=1):
    question = row["question"]

    payload = {
        "model": "jpcb-local",
        "prompt": question,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 75
        }
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    start = time.perf_counter()

    with urllib.request.urlopen(request, timeout=180) as response:
        data = json.loads(response.read().decode("utf-8"))

    elapsed = time.perf_counter() - start

    result = dict(row)
    result["model_answer"] = data.get("response", "").strip()
    result["latency_s"] = round(elapsed, 4)

    for field in [
        "grader_1_score", "grader_2_score", "final_score",
        "is_refusal_case", "refused_correctly",
        "error_category", "notes"
    ]:
        result[field] = ""

    results.append(result)
    print(f"{i}/30 completed")

fields = list(results[0].keys())

with output.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

print("SAVED:", output)
print("TOTAL:", len(results))
