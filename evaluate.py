import csv
from pathlib import Path
import httpx

BASE_URL = "http://127.0.0.1:8000"
INPUT_CSV = Path("test_questions.csv")
OUTPUT_CSV = Path("results.csv")


def format_citations(citations: list[dict]) -> str:
    seen = []
    for c in citations:
        ref = f"{c['doc_id']}#{c['section']}" if c.get("section") else c["doc_id"]
        if ref not in seen:
            seen.append(ref)
    return ";".join(seen)


def main():
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    results = []
    with httpx.Client(timeout=60.0) as client:
        for row in rows:
            qid = row["id"]
            question = row["question"]
            resp = client.post(f"{BASE_URL}/ask", json={"question": question})
            resp.raise_for_status()
            data = resp.json()

            answered = data["answered"]
            answer = data["answer"]
            citations_str = format_citations(data.get("citations", []))
            outcome = "correct" if answered else "correct_refusal"

            results.append(
                {
                    "id": qid,
                    "question": question,
                    "answered": str(answered).lower(),
                    "answer": answer,
                    "citations": citations_str,
                    "outcome": outcome,
                    "notes": "",
                }
            )
            print(f"[{qid}] answered={answered} | citations={citations_str}")

    fieldnames = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved {len(results)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()