"""Basic offline checks for chunking, retrieval and the 10 supplied test questions.
These tests do not call a language model and do not require an API key.
"""
import json
from pathlib import Path
from rag_chatbot import load_handbook, split_into_chunks, CampusRAG

BASE_DIR = Path(__file__).resolve().parent

def main():
    handbook = load_handbook()
    chunks = split_into_chunks(handbook)
    assert len(chunks) >= 14, f"Expected at least 14 chunks, got {len(chunks)}"
    assert any("3. Attendance" in c["section"] for c in chunks)
    print(f"PASS: handbook loaded and split into {len(chunks)} chunks")

    bot = CampusRAG()
    tests = json.loads((BASE_DIR / "test_questions.json").read_text(encoding="utf-8"))
    assert len(tests) == 10, "There must be exactly 10 test questions."

    passed = 0
    for item in tests:
        hits = bot.retrieve(item["question"], top_k=4)
        sections = [hit["section"] for hit in hits]
        ok = item["expected_section"] in sections
        print(f'{"PASS" if ok else "CHECK"} Q{item["id"]}: expected "{item["expected_section"]}", retrieved {sections}')
        passed += int(ok)

    print(f"\nRetrieval section checks: {passed}/10")
    print("Note: the three out-of-scope questions are expected to be answered with the handbook's 'I don't know' response in the running chatbot.")
    if passed < 7:
        raise SystemExit("Some retrieval checks need review. Try adjusting chunking or retrieval settings.")

if __name__ == "__main__":
    main()
