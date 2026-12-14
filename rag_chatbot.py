import os
import re
from pathlib import Path
from typing import List, Dict

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
HANDBOOK_PATH = BASE_DIR / "campus_handbook.md"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")


def load_handbook(path: Path = HANDBOOK_PATH) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Handbook not found: {path}")
    return path.read_text(encoding="utf-8")


def split_into_chunks(text: str) -> List[Dict[str, str]]:
    """Split the handbook by its Markdown section headings."""
    chunks = []
    current_section = "Introduction"
    current_lines = []

    def save_chunk():
        content = "\n".join(current_lines).strip()
        if content:
            # Keep chunks reasonably small while retaining their section title.
            paragraphs = re.split(r"\n(?=- |\|)", content)
            buffer = ""
            for paragraph in paragraphs:
                paragraph = paragraph.strip()
                if not paragraph:
                    continue
                candidate = (buffer + "\n" + paragraph).strip()
                if len(candidate) > 850 and buffer:
                    chunks.append({"section": current_section, "text": f"{current_section}\n{buffer}"})
                    buffer = paragraph
                else:
                    buffer = candidate
            if buffer:
                chunks.append({"section": current_section, "text": f"{current_section}\n{buffer}"})

    for line in text.splitlines():
        if line.startswith("## "):
            save_chunk()
            current_section = line[3:].strip()
            current_lines = []
        elif line.startswith("# ") or line.startswith("> ") or line.strip() == "---":
            continue
        else:
            current_lines.append(line)
    save_chunk()
    return chunks


class CampusRAG:
    def __init__(self):
        self.chunks = split_into_chunks(load_handbook())
        if not self.chunks:
            raise ValueError("No handbook chunks were created.")
        self.encoder = SentenceTransformer(EMBEDDING_MODEL)
        vectors = self.encoder.encode(
            [chunk["text"] for chunk in self.chunks],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def retrieve(self, question: str, top_k: int = 4):
        query_vector = self.encoder.encode(
            [question], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        scores, indices = self.index.search(query_vector, min(top_k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append({
                    "score": float(score),
                    "section": self.chunks[idx]["section"],
                    "text": self.chunks[idx]["text"]
                })
        return results

    def _ask_ollama(self, question: str, retrieved: list) -> str:
        context = "\n\n".join(
            f'SECTION: {item["section"]}\nCONTENT:\n{item["text"]}'
            for item in retrieved
        )
        prompt = f"""You are a careful campus handbook assistant.
Answer the question using ONLY the handbook context below.
Do not use outside knowledge or guess.
If the context does not contain the answer, reply exactly:
"I don't know based on the supplied handbook. Please contact the Student Help Desk at extension 2101."
Keep the answer clear and concise.
At the end, add: "Source section(s): [exact section title(s)]"

HANDBOOK CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=120
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()

    def answer(self, question: str) -> Dict:
        retrieved = self.retrieve(question)
        # A conservative relevance threshold helps prevent unsupported answers.
        best_score = retrieved[0]["score"] if retrieved else 0.0
        if not retrieved or best_score < 0.22:
            answer = (
                "I don't know based on the supplied handbook. "
                "Please contact the Student Help Desk at extension 2101."
            )
        else:
            try:
                answer = self._ask_ollama(question, retrieved)
                if not answer:
                    raise ValueError("The local language model returned an empty answer.")
            except requests.exceptions.ConnectionError:
                answer = (
                    "The handbook search worked, but the local language model is not running. "
                    "Start Ollama and make sure the model is downloaded, then try again."
                )
            except Exception as exc:
                answer = f"I couldn't generate an answer. Please check the local model setup. Details: {exc}"

        sources = [
            {"section": item["section"], "text": item["text"]}
            for item in retrieved[:3]
        ] if best_score >= 0.22 else []
        return {"answer": answer, "sources": sources}
