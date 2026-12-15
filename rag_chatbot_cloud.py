import re
from pathlib import Path
from typing import List, Dict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
HANDBOOK_PATH = BASE_DIR / "campus_handbook.md"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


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

    def answer(self, question: str) -> Dict:
        """Return relevant handbook text directly; no local LLM is required."""
        retrieved = self.retrieve(question)
        best_score = retrieved[0]["score"] if retrieved else 0.0

        if not retrieved or best_score < 0.22:
            answer = (
                "I don't know based on the supplied handbook. "
                "Please contact the Student Help Desk at extension 2101."
            )
            sources = []
        else:
            # Use the highest-ranked handbook chunk as the answer.
            # This keeps the response grounded in the handbook and avoids
            # inventing details when no language model is configured.
            best = retrieved[0]
            content_lines = best["text"].splitlines()
            if content_lines and content_lines[0].strip() == best["section"]:
                content_lines = content_lines[1:]

            handbook_text = "\\n".join(
                line for line in content_lines if line.strip()
            ).strip()

            answer = (
                f"According to the student handbook:\\n\\n"
                f"{handbook_text}\\n\\n"
                f"Source section: {best['section']}"
            )
            sources = [
                {"section": best["section"], "text": best["text"]}
            ]

        return {"answer": answer, "sources": sources}
