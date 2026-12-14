# Document Q&A Chatbot with RAG

A beginner-friendly Retrieval-Augmented Generation (RAG) chatbot for the fictional **Riverbend Institute of Technology Student Help Handbook (2026–27)**.

> This is a practice project. Riverbend Institute of Technology and all handbook details are fictional.

## What this project demonstrates

1. **Chunking:** Splits the Markdown handbook into smaller section-based text chunks.
2. **Embeddings:** Uses the `all-MiniLM-L6-v2` sentence-transformers model to convert chunks and questions into vectors.
3. **Vector store:** Stores vectors in a FAISS similarity-search index.
4. **Retrieval:** Finds the four most relevant handbook chunks for each question.
5. **Grounded generation:** Sends only the retrieved context to a local Ollama language model and instructs it not to use outside information.
6. **Unknown-answer handling:** Includes a safe response for topics that the handbook does not cover.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit chatbot interface |
| `rag_chatbot.py` | Chunking, embeddings, FAISS retrieval and answer generation |
| `campus_handbook.md` | Supplied fictional source handbook |
| `test_questions.json` | 10 test questions, expected sections and reference answers |
| `run_retrieval_tests.py` | Basic retrieval checks |
| `requirements.txt` | Python dependencies |
| `.env.example` | Optional local configuration example |
| `.gitignore` | Prevents temporary files and secrets from being committed |

## Requirements

- Python 3.10 or newer
- Internet connection for the first installation and first embedding-model download
- Ollama installed locally
- Enough disk space and memory for the embedding model and the selected local language model

No paid API key is required. The language model runs locally through Ollama.

## Setup

### 1. Download or clone this repository

Download the repository as a ZIP and extract it, or clone it with:

```bash
git clone YOUR_REPOSITORY_URL
cd campus-rag-chatbot
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the local language model

Install Ollama from its official website: https://ollama.com/

Then open a terminal and download the model:

```bash
ollama pull llama3.2:3b
```

Keep Ollama running while using the chatbot. The app calls its local service at `http://localhost:11434`.

If your computer cannot comfortably run this model, use a smaller Ollama model and set its exact name in `OLLAMA_MODEL`.

### 5. Run retrieval tests

```bash
python run_retrieval_tests.py
```

The first run downloads the sentence-transformers embedding model. The test checks that the handbook is chunked and that expected handbook sections appear among the retrieved results. These are retrieval checks, not a claim that every generated answer is perfect.

### 6. Start the chatbot

```bash
streamlit run app.py
```

Streamlit will show a local address in the terminal. Open that address in your browser and ask a handbook question.

## Test plan and sample results

The project includes 10 questions in `test_questions.json`:

- Questions 1–7 are answerable from the handbook.
- Questions 8–10 are deliberately outside the handbook: bus routes, admission cut-offs and past placement salary packages.

Expected behaviour:
- For answerable questions, the bot should give a concise answer and name the source section.
- For out-of-scope questions, the bot should say it does not know based on the supplied handbook and direct the student to Help Desk extension 2101.

Run the app and manually compare its answers with the `expected_answer` field in `test_questions.json`. Record the actual answer and whether it passed in your internship submission notes.

## How RAG works in this project

```text
Campus handbook (Markdown)
          |
          v
   Split into chunks
          |
          v
   Embedding model
          |
          v
      FAISS index
          |
Student question
          |
          v
Question embedding
          |
          v
Retrieve relevant chunks
          |
          v
Local language model (Ollama)
          |
          v
Answer + source section
```

## Grounding and limitations

- The model is instructed to answer only from retrieved handbook context.
- The app uses a similarity threshold to avoid answering when retrieved material is not relevant enough.
- Similarity thresholds are not a perfect guarantee. Always check the answer against the cited handbook section.
- A local model may occasionally produce an incomplete or incorrect answer. This is a learning prototype, not an official college support service.
- The handbook is fictional and should not be used for real-world college decisions.

## API keys and privacy

This project does not require an API key. The embedding model is downloaded from Hugging Face on first use, and answer generation runs through the local Ollama service. Do not add passwords, tokens, or private credentials to this repository.

## Author

Prepared as an educational Generative AI internship project.
