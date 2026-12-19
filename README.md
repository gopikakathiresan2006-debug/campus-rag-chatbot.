# Document Q&A Chatbot with Retrieval

A beginner-friendly document question-answering chatbot built using Python, Streamlit, TF-IDF and FAISS.

This project uses the fictional **Riverbend Institute of Technology Student Help Handbook (2026–27)** as its knowledge source.

> This is an educational practice project. Riverbend Institute of Technology and all handbook details are fictional.

## What This Project Demonstrates

1. **Document Loading:** Reads the student handbook in Markdown format.
2. **Chunking:** Splits the handbook into smaller text chunks based on section headings.
3. **Text Vectorization:** Uses TF-IDF from scikit-learn to convert handbook chunks and questions into numerical vectors.
4. **Vector Search:** Uses FAISS to find relevant handbook content.
5. **Information Retrieval:** Retrieves the most relevant handbook sections for a student's question.
6. **Source Identification:** Displays the section from which the answer was retrieved.
7. **Unknown Answer Handling:** Returns an appropriate response when a question is outside the handbook's coverage.

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- TF-IDF Vectorizer
- FAISS
- NumPy

## Project Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit chatbot interface |
| `rag_chatbot.py` | Handbook chunking, TF-IDF vectorization, FAISS retrieval and answer handling |
| `campus_handbook.md` | Fictional student handbook |
| `test_questions.json` | Test questions and expected sections |
| `run_retrieval_tests.py` | Automated retrieval tests |
| `requirements.txt` | Required Python packages |
| `.env.example` | Optional configuration example |
| `.gitignore` | Excludes temporary files and sensitive information |

## Requirements

- Python 3.10 or newer
- Internet connection to install the packages
- A computer capable of running Python and Streamlit

No paid API key or local language model is required for the current implementation.

## Setup and Installation

### 1. Clone the Repository

```bash
git clone https://github.com/gopikakathiresan2006-debug/campus-rag-chatbot.git
cd campus-rag-chatbot
```

### 2. Create a Virtual Environment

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

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run Retrieval Tests

```bash
python run_retrieval_tests.py
```

The test script checks whether expected handbook sections can be retrieved for the test questions.

### 5. Start the Chatbot

```bash
python -m streamlit run app.py
```

Open the local Streamlit address displayed in the terminal to interact with the chatbot.

## How the System Works

```text
Student Handbook
       |
       v
Load Handbook
       |
       v
Split into Text Chunks
       |
       v
TF-IDF Vectorization
       |
       v
Store Vectors in FAISS
       |
       v
Student Question
       |
       v
Convert Question into TF-IDF Vector
       |
       v
Search Relevant Chunks
       |
       v
Check Similarity Score
       |
       v
Display Answer and Source Section
```

## Unknown Answer Handling

The supplied handbook does not contain information about:

- Admission cut-offs
- Transport bus routes
- Faculty phone numbers
- Past placement salary packages
- Rules for PhD students

For these topics, the chatbot responds:

"I don't know based on the supplied handbook. Please contact the Student Help Desk at extension 2101."

The implementation also uses a similarity threshold to avoid answering questions when the retrieved content is not sufficiently relevant.

## Testing

The project includes 10 test questions in `test_questions.json`.

The retrieval test script checks whether the expected handbook sections are found.

Manual testing also checks:

- Questions supported by the handbook.
- Questions outside the handbook's coverage.
- Whether the source section is displayed.
- Whether unsupported questions receive the correct unknown response.

## Implementation Details and Limitations

- TF-IDF is used for text vectorization. It is not a neural sentence-embedding model.
- FAISS stores and searches the normalized TF-IDF vectors.
- The chatbot displays retrieved handbook text directly rather than generating answers with a language model.
- Keyword checks handle the known unsupported topics.
- Similarity thresholds are not a perfect guarantee of answer accuracy.
- This is an educational prototype, not an official college support service.

**Note:** This version demonstrates document chunking, vectorization and retrieval. Neural embeddings and LLM-based answer generation are not included in the current implementation.

## API Keys and Privacy

The current implementation does not require paid API keys or external language-model services.

Do not upload passwords, private tokens or other sensitive credentials to the repository.

## Author

Prepared as an educational Generative AI internship practice project.
