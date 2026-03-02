# RAG Document Summarizer

A privacy-first question-answering system that lets you query your own private documents locally using Retrieval-Augmented Generation (RAG), LangChain, and IBM WatsonX. Documents never leave your machine — only the relevant text excerpts are sent to the LLM for generation.

---

## What It Does

- **Loads** local `.txt` documents from a configurable directory
- **Chunks and embeds** documents into a local ChromaDB vector store using HuggingFace sentence embeddings
- **Retrieves** the most semantically relevant chunks for each question
- **Generates** grounded, document-anchored answers via IBM WatsonX (Granite model)
- **Maintains conversation memory** — follow-up questions reference prior context
- **Refuses to hallucinate** — responds with "I don't know" when the answer is not in the document

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | [IBM WatsonX](https://www.ibm.com/watsonx) — `ibm/granite-3-3-8b-instruct` |
| Orchestration | [LangChain](https://www.langchain.com/) `0.1.16` |
| Vector Store | [ChromaDB](https://www.trychroma.com/) |
| Embeddings | HuggingFace `all-mpnet-base-v2` (local) |
| Env Management | [python-dotenv](https://github.com/theskumar/python-dotenv) |

---

## Architecture

```
Documents (local)
      │
      ▼
 ┌─────────┐     ┌──────────────┐     ┌──────────────┐
 │  Load   │────▶│  Chunk/Split │────▶│    Embed     │
 │TextLoader│    │CharacterText │     │ HuggingFace  │
 └─────────┘     │  Splitter    │     │  Embeddings  │
                 └──────────────┘     └──────┬───────┘
                                             │
                                      ┌──────▼───────┐
                                      │   ChromaDB   │
                                      │ Vector Store │
                                      └──────┬───────┘
                                             │
                          User Query ───────▶│
                                      ┌──────▼───────┐
                                      │   Retrieve   │
                                      │ Top-K Chunks │
                                      └──────┬───────┘
                                             │
                                      ┌──────▼───────┐
                                      │   Generate   │
                                      │  WatsonX LLM │
                                      └──────┬───────┘
                                             │
                                          Answer
```

---

## Project Structure

```
rag-document-summarizer/
├── notebooks/
│   └── rag_document_summarizer.ipynb   # Cleaned, output-free notebook
├── src/
│   ├── rag_pipeline.py                 # Core pipeline functions
│   └── app.py                          # CLI entry point
├── data/
│   └── sample_docs/
│       └── companyPolicies.txt         # Sample document (safe dummy data)
├── .env.example                        # Environment variable template
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/adibtajudin/rag-document-summarizer.git
cd rag-document-summarizer
```

### 2. Create a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```env
WATSONX_API_KEY=your_api_key_here
WATSONX_URL=https://us-south.ml.cloud.ibm.com
PROJECT_ID=your_project_id_here
```

> To obtain a WatsonX API key, refer to the [IBM WatsonX documentation](https://www.ibm.com/docs/en/watsonx-as-a-service).

### 5. Add your documents *(optional)*

Drop any `.txt` files into `data/sample_docs/`. The pipeline will load all of them automatically. The included `companyPolicies.txt` is provided as a safe, non-sensitive example.

---

## Usage

### CLI Application

```bash
python src/app.py
```

Example session:

```
Loading documents...
  1 document(s) loaded.

Building vector store...
  Vector store ready.

Initialising LLM...
  LLM ready.

============================================================
  RAG Document Q&A
  Type 'quit', 'exit', or 'bye' to stop.
============================================================

You: What is the mobile phone policy?
Agent: The Mobile Phone Policy outlines standards for responsible device usage...

You: Can you summarize all the policies?
Agent: The document covers nine company policies including...

You: exit
Agent: Goodbye!
```

### Jupyter Notebook

Open `notebooks/rag_document_summarizer.ipynb` in JupyterLab or VS Code and run cells sequentially.

---

## Privacy & Security

- **Documents are processed locally.** Only the retrieved text excerpts (not the full document) are sent to the WatsonX API for generation.
- **API keys are never hardcoded.** All credentials are loaded from `.env` which is git-ignored.
- **`.env` must never be committed.** The `.gitignore` is pre-configured to exclude it.
- For fully air-gapped use, replace the WatsonX LLM with a local model (e.g., via Ollama) and the embeddings are already local.

---

## Credits & Attribution

This project was adapted and refactored from the IBM Skills Network lab:
> *"Summarize Private Documents Using RAG, LangChain, and LLMs"*
> — IBM Skills Network / Cognitive Class

Original authors: Kang Wang, Faranak Heidari, Sina Nazeri, Wojciech Fulmyk (IBM).

Refactored into a modular, portfolio-ready project with security hardening, CLI application, and professional project structure.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
