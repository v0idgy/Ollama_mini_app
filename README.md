# Cat Facts RAG Chatbot (Ollama Mini App)

A lightweight Retrieval-Augmented Generation (RAG) chatbot built with **Ollama** and **Streamlit** that answers user questions about cats using facts from `cat-facts.txt`.

## Features

- **In-memory vector search**: Embeds each fact from `cat-facts.txt` and retrieves the top-`k` most relevant facts using cosine similarity.
- **Grounded streaming responses**: Injects the retrieved facts into the system prompt and streams answers token-by-token from a local Ollama language model.
- **Interactive Streamlit UI** (`app.py`):
  - Chat interface with persistent session history and a **Clear conversation** button.
  - Configurable `top_k` retrieval slider (`1`–`10`, default `3`).
  - Expandable **Retrieved context** view under each answer showing matched facts and cosine similarity scores.
  - `@st.cache_resource` caching so embeddings are computed once per app session.
- **CLI & Notebook exploration**: Includes a standalone terminal script (`main.py`) and an exploratory Jupyter notebook (`exp.ipynb`).

## Project Structure

```text
Ollama_mini_app/
├── app.py              # Streamlit web interface
├── main.py             # Minimal CLI version
├── exp.ipynb           # Exploratory notebook for prototyping the RAG pipeline
├── cat-facts.txt       # Knowledge base containing 150 cat facts (one per line)
├── requirements.txt    # Python dependencies (ollama, streamlit)
└── ollama/             # Local Python virtual environment (git-ignored)
```

## Prerequisites

1. **Python 3.12+**
2. **[Ollama](https://ollama.com/)** installed and running locally.
3. Pull the embedding and language models used by the app:

```bash
ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF
```

## Setup

### Using the existing virtual environment (`./ollama`)

Dependencies are already configured for the local `./ollama` environment. To ensure everything in `requirements.txt` is installed:

```bash
./ollama/bin/pip install -r requirements.txt
```

### Or create a fresh virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Run the Streamlit Web UI

Make sure the Ollama service is running, then start the Streamlit app:

```bash
./ollama/bin/streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`), type a question about cats in the chat input, and view the streamed response along with the retrieved source facts.

### Run the CLI Script

```bash
./ollama/bin/python main.py
```

## How It Works

1. **Index**: On startup, `load_vector_db()` reads `cat-facts.txt` and generates an embedding for each line using `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf`.
2. **Retrieve**: When you submit a query, `retrieve()` embeds the query, computes cosine similarity against all stored fact embeddings, and selects the top-`k` chunks.
3. **Generate**: `stream_chat_response()` passes the retrieved chunks as context in the system prompt to `hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF` via `ollama.chat(..., stream=True)` and streams the final answer to the UI.
