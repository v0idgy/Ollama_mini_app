from pathlib import Path
import ollama
import streamlit as st

LANGUAGE_MODEL = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"
EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
DATA_PATH = Path(__file__).parent / "cat-facts.txt"

INSTRUCTION_PROMPT = (
    "You are a helpful assistant that answers questions based on the provided context. "
    "Use the retrieved chunks to formulate your answer. "
    "If the information is not sufficient, say you don't know."
)


def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)


@st.cache_resource(show_spinner="Indexing cat facts into vector database...")
def load_vector_db(data_path: Path, embedding_model: str) -> list[tuple[str, list[float]]]:
    """Load facts from disk and compute embeddings once per app session."""
    with open(data_path, "r", encoding="utf-8") as f:
        dataset = [line.strip() for line in f if line.strip()]

    vector_db = []
    for chunk in dataset:
        embedding = ollama.embed(embedding_model, input=chunk)["embeddings"][0]
        vector_db.append((chunk, embedding))
    return vector_db


def retrieve(
    query: str,
    vector_db: list[tuple[str, list[float]]],
    embedding_model: str,
    top_k: int = 3,
) -> list[tuple[str, float]]:
    """Retrieve the top-k most relevant chunks and their similarity scores."""
    query_embedding = ollama.embed(embedding_model, input=query)["embeddings"][0]
    similarities = [
        (chunk, cosine_similarity(query_embedding, embedding))
        for chunk, embedding in vector_db
    ]
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]


def stream_chat_response(query: str, retrieved_chunks: list[str], model: str):
    """Stream the assistant response grounded in retrieved chunks."""
    context = "\n".join(f"- {chunk}" for chunk in retrieved_chunks)
    system_content = f"{INSTRUCTION_PROMPT}\n\nRetrieved context:\n{context}"

    stream = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_content},
            {"role": "user", "content": query},
        ],
        stream=True,
    )
    for chunk in stream:
        yield chunk["message"]["content"]


def render_sources(sources: list[tuple[str, float]]) -> None:
    """Display retrieved context chunks and similarity scores in an expander."""
    if not sources:
        return
    with st.expander("Retrieved context"):
        for idx, (chunk, score) in enumerate(sources, start=1):
            st.markdown(f"**{idx}.** (score: `{score:.3f}`) {chunk}")


def main() -> None:
    st.set_page_config(page_title="Cat Facts Chatbot", page_icon="🐱", layout="centered")
    st.title("🐱 Cat Facts RAG Chatbot")
    st.caption("Ask a question about cats and get an answer grounded in `cat-facts.txt`.")

    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("Top retrieved facts (k)", min_value=1, max_value=10, value=3)
        st.divider()
        st.markdown(f"**Language model:** `{LANGUAGE_MODEL}`")
        st.markdown(f"**Embedding model:** `{EMBEDDING_MODEL}`")
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if not DATA_PATH.exists():
        st.error(f"Dataset file not found at `{DATA_PATH}`.")
        st.stop()

    try:
        vector_db = load_vector_db(DATA_PATH, EMBEDDING_MODEL)
    except Exception as exc:
        st.error(
            f"Failed to initialize embeddings with Ollama (`{EMBEDDING_MODEL}`). "
            f"Make sure Ollama is running and the model is available.\n\nDetails: {exc}"
        )
        st.stop()

    with st.sidebar:
        st.caption(f"Indexed {len(vector_db)} cat facts.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_sources(msg.get("sources", []))

    query = st.chat_input("What's your query about cats?")
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching cat facts and generating response..."):
                    sources = retrieve(query, vector_db, EMBEDDING_MODEL, top_k=top_k)
                    chunks = [chunk for chunk, _ in sources]
                response_text = st.write_stream(
                    stream_chat_response(query, chunks, LANGUAGE_MODEL)
                )
                render_sources(sources)

                st.session_state.messages.append(
                    {"role": "assistant", "content": response_text, "sources": sources}
                )
            except Exception as exc:
                st.error(f"Error generating response from Ollama: {exc}")


if __name__ == "__main__":
    main()
