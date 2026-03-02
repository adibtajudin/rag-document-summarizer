"""
rag_pipeline.py
Core RAG pipeline: load → chunk → embed → store → retrieve → generate.
All LLM and embedding providers are injected — no secrets here.
"""

from pathlib import Path

from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate


PROMPT_TEMPLATE = """Use the information from the document to answer the question below.
If the answer is not in the document, say "I don't know" — do not fabricate an answer.

{context}

Question: {question}
"""


def load_documents(path: str) -> list:
    """
    Load text documents from a file path or directory.

    Args:
        path: Path to a .txt file or a directory containing .txt files.

    Returns:
        List of LangChain Document objects.
    """
    p = Path(path)
    docs = []
    if p.is_dir():
        files = list(p.glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"No .txt files found in directory: {path}")
        for file in files:
            loader = TextLoader(str(file), encoding="utf-8")
            docs.extend(loader.load())
    else:
        loader = TextLoader(str(p), encoding="utf-8")
        docs = loader.load()
    return docs


def build_vector_store(docs: list) -> Chroma:
    """
    Chunk documents and store embeddings in ChromaDB (in-memory).

    Args:
        docs: List of LangChain Document objects.

    Returns:
        Chroma vector store instance.
    """
    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings()
    return Chroma.from_documents(chunks, embeddings)


def make_qa_chain(vector_store: Chroma, llm) -> ConversationalRetrievalChain:
    """
    Build a conversational retrieval chain with prompt grounding and memory.

    Args:
        vector_store: Populated Chroma vector store.
        llm: Any LangChain-compatible LLM instance.

    Returns:
        ConversationalRetrievalChain ready for use.
    """
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
    )
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(),
        memory=memory,
        get_chat_history=lambda h: h,
        return_source_documents=False,
        combine_docs_chain_kwargs={"prompt": prompt},
    )


def ask_loop(chain: ConversationalRetrievalChain) -> None:
    """
    Run an interactive Q&A loop in the terminal.
    Type 'quit', 'exit', or 'bye' to stop.

    Args:
        chain: A ConversationalRetrievalChain instance.
    """
    print("\n" + "=" * 60)
    print("  RAG Document Q&A")
    print("  Type 'quit', 'exit', or 'bye' to stop.")
    print("=" * 60 + "\n")

    history = []
    while True:
        try:
            query = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nAgent: Goodbye!")
            break

        if not query:
            continue

        if query.lower() in {"quit", "exit", "bye"}:
            print("Agent: Goodbye!")
            break

        result = chain({"question": query}, {"chat_history": history})
        answer = result["answer"]
        history.append((query, answer))
        print(f"\nAgent: {answer}\n")
