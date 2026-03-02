"""
app.py
CLI entry point for the RAG Document Summarizer.

Usage:
    python src/app.py

Requires a .env file in the project root with:
    WATSONX_API_KEY=...
    WATSONX_URL=https://us-south.ml.cloud.ibm.com
    PROJECT_ID=your-project-id
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Allow imports from src/ when running as python src/app.py
sys.path.insert(0, str(Path(__file__).parent))

from rag_pipeline import load_documents, build_vector_store, make_qa_chain, ask_loop


def build_llm():
    """Initialise IBM WatsonX LLM from environment variables."""
    from ibm_watsonx_ai.foundation_models import Model
    from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
    from ibm_watsonx_ai.foundation_models.utils.enums import DecodingMethods
    from ibm_watson_machine_learning.foundation_models.extensions.langchain import WatsonxLLM

    api_key = os.getenv("WATSONX_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "WATSONX_API_KEY is not set. "
            "Copy .env.example to .env and fill in your credentials."
        )

    credentials = {
        "url": os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"),
        "api_key": api_key,
    }
    project_id = os.getenv("PROJECT_ID")
    if not project_id:
        raise EnvironmentError("PROJECT_ID is not set in .env.")

    model = Model(
        model_id="ibm/granite-3-3-8b-instruct",
        params={
            GenParams.DECODING_METHOD: DecodingMethods.GREEDY,
            GenParams.MAX_NEW_TOKENS: 256,
            GenParams.TEMPERATURE: 0.5,
        },
        credentials=credentials,
        project_id=project_id,
    )
    return WatsonxLLM(model=model)


def main():
    docs_path = Path(__file__).parent.parent / "data" / "sample_docs"

    print("Loading documents...")
    docs = load_documents(str(docs_path))
    print(f"  {len(docs)} document(s) loaded.\n")

    print("Building vector store...")
    vector_store = build_vector_store(docs)
    print("  Vector store ready.\n")

    print("Initialising LLM...")
    llm = build_llm()
    print("  LLM ready.\n")

    chain = make_qa_chain(vector_store, llm)
    ask_loop(chain)


if __name__ == "__main__":
    main()
