import uuid
import sys
from pathlib import Path

# Allow imports from the project root
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from src.config import OLLAMA_MODEL, DATA_DIR
from src.rag.retriever import answer_question


# Page configuration
st.set_page_config(
    page_title="Campus Policy Assistant",
    page_icon="🎓",
    layout="wide"
)


# Display a chatbot response
def display_response(result):

    st.write(result["answer"])

    if result["refused"]:
        st.warning(
            "Question is outside the available "
            "academic document context or could "
            "not be verified."
        )

    elif result["citation_verified"]:
        st.success("Citation verification passed")

    if result["citations"]:

        with st.expander(
            "Source citations",
            expanded=True
        ):

            for citation in result["citations"]:

                st.markdown(
                    f"**{citation['university']}**"
                )

                st.write(
                    "Document:",
                    citation["source"]
                )

                st.write(
                    "PDF page:",
                    citation["page"]
                )

                st.write(
                    "Section:",
                    citation["section"]
                )

                st.write(
                    "Chunk ID:",
                    citation["chunk_id"]
                )

                st.divider()

    with st.expander("RAG performance details"):

        col1, col2 = st.columns(2)

        col1.metric(
            "Retrieval time",
            f"{result['retrieval_latency']} s"
        )

        col2.metric(
            "Total response time",
            f"{result['total_latency']} s"
        )

        st.write("Metadata filter:")

        st.json(
            result["metadata_filter"] or {}
        )

        st.write("Retrieved chunks:")

        st.write(result["retrieved_chunks"])

        st.write("Token usage:")

        st.json(result["token_usage"])

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# Sidebar
with st.sidebar:

    st.header("Project Settings")

    university = st.selectbox(
        "Select university",
        [
            "All Universities",
            "University of Calcutta",
            "Telangana University"
        ]
    )

    st.divider()

    st.subheader("Model Information")

    st.write("Language model:", OLLAMA_MODEL)
    st.write("Embeddings: nomic-embed-text")
    st.write("Vector database: ChromaDB")
    st.write("Context window: 8192")

    st.divider()

    st.subheader("Available Documents")

    for pdf in sorted(DATA_DIR.glob("*.pdf")):
        st.write("📄", pdf.name)

    st.divider()

    st.caption(
        "Metadata-Filtered RAG "
        "+ Citation Verifier"
    )

    if st.button(
        "Clear Chat",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()


# Main page
st.title("🎓 Campus Policy Assistant")

st.markdown(
    "AI-powered Campus Policy and "
    "Examination Rules Q&A"
)

st.caption(
    "LLM & Generative AI Internship Mini Project"
)

st.divider()


# Project information
col1, col2, col3 = st.columns(3)

col1.metric(
    "AI Model",
    OLLAMA_MODEL
)

col2.metric(
    "Academic Documents",
    len(list(DATA_DIR.glob("*.pdf")))
)

col3.metric(
    "Project Track",
    "RAG"
)


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Welcome message
if not st.session_state.messages:

    st.info(
        "Welcome! Ask questions about attendance, "
        "examinations, admission, promotion, "
        "grading and other academic regulations."
    )


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "assistant":
            display_response(message["result"])

        else:
            st.write(message["content"])


# User input
question = st.chat_input(
    "Ask a question about academic rules..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    # Add selected university to retrieval query
    if university != "All Universities":

        search_question = (
            f"Regarding {university}: {question}"
        )

    else:
        search_question = question

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching academic documents "
            "and generating an answer..."
        ):

            try:

                result = answer_question(
                    search_question,
                     session_id=st.session_state.session_id,
                     tags=["rag", "streamlit", "campus-policy"]
                )

            except Exception as error:

                st.error(
                    f"An error occurred: {error}"
                )

                st.stop()

        display_response(result)

    st.session_state.messages.append({
        "role": "assistant",
        "result": result
    })
