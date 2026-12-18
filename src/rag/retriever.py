from langfuse import observe, propagate_attributes
from src.config import get_langfuse
from src.config import get_langfuse_handler
from src.prompts import PROMPT_VERSION

import re
import time

from langchain_chroma import Chroma
from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from src.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    get_embeddings,
    get_llm
)

from src.prompts import (
    SYSTEM_PROMPT,
    USER_PROMPT,
    REFUSAL_MESSAGE
)


def get_vector_db():
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR)
    )

@observe(name="metadata-filter-extraction")
def extract_metadata_filter(question):
    question = question.lower()

    university = None
    category = None

    calcutta = any(word in question for word in [
        "calcutta", "kolkata"
    ])

    telangana = "telangana" in question

    if calcutta and not telangana:
        university = "University of Calcutta"

    elif telangana and not calcutta:
        university = "Telangana University"

    categories = {
        "attendance": [
            "attendance", "absent", "presence"
        ],
        "examination": [
            "exam", "examination", "assessment"
        ],
        "promotion": [
            "promotion", "backlog"
        ],
        "admission": [
            "admission", "registration"
        ],
        "grading": [
            "grade", "marks", "cgpa", "credit"
        ]
    }

    for name, keywords in categories.items():
        if any(word in question for word in keywords):
            category = name
            break

    filters = []

    if university:
        filters.append({
            "university": university
        })

    if category:
        filters.append({
            "category": category
        })

    if len(filters) == 2:
        metadata_filter = {"$and": filters}

    elif len(filters) == 1:
        metadata_filter = filters[0]

    else:
        metadata_filter = None

    return metadata_filter, university, category



@observe(name="document-retrieval", as_type="retriever")
def retrieve_documents(question, k=8):
    from langchain_core.documents import Document

    start_time = time.perf_counter()
    vector_db = get_vector_db()

    metadata_filter, university, category = (
        extract_metadata_filter(question)
    )

    university_filter = (
        {"university": university}
        if university else None
    )

    documents = []
    existing_ids = set()

    def add_documents(new_documents, limit):
        for doc in new_documents:
            if len(documents) >= limit:
                break

            chunk_id = doc.metadata["chunk_id"]

            if chunk_id not in existing_ids:
                documents.append(doc)
                existing_ids.add(chunk_id)

    # 1. Semantic search
    semantic_docs = vector_db.similarity_search(
        query=question,
        k=k,
        filter=university_filter
    )

    add_documents(semantic_docs, 4)

    # 2. Keyword search
    stopwords = {
        "what", "are", "the", "is", "at", "of",
        "in", "a", "an", "for", "to", "and",
        "explain", "regarding", "university",
        "calcutta", "kolkata", "telangana",
        "how", "can", "does", "do", "rules",
        "system", "requirements"
    }

    keywords = set(
        re.findall(r"\b[a-z]+\b", question.lower())
    ) - stopwords

    synonyms = {
        "eligibility": {
            "eligible", "permitted", "attendance"
        },
        "examination": {"exam", "examinations"},
        "grading": {"grade", "grades", "cgpa", "sgpa"},
        "credits": {"credit"},
        "assessment": {"evaluation"},
        "promotion": {"promoted", "backlogs"}
    }

    expanded_keywords = set(keywords)

    for word in keywords:
        expanded_keywords.update(
            synonyms.get(word, set())
        )

    stored = vector_db.get(
        where=university_filter
    )

    ranked_docs = []

    for content, metadata in zip(
        stored["documents"],
        stored["metadatas"]
    ):
        words = set(
            re.findall(r"\b[a-z]+\b", content.lower())
        )

        score = (
            2 * len(keywords & words)
            + len((expanded_keywords - keywords) & words)
        )

        if score > 0:
            ranked_docs.append((
                score,
                Document(
                    page_content=content,
                    metadata=metadata
                )
            ))

    ranked_docs.sort(
        key=lambda item: item[0],
        reverse=True
    )

    keyword_docs = [
        doc for score, doc in ranked_docs
    ]

    # 3. Combine semantic and keyword results
    add_documents(keyword_docs, min(k, 7))

    # 4. Fill remaining positions
    add_documents(semantic_docs, k)

    latency = time.perf_counter() - start_time

    return documents, university_filter, latency


def build_context(documents):
    context_parts = []

    for doc in documents:
        metadata = doc.metadata

        context_parts.append(
            f"Chunk ID: {metadata['chunk_id']}\n"
            f"University: {metadata['university']}\n"
            f"Source: {metadata['source']}\n"
            f"Page: {metadata['page']}\n"
            f"Section: {metadata['section']}\n"
            f"Category: {metadata['category']}\n"
            f"Content:\n{doc.page_content}"
        )

    return "\n\n---\n\n".join(context_parts)

@observe(name="citation-verification")
def verify_citations(answer, documents):
    cited_ids = re.findall(
        r"\[(chunk_\d+)\]", answer
    )

    available_chunks = {
        doc.metadata["chunk_id"]: doc
        for doc in documents
    }

    if not cited_ids:
        return False, []

    citations = []

    for chunk_id in dict.fromkeys(cited_ids):

        if chunk_id not in available_chunks:
            return False, []

        metadata = available_chunks[chunk_id].metadata

        citations.append({
            "chunk_id": chunk_id,
            "university": metadata["university"],
            "source": metadata["source"],
            "page": metadata["page"],
            "section": metadata["section"]
        })

    return True, citations


def _answer_question(question, config=None):
    start_time = time.perf_counter()

    documents, metadata_filter, retrieval_latency = (
        retrieve_documents(question)
    )

    result = {
        "question": question,
        "answer": REFUSAL_MESSAGE,
        "citations": [],
        "citation_verified": False,
        "refused": True,
        "metadata_filter": metadata_filter,
        "retrieved_chunks": [
            doc.metadata["chunk_id"]
            for doc in documents
        ],
        "retrieval_latency": round(
            retrieval_latency, 3
        ),
        "token_usage": {}
    }

    if documents:
        context = build_context(documents)

        llm = get_llm()

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=USER_PROMPT.format(
                    context=context,
                    question=question
                )
            )
        ]

        response = llm.invoke(
            messages,
            config=config
        )

        answer = response.content

        if isinstance(answer, list):
            answer = "".join(
                block.get("text", "")
                for block in answer
                if isinstance(block, dict)
                and block.get("type") == "text"
            )

        answer = re.sub(
            r"<think>.*?</think>",
            "",
            answer,
            flags=re.DOTALL
        ).strip()

        result["token_usage"] = (
            response.usage_metadata or {}
        )

        normalized = " ".join(answer.lower().split())
        refusal = REFUSAL_MESSAGE.lower()

        if refusal not in normalized:
            verified, citations = verify_citations(
                answer, documents
            )

            if verified:
                result["answer"] = answer
                result["citations"] = citations
                result["citation_verified"] = True
                result["refused"] = False

    result["total_latency"] = round(
        time.perf_counter() - start_time, 3
    )

    return result


def answer_question(
    question,
    config=None,
    session_id="terminal-session",
    tags=None
):
    langfuse = get_langfuse()
    handler = get_langfuse_handler()

    run_config = dict(config or {})
    run_config["callbacks"] = [handler]

    with langfuse.start_as_current_observation(
        as_type="span",
        name="campus-policy-rag"
    ) as span:

        with propagate_attributes(
            session_id=session_id,
            tags=tags or [
                "rag",
                "campus-policy",
                "qwen3-4b"
            ],
            metadata={
                "prompt_version": PROMPT_VERSION,
                "track": "RAG"
            }
        ):
            span.update(
                input={"question": question}
            )

            result = _answer_question(
                question,
                config=run_config
            )

            span.update(output=result)

            result["trace_id"] = (
                langfuse.get_current_trace_id()
            )

    langfuse.flush()

    return result


def main():
    print("=" * 50)
    print("CAMPUS POLICY RAG ASSISTANT")
    print("=" * 50)
    print("Type exit to close the chatbot.")

    while True:
        question = input("\nAsk a question: ").strip()

        if question.lower() == "exit":
            print("Chatbot closed.")
            break

        if not question:
            continue

        result = answer_question(question)

        print("\nAnswer:")
        print(result["answer"])

        print("\nMetadata filter:")
        print(result["metadata_filter"])

        print("\nRetrieved chunks:")
        print(result["retrieved_chunks"])

        print("\nSources:")

        for citation in result["citations"]:
            print(
                f"- {citation['university']} | "
                f"{citation['source']} | "
                f"Page {citation['page']} | "
                f"Section: {citation['section']}"
            )

        print(
            "\nCitation verified:",
            result["citation_verified"]
        )

        print(
            "Refused:",
            result["refused"]
        )

        print(
            "Retrieval latency:",
            result["retrieval_latency"],
            "seconds"
        )

        print(
            "Total response time:",
            result["total_latency"],
            "seconds"
        )

        print(
            "Token usage:",
            result["token_usage"]
        )


if __name__ == "__main__":
    main()
