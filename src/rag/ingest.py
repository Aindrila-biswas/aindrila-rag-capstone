
import re
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from src.config import (
    DATA_DIR,
    CHROMA_DIR,
    COLLECTION_NAME,
    get_embeddings
)


def get_university(filename):
    filename = filename.lower()

    if "calcutta" in filename:
        return "University of Calcutta"

    if "telangana" in filename:
        return "Telangana University"

    return "Unknown University"


def get_category(text):
    text = text.lower()

    categories = {
        "attendance": [
            "attendance", "absent", "presence"
        ],
        "examination": [
            "examination", "exam", "assessment"
        ],
        "promotion": [
            "promotion", "backlog", "semester"
        ],
        "admission": [
            "admission", "re-admission", "registration"
        ],
        "grading": [
            "grade", "marks", "credit", "cgpa"
        ]
    }

    scores = {
        category: sum(text.count(word) for word in words)
        for category, words in categories.items()
    }

    if max(scores.values()) == 0:
        return "general"

    return max(scores, key=scores.get)


def get_section(text):
    pattern = (
        r"(?im)^\s*(?:section|regulation|clause)"
        r"\s+[\w.()-]+[^\n]*"
    )

    match = re.search(pattern, text)

    if match:
        return match.group(0).strip()[:150]

    return "Not explicitly identified"


def load_documents():
    documents = []
    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            "No PDF files found in the data folder."
        )

    for pdf_path in pdf_files:
        print(f"\nLoading: {pdf_path.name}")

        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        valid_pages = []

        for page in pages:
            if not page.page_content.strip():
                continue

            page.metadata = {
                "source": pdf_path.name,
                "university": get_university(pdf_path.name),
                "page": page.metadata.get("page", 0) + 1
            }

            valid_pages.append(page)

        documents.extend(valid_pages)

        print(f"Total PDF pages: {len(pages)}")
        print(f"Pages with text: {len(valid_pages)}")

        if not valid_pages:
            print("WARNING: This PDF may require OCR.")

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["category"] = get_category(
            chunk.page_content
        )

        chunk.metadata["section"] = get_section(
            chunk.page_content
        )

        chunk.metadata["chunk_id"] = f"chunk_{index + 1}"

    return chunks


def create_vector_database(chunks):
    embeddings = get_embeddings()

    print("\nCreating vector embeddings...")
    print("This may take a few minutes.")

    vector_db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    # Remove old records to prevent duplicate entries.
    existing_ids = vector_db.get()["ids"]

    if existing_ids:
        vector_db.delete(ids=existing_ids)

    vector_db.add_documents(
        documents=chunks,
        ids=[
            chunk.metadata["chunk_id"]
            for chunk in chunks
        ]
    )

    return vector_db


def main():
    print("=" * 50)
    print("CAMPUS POLICY RAG - DATA INGESTION")
    print("=" * 50)

    documents = load_documents()

    if not documents:
        raise ValueError("No readable PDF text was found.")

    print(f"\nTotal readable pages: {len(documents)}")

    chunks = split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    vector_db = create_vector_database(chunks)

    print("\nSample chunk metadata:")
    print(chunks[0].metadata)

    print("\nSample chunk content:")
    print(chunks[0].page_content[:300])

    print("\nStored chunks:", len(vector_db.get()["ids"]))

    print("\n" + "=" * 50)
    print("DATA INGESTION COMPLETED SUCCESSFULLY!")
    print(f"Database saved at: {CHROMA_DIR}")
    print("=" * 50)


if __name__ == "__main__":
    main()
