# Campus Policy & Exam Rules Q&A Chatbot

## Project Overview

This project is a Retrieval-Augmented Generation (RAG) chatbot developed as part of the LLM and Generative AI internship capstone project.

The chatbot helps students find information about academic policies, examination rules, attendance requirements and semester promotion using university documents.

## Problem Statement

Students often find it difficult to locate specific academic rules within lengthy university documents. This project provides a conversational interface that retrieves relevant information and generates document-grounded answers with citations.

## Key Features

- Interactive Streamlit chatbot
- PDF document ingestion and chunking
- Semantic and keyword-based hybrid retrieval
- University-specific metadata filtering
- Source citations and citation ID verification
- Out-of-scope question refusal
- Langfuse tracing and monitoring
- Token usage and latency tracking
- Automated evaluation and failure analysis
- Local LLM inference using Ollama

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Large language model | Qwen3:4b |
| Embedding model | nomic-embed-text |
| Model runtime | Ollama |
| Vector database | ChromaDB |
| RAG framework | LangChain |
| User interface | Streamlit |
| Observability | Langfuse |
| PDF processing | PyPDF |
| Development environment | VS Code |

## Knowledge Base

The knowledge base contains academic documents from:

- University of Calcutta
- Telangana University

A total of 134 document chunks were created during ingestion. Each chunk contains metadata such as university, source, page number, category and chunk ID.

## System Architecture

User Question → Metadata Extraction → Hybrid Retrieval → Context Construction → LLM Answer Generation → Citation Verification → Final Response

Langfuse monitors the retrieval and answer generation workflow.

## Project Structure

```text
aindrila-rag-capstone/
├── data/
│   ├── calcutta_exam_rules.pdf
│   ├── telangana_academic_rules.pdf
│   └── sample_queries.json
├── src/
│   ├── config.py
│   ├── prompts.py
│   ├── app.py
│   └── rag/
│       ├── ingest.py
│       └── retriever.py
├── eval/
│   ├── baseline/
│   ├── dataset.json
│   ├── run_eval.py
│   ├── results.json
│   ├── results.csv
│   ├── summary.json
│   └── failure_case.md
├── docs/
│   └── langfuse_traces/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Create a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Install Ollama and download the models

```powershell
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

Ensure that Ollama is running before starting the application.

### 4. Configure environment variables

```powershell
Copy-Item .env.example .env
```

Configure the Langfuse credentials and other required environment variables in the .env file.

Actual API keys must not be committed to GitHub.

### 5. Ingest the documents

```powershell
python -m src.rag.ingest
```

### 6. Launch the chatbot

```powershell
python -m streamlit run src/app.py
```

### 7. Run the evaluation

```powershell
python -m eval.run_eval
```

## Sample Questions

- What is the minimum attendance requirement at Telangana University?
- What are the examination eligibility requirements at Telangana University?
- What are the attendance rules at the University of Calcutta?
- Who won the FIFA World Cup?

The last question demonstrates the out-of-scope refusal mechanism.

## Baseline Evaluation Results

The system was evaluated using 15 questions.

| Metric | Result |
|---|---:|
| Total questions | 15 |
| Successful executions | 15 |
| Execution errors | 0 |
| Refusal accuracy | 73.33% |
| Citation validity | 66.67% |
| Source matching | 66.67% |
| Out-of-scope refusal accuracy | 100% |

These results represent the baseline system before hybrid retrieval improvements.

## Failure Analysis and Improvement

The baseline evaluation identified four unexpected refusals.

A lightweight hybrid retrieval approach was implemented using semantic search, whole-word keyword matching and synonym expansion.

Targeted testing demonstrated that the improved system successfully answered a previously failed question about examination eligibility at Telangana University.

The academic credits question remained unresolved. A complete post-improvement evaluation was not conducted.

Detailed analysis is available in eval/failure_case.md.

## Langfuse Observability

Langfuse is used to monitor:

- LLM generations
- Document retrieval
- Metadata filtering
- Citation verification
- Token consumption
- Response latency
- Sessions and evaluation traces
- Prompt management

Screenshots are available in docs/langfuse_traces/.

## Limitations

- Limited academic document coverage.
- High response latency on local hardware.
- Difficulty interpreting complex PDF tables.
- Incomplete recognition of grouped citations.
- Citation ID verification does not guarantee factual correctness.
- Full post-improvement evaluation remains pending.

## Future Scope

- Expand the academic knowledge base.
- Implement BM25 retrieval and reranking.
- Improve citation verification.
- Optimise model inference speed.
- Improve PDF table extraction.
- Conduct comprehensive post-improvement evaluation.

## Conclusion

This project demonstrates the implementation of a document-grounded RAG chatbot using a locally hosted language model, hybrid retrieval, vector storage, automated evaluation and Langfuse observability.

The system provides a foundation for building reliable academic information assistants while demonstrating the importance of evaluation and continuous improvement.

## Developed By

Aindrila Biswas

LLM and Generative AI Internship Capstone Project