# Failure Case Analysis and Improvement

## 1. Baseline Evaluation

The RAG chatbot was evaluated using 15 questions, including academic policy questions, challenging questions and out-of-scope questions.

| Metric | Baseline Result |
|---|---:|
| Total questions | 15 |
| Successful executions | 15 |
| Execution errors | 0 |
| Refusal accuracy | 73.33% |
| Citation validity | 66.67% |
| Source matching | 66.67% |
| Out-of-scope refusal accuracy | 100% |

## 2. Identified Failure Cases

Four questions received refusal responses despite being marked as answerable in the evaluation dataset.

- Q05: Internal assessment at the University of Calcutta.
- Q08: Grading system at Telangana University.
- Q09: Examination eligibility at Telangana University.
- Q10: Academic credits at Telangana University.

## 3. Root Cause Analysis

The following limitations were identified:

- Restrictive category-based metadata filtering.
- Limited retrieval of five document chunks.
- Semantic search sometimes retrieved irrelevant information.
- Possible absence of specific academic policies in the source documents.
- Difficulty interpreting tabular information from PDF documents.

## 4. Improvements Implemented

The original retrieval mechanism was replaced with a lightweight hybrid retrieval approach.

The improvements included:

- Increasing the number of retrieved chunks from five to eight.
- Combining semantic search with keyword-based search.
- Introducing whole-word keyword matching.
- Expanding search terms using synonyms.
- Preserving university-specific metadata filtering.
- Removing duplicate document chunks.
- Maintaining Langfuse tracing and citation verification.

## 5. Improvement Testing

### Case 1: Examination Eligibility at Telangana University (Q09)

Before improvement, the chatbot refused to answer the question.

After implementing hybrid retrieval, the chatbot successfully generated an answer explaining regular course requirements and the minimum attendance requirement of 75%.

| Parameter | Before | After |
|---|---:|---:|
| Answer generated | No | Yes |
| Citation verification check | Failed | Passed |
| Retrieved chunks | 5 | 8 |
| Retrieval latency | 2.051 sec | 3.908 sec |
| Total response time | 26.494 sec | 120.324 sec |

The improvement recovered relevant information but increased response time.

### Case 2: Academic Credits at Telangana University (Q10)

The improved retrieval mechanism successfully retrieved chunks containing BCA course credit tables. However, the language model continued to refuse the question.

This remains an unresolved limitation involving answer generation and the broad wording of the question.

## 6. Remaining Limitations

- Limited coverage of certain academic policies.
- Difficulty interpreting PDF tables.
- High response latency when running the language model locally.
- Grouped citations are not fully recognised by the current citation verification mechanism.
- Citation ID verification does not guarantee factual correctness.
- The complete evaluation was not repeated after the retrieval improvements.

## 7. Future Improvements

- Expand the knowledge base with additional official academic documents.
- Improve PDF table extraction.
- Implement BM25-based hybrid retrieval and reranking.
- Introduce refusal-based retrieval retries.
- Improve citation verification.
- Optimise model inference speed.
- Conduct a complete post-improvement evaluation.

## 8. Conclusion

The failure analysis demonstrated that hybrid retrieval can improve access to relevant academic information. The targeted test for examination eligibility showed a successful improvement over the baseline.

The system maintains document-grounded answering and refusal mechanisms. Further improvements are required to address document coverage, response latency and complex academic questions.