
import sys
import json
import csv
import time
from pathlib import Path
from datetime import datetime
from statistics import mean

# Project paths
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.retriever import answer_question

EVAL_DIR = ROOT / "eval"
DATASET_PATH = EVAL_DIR / "dataset.json"
RESULTS_PATH = EVAL_DIR / "results.json"
CSV_PATH = EVAL_DIR / "results.csv"
SUMMARY_PATH = EVAL_DIR / "summary.json"


# Load evaluation questions
def load_dataset():
    with open(DATASET_PATH, encoding="utf-8") as file:
        return json.load(file)


# Save results after every question
def save_results(results):
    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    fields = [
        "id",
        "question",
        "category",
        "answer",
        "expected_refusal",
        "actual_refusal",
        "refusal_correct",
        "citation_valid",
        "source_match",
        "page_match",
        "section_match",
        "exact_citation_match",
        "retrieval_latency",
        "total_latency",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "trace_id",
        "error"
    ]

    with open(
        CSV_PATH, "w",
        newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(results)


# Normalize text for comparison
def normalize(value):
    return " ".join(
        str(value).strip().lower().split()
    )


# Extract metadata from citation records
def citation_metadata(citation):
    if not isinstance(citation, dict):
        return {}

    metadata = citation.get("metadata", {})

    if not isinstance(metadata, dict):
        metadata = {}

    return {**metadata, **citation}


# Verify source, page and section
def check_citations(test, citations):

    expected_source = test.get("expected_source")
    expected_page = test.get("expected_page")
    expected_section = test.get("expected_section")

    if test["expected_refusal"]:
        return None, None, None, None

    records = [
        citation_metadata(c)
        for c in citations
    ]

    matching_sources = [
        c for c in records
        if normalize(
            str(c.get("source", "")).replace(
                "\\", "/"
            ).split("/")[-1]
        ) == normalize(expected_source)
    ]

    source_match = bool(matching_sources)

    page_match = None
    section_match = None
    exact_match = None

    if expected_page is not None:
        page_match = any(
            normalize(c.get("page")) ==
            normalize(expected_page)
            for c in matching_sources
        )

    if expected_section is not None:
        section_match = any(
            normalize(c.get("section")) ==
            normalize(expected_section)
            for c in matching_sources
        )

    if (
        expected_page is not None
        and expected_section is not None
    ):
        exact_match = any(
            normalize(c.get("page")) ==
            normalize(expected_page)
            and
            normalize(c.get("section")) ==
            normalize(expected_section)
            for c in matching_sources
        )

    return (
        source_match,
        page_match,
        section_match,
        exact_match
    )


# Evaluate one question
def evaluate_question(test, session_id):

    start_time = time.perf_counter()

    result = answer_question(
        test["question"],
        session_id=session_id,
        tags=[
            "rag",
            "evaluation",
            "campus-policy"
        ]
    )

    citations = result.get("citations") or []

    (
        source_match,
        page_match,
        section_match,
        exact_match
    ) = check_citations(test, citations)

    actual_refusal = result.get("refused")
    token_usage = result.get("token_usage") or {}

    citation_valid = None

    if not test["expected_refusal"]:
        citation_valid = (
            actual_refusal is False
            and bool(citations)
            and result.get("citation_verified") is True
        )

    return {
        "id": test["id"],
        "question": test["question"],
        "category": test["category"],
        "answer": result.get("answer", ""),
        "expected_refusal": test["expected_refusal"],
        "actual_refusal": actual_refusal,
        "refusal_correct": (
            actual_refusal == test["expected_refusal"]
        ),
        "citation_valid": citation_valid,
        "source_match": source_match,
        "page_match": page_match,
        "section_match": section_match,
        "exact_citation_match": exact_match,
        "citations": citations,
        "metadata_filter": result.get("metadata_filter"),
        "retrieved_chunks": result.get("retrieved_chunks"),
        "retrieval_latency": result.get(
            "retrieval_latency"
        ),
        "total_latency": result.get(
            "total_latency",
            time.perf_counter() - start_time
        ),
        "input_tokens": token_usage.get("input_tokens"),
        "output_tokens": token_usage.get("output_tokens"),
        "total_tokens": token_usage.get("total_tokens"),
        "trace_id": result.get("trace_id"),
        "error": None
    }


# Calculate percentage for applicable results
def percentage(results, field):

    values = [
        r[field]
        for r in results
        if r.get(field) is not None
    ]

    if not values:
        return None

    return round(
        100 * sum(v is True for v in values)
        / len(values),
        2
    )


# Calculate average for numeric values
def average(results, field):

    values = [
        r[field]
        for r in results
        if isinstance(r.get(field), (int, float))
    ]

    if not values:
        return None

    return round(mean(values), 3)


# Calculate overall evaluation metrics
def generate_summary(results, total_questions):

    successful = [
        r for r in results
        if not r.get("error")
    ]

    out_of_scope = [
        r for r in successful
        if r["expected_refusal"]
    ]

    answerable = [
        r for r in successful
        if not r["expected_refusal"]
    ]

    summary = {
        "total_questions": total_questions,
        "attempted_questions": len(results),
        "successful_runs": len(successful),
        "errors": len(results) - len(successful),

        "refusal_accuracy_percent":
            percentage(successful, "refusal_correct"),

        "out_of_scope_refusal_percent":
            percentage(out_of_scope, "refusal_correct"),

        "citation_validity_percent":
            percentage(answerable, "citation_valid"),

        "source_match_percent":
            percentage(answerable, "source_match"),

        "page_match_percent":
            percentage(answerable, "page_match"),

        "section_match_percent":
            percentage(answerable, "section_match"),

        "exact_citation_match_percent":
            percentage(answerable, "exact_citation_match"),

        "exact_citation_cases_scored": sum(
            r.get("exact_citation_match") is not None
            for r in answerable
        ),

        "average_retrieval_latency_seconds":
            average(successful, "retrieval_latency"),

        "average_total_latency_seconds":
            average(successful, "total_latency"),

        "average_total_tokens":
            average(successful, "total_tokens"),

        "cumulative_tokens": sum(
            r.get("total_tokens") or 0
            for r in successful
        )
    }

    with open(
        SUMMARY_PATH, "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    return summary


# Main evaluation function
def main():

    dataset = load_dataset()

    session_id = datetime.now().strftime(
        "evaluation-%Y%m%d-%H%M%S"
    )

    results = []

    # Resume previously completed questions
    if RESULTS_PATH.exists():
        with open(
            RESULTS_PATH, encoding="utf-8"
        ) as file:
            results = json.load(file)

    completed_ids = {
        r["id"] for r in results
        if not r.get("error")
    }

    print("=" * 60)
    print("CAMPUS POLICY RAG - AUTOMATED EVALUATION")
    print("=" * 60)
    print("Total questions:", len(dataset))
    print("Previously completed:", len(completed_ids))

    for index, test in enumerate(dataset, start=1):

        if test["id"] in completed_ids:
            print("Skipping completed:", test["id"])
            continue

        print(
            f"\n[{index}/{len(dataset)}] {test['id']}",
            flush=True
        )
        print(test["question"], flush=True)

        try:

            result = evaluate_question(
                test, session_id
            )

            print(
                "Refusal correct:",
                result["refusal_correct"]
            )

            print(
                "Citation valid:",
                result["citation_valid"]
            )

            print(
                "Source match:",
                result["source_match"]
            )

            print(
                "Exact citation match:",
                result["exact_citation_match"]
            )

            print(
                "Latency:",
                result["total_latency"],
                "seconds"
            )

        except Exception as error:

            result = {
                "id": test["id"],
                "question": test["question"],
                "category": test["category"],
                "expected_refusal":
                    test["expected_refusal"],
                "error": str(error)
            }

            print("Error:", error)

        results = [
            r for r in results
            if r["id"] != test["id"]
        ]

        results.append(result)

        save_results(results)
        generate_summary(results, len(dataset))

        print("Progress saved.", flush=True)

    summary = generate_summary(
        results, len(dataset)
    )

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(json.dumps(summary, indent=4))

    print("\nResults saved in:")
    print(RESULTS_PATH)
    print(CSV_PATH)
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
