
import os
import csv

from dotenv import load_dotenv

from agent import (
    get_vector_store,
    load_all_chunks,
    build_bm25_index,
    get_reranker,
    hybrid_search,
    multi_query_search,
)

from evaluation_dataset import EVALUATION_DATASET


# =====================================================
# 1. CONFIGURATION
# =====================================================

load_dotenv()

OUTPUT_FILE = "rag_retrieval_comparison.csv"
SUMMARY_FILE = "rag_retrieval_comparison_summary.csv"

TOP_K = 4

RETRIEVAL_MODES = [
    "chroma",
    "rerank",
    "hybrid",
    "full",
    "multi_query",
]


# =====================================================
# 2. INITIALIZE KNOWLEDGE BASE
# =====================================================

def initialize_evaluation():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing from .env"
        )

    print("\nInitializing ChromaDB...")

    vector_store = get_vector_store(api_key)

    print("\nLoading indexed document chunks...")

    chunks = load_all_chunks(vector_store)

    if not chunks:
        raise ValueError(
            "No documents indexed in ChromaDB."
        )

    print(f"Loaded {len(chunks)} chunks.")

    print("\nBuilding BM25 index...")

    bm25 = build_bm25_index(chunks)

    print("\nEvaluation initialization completed.")

    return vector_store, chunks, bm25


# =====================================================
# 3. CHUNK-LEVEL METRICS
# =====================================================

def calculate_metrics(
    retrieved_chunk_ids,
    relevant_chunk_ids,
    top_k
):

    relevant = set(relevant_chunk_ids)

    unique_retrieved = list(
        dict.fromkeys(retrieved_chunk_ids)
    )[:top_k]

    if not unique_retrieved or not relevant:

        return {
            "precision": 0.0,
            "recall": 0.0,
            "mrr": 0.0,
            "chunk_hit": 0,
        }

    relevant_retrieved = (
        set(unique_retrieved).intersection(relevant)
    )

    precision = (
        len(relevant_retrieved) / len(unique_retrieved)
    )

    recall = (
        len(relevant_retrieved) / len(relevant)
    )

    mrr = 0.0

    for rank, chunk_id in enumerate(
        unique_retrieved,
        start=1
    ):

        if chunk_id in relevant:

            mrr = 1 / rank
            break

    chunk_hit = int(bool(relevant_retrieved))

    return {
        "precision": precision,
        "recall": recall,
        "mrr": mrr,
        "chunk_hit": chunk_hit,
    }


# =====================================================
# 4. SOURCE-LEVEL HIT RATE
# =====================================================

def calculate_source_hit(
    retrieved_sources,
    relevant_sources
):

    return int(
        bool(
            set(retrieved_sources).intersection(
                set(relevant_sources)
            )
        )
    )


# =====================================================
# 5. RETRIEVAL ROUTER
# =====================================================

def retrieve_documents(
    mode,
    question,
    vector_store,
    chunks,
    bm25,
    reranker
):

    # Multi-query has its own retrieval function.
    if mode == "multi_query":

        documents = multi_query_search(
            question=question,
            vector_store=vector_store,
            k=TOP_K,
            candidate_k=12,
        )

        # Standardize return format.
        return [
            (doc, 0.0)
            for doc in documents
        ]

    # Other retrieval modes use hybrid_search.
    return hybrid_search(
        question=question,
        vector_store=vector_store,
        bm25=bm25,
        chunks=chunks,
        k=TOP_K,
        reranker=reranker,
        return_scores=True,
        retrieval_mode=mode,
    )


# =====================================================
# 6. RUN ONE RETRIEVAL EXPERIMENT
# =====================================================

def run_single_experiment(
    mode,
    vector_store,
    chunks,
    bm25,
    reranker
):

    results = []

    print("\n" + "=" * 75)
    print(f"RETRIEVAL EXPERIMENT: {mode.upper()}")
    print("=" * 75)

    for index, item in enumerate(
        EVALUATION_DATASET,
        start=1
    ):

        question = item["question"]

        relevant_sources = item["relevant_sources"]

        relevant_chunk_ids = item["relevant_chunk_ids"]

        print(
            f"\n[{mode.upper()}] "
            f"Test {index}/{len(EVALUATION_DATASET)}"
        )

        print("Question:", question)

        # Retrieve documents using the correct method.
        retrieved_docs = retrieve_documents(
            mode=mode,
            question=question,
            vector_store=vector_store,
            chunks=chunks,
            bm25=bm25,
            reranker=reranker,
        )

        retrieved_chunk_ids = []
        retrieved_sources = []
        retrieved_details = []

        for doc, score in retrieved_docs:

            source = doc.metadata.get(
                "source",
                "Unknown"
            )

            chunk_id = doc.metadata.get(
                "chunk_id",
                "Unknown"
            )

            retrieved_chunk_ids.append(chunk_id)

            retrieved_sources.append(source)

            retrieved_details.append(
                f"{source} | "
                f"Page {doc.metadata.get('page', 'Unknown')} | "
                f"Chunk {chunk_id}"
            )

        # Calculate metrics.
        metrics = calculate_metrics(
            retrieved_chunk_ids,
            relevant_chunk_ids,
            TOP_K
        )

        source_hit = calculate_source_hit(
            retrieved_sources,
            relevant_sources
        )

        print("\nExpected chunks:", relevant_chunk_ids)

        print("\nRetrieved chunks:")

        for detail in retrieved_details:
            print("  ", detail)

        print(
            f"\nPrecision@{TOP_K}: "
            f"{metrics['precision']:.2f}"
        )

        print(
            f"Recall@{TOP_K}: "
            f"{metrics['recall']:.2f}"
        )

        print(f"MRR: {metrics['mrr']:.2f}")

        print(
            "Chunk Hit:",
            "PASS" if metrics["chunk_hit"] else "FAIL"
        )

        print(
            "Source Hit:",
            "PASS" if source_hit else "FAIL"
        )

        results.append({

            "mode": mode,

            "question": question,

            "expected_answer": item["expected_answer"],

            "relevant_chunk_ids": "; ".join(
                relevant_chunk_ids
            ),

            "retrieved_chunk_ids": "; ".join(
                retrieved_chunk_ids
            ),

            "relevant_sources": "; ".join(
                relevant_sources
            ),

            "retrieved_sources": "; ".join(
                retrieved_sources
            ),

            "precision_at_4": metrics["precision"],

            "recall_at_4": metrics["recall"],

            "mrr": metrics["mrr"],

            "chunk_hit": metrics["chunk_hit"],

            "source_hit": source_hit,

        })

    return results


# =====================================================
# 7. CALCULATE EXPERIMENT SUMMARY
# =====================================================

def calculate_summary(mode, results):

    total = len(results)

    if total == 0:

        raise ValueError(
            f"No results produced for mode: {mode}"
        )

    average_precision = sum(
        row["precision_at_4"] for row in results
    ) / total

    average_recall = sum(
        row["recall_at_4"] for row in results
    ) / total

    average_mrr = sum(
        row["mrr"] for row in results
    ) / total

    chunk_hit_rate = sum(
        row["chunk_hit"] for row in results
    ) / total

    source_hit_rate = sum(
        row["source_hit"] for row in results
    ) / total

    return {

        "mode": mode,

        "total_questions": total,

        "average_precision_at_4": round(
            average_precision, 4
        ),

        "average_recall_at_4": round(
            average_recall, 4
        ),

        "mean_reciprocal_rank": round(
            average_mrr, 4
        ),

        "chunk_hit_rate": round(
            chunk_hit_rate, 4
        ),

        "source_hit_rate": round(
            source_hit_rate, 4
        ),

    }


# =====================================================
# 8. EXPORT CSV REPORTS
# =====================================================

def export_results(all_results, summaries):

    if not all_results or not summaries:
        raise ValueError("No evaluation results to export.")

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as csvfile:

        writer = csv.DictWriter(
            csvfile,
            fieldnames=all_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(all_results)

    with open(
        SUMMARY_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as csvfile:

        writer = csv.DictWriter(
            csvfile,
            fieldnames=summaries[0].keys()
        )

        writer.writeheader()
        writer.writerows(summaries)

    print("\nDetailed report:", OUTPUT_FILE)

    print("Comparison summary:", SUMMARY_FILE)


# =====================================================
# 9. MAIN EVALUATION
# =====================================================

def run_evaluation():

    vector_store, chunks, bm25 = (
        initialize_evaluation()
    )

    all_results = []

    summaries = []

    reranker = None

    for mode in RETRIEVAL_MODES:

        # Load CrossEncoder only once.
        if mode in ["rerank", "full"]:

            if reranker is None:

                print("\nLoading CrossEncoder...")

                reranker = get_reranker()

        mode_results = run_single_experiment(
            mode=mode,
            vector_store=vector_store,
            chunks=chunks,
            bm25=bm25,
            reranker=reranker,
        )

        all_results.extend(mode_results)

        summary = calculate_summary(
            mode,
            mode_results
        )

        summaries.append(summary)

    # =================================================
    # 10. PRINT COMPARISON
    # =================================================

    print("\n" + "=" * 90)
    print("FINAL RETRIEVAL COMPARISON")
    print("=" * 90)

    print(
        f"{'Mode':<15}"
        f"{'Precision@4':<15}"
        f"{'Recall@4':<13}"
        f"{'MRR':<12}"
        f"{'Chunk Hit':<13}"
        f"{'Source Hit':<13}"
    )

    print("-" * 90)

    for row in summaries:

        print(
            f"{row['mode']:<15}"
            f"{row['average_precision_at_4']:<15.2f}"
            f"{row['average_recall_at_4']:<13.2f}"
            f"{row['mean_reciprocal_rank']:<12.2f}"
            f"{row['chunk_hit_rate']:<13.2%}"
            f"{row['source_hit_rate']:<13.2%}"
        )

    # Export reports.
    export_results(
        all_results,
        summaries
    )

    print("\nEvaluation completed successfully.")


# =====================================================
# 11. ENTRY POINT
# =====================================================

if __name__ == "__main__":

    run_evaluation()
