import json
import math

from retrieve import EarningsRetriever
from golden_dataset import cases


def metrics_at_k(retrieved_ids, relevant_ids, k):
    relevant_ids = set(relevant_ids)
    if k < 1 or not relevant_ids:
        raise ValueError("k must be >= 1")
    hits = len(set(retrieved_ids[:k]) & relevant_ids)
    precision = hits / k
    recall = hits / len(relevant_ids)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    dcg = sum(
        1 / math.log2(rank + 2) for rank, chunk_id in \
        enumerate(retrieved_ids[:k]) if chunk_id in relevant_ids
    )
    ideal_dcg = sum(
        1 / math.log2(rank + 2) for rank in \
        range(min(len(relevant_ids), k))
    )
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "nDCG": round(dcg / ideal_dcg, 4) if ideal_dcg else 0.0,
        "f1": round(f1, 4),
        "hits": hits
    }


def cosine_similarity(left, right):
    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    denominator = left_norm * right_norm
    return dot_product / denominator if denominator else 0.0

# Select a diverse top-k ranking from retrieved candidates.
# def mmr_rerank(query, results, embeddings, k, lambda_mult=0.7):
#   if k < 1:
#       raise ValueError("k must be >= 1")
#   if not 0 <= lambda_mult <= 1:
#       raise ValueError("lambda_mult must be between 0 and 1")
#   if not results:
#       return []
#   query_vector = embeddings.embed_query(query)
#   doc_vectors = embeddings.embed_documents([item["text"] for item in results])
#   query_similarities = [
#       cosine_similarity(query_vector, vector) for vector in doc_vectors
#   ]
#   selected = []
#   remaining = list(range(len(results)))
#   while remaining and len(selected) < k:
#       def mmr_score(candidate):
#           diversity_penalty = max(
#               (cosine_similarity(doc_vectors[candidate], doc_vectors[index])
#               for index in selected), default=0.0,
#           )
#           return (
#               lambda_mult * query_similarities[candidate] - (1 - lambda_mult) * diversity_penalty,
#           )
#       best = max(remaining, key=mmr_score)
#       selected.append(best)
#       remaining.remove(best)
#   return [results[index] for index in selected]



k = 5
retriever = EarningsRetriever()
scores = []

case_results = []
for idx, case in enumerate(cases):
    results = retriever.retrieve(case["query"], top_k=k, symbol=case["symbol"])
    retrieved_ids = [str(result["uid"]) for result in results]
    metrics = metrics_at_k(retrieved_ids, case["relevant_chunks"], k)
    case_record = {
        "case_id": idx,
        "query": case["query"],
        "relevant_chunks": case["relevant_chunks"],
        "retrieved_chunks": retrieved_ids,
        "metrics": metrics,
    }
    case_results.append(case_record)
# # aggregate
num_cases = len(case_results)
aggregate_metrics = {
    f"precision@{k}": round(sum(c["metrics"]["precision"] for c in case_results) / num_cases, 4),
    f"recall@{k}": round(sum(c["metrics"]["recall"] for c in case_results) / num_cases, 4),
    f"f1@{k}": round(sum(c["metrics"]["f1"] for c in case_results) / num_cases, 4),
    f"nDCG@{k}": round(sum(c["metrics"]["nDCG"] for c in case_results) / num_cases, 4),
}

precision_k = f"  Precision@{k}: {aggregate_metrics[f'precision@{k}']:.3f}"
recall_k = f"  Recall@{k}:    {aggregate_metrics[f'recall@{k}']:.3f}"
f1_k = f"  f1@{k}:        {aggregate_metrics[f'f1@{k}']:.3f}"
ndcg_k = f"  nDCG@{k}:      {aggregate_metrics[f'nDCG@{k}']:.3f}"


print("-" * 50)
print("------- AGGREGATE METRICS: ----------------")
print(f"Total cases: {num_cases}")
print(precision_k)
print(recall_k)
print(f1_k)
print(ndcg_k)
print("-" * 50)

# Structure final payload and write to JSON
output_data ={
    "k": k,
    "total_cases": num_cases,
    "aggregate_metrics": [precision_k, recall_k, f1_k, ndcg_k],
    "cases": case_results,

}


output_file = "data/non_llm_eval_results.json"
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(output_data, f, indent=4)

print(f"Results successfully saved to {output_file}")
