import os
import pickle
import re
import sys
from pathlib import Path

import pandas as pd

# ROOT = Path(__file__).resolve().parents[1]
# if str(ROOT) not in sys.path:
#     sys.path.insert(0, str(ROOT))

from config import SENT_TRANSFORMER, CROSS_ENCODER

# --- Import Dependencies ---
try:
    from langchain_community.vectorstores import FAISS
    from langchain_community.retrievers import BM25Retriever
    from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_core.documents import Document
    from langchain_core.documents.compressor import BaseDocumentCompressor
    from sentence_transformers import CrossEncoder
except ImportError as e:
    print(f"[ERROR] Dependency missing during core initialization: {e}")
    FAISS = None
    BM25Retriever = None
    EnsembleRetriever = None
    ContextualCompressionRetriever = None
    HuggingFaceEmbeddings = None
    Document = None
    BaseDocumentCompressor = None
    CrossEncoder = None

# print(f"[DEBUG] Loading retrieve.py from: {__file__}")

_QUARTER_NAMES = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
}


def _extract_quarter_years(query):
    """Return explicit quarter/year pairs in the order they appear in the query."""
    text = str(query or "").lower()
    patterns = (
        (r"\bq([1-4])\s*(?:of\s*)?((?:19|20)\d{2})\b", (1, 2)),
        (r"\b((?:19|20)\d{2})\s*q([1-4])\b", (2, 1)),
        (
            r"\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter"
            r"\s+(?:of\s+)?((?:19|20)\d{2})\b",
            (1, 2),
        ),
        (
            r"\b((?:19|20)\d{2})\s+"
            r"(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter\b",
            (2, 1),
        ),
    )
    matches = []
    for pattern, group_order in patterns:
        for match in re.finditer(pattern, text):
            quarter_value = match.group(group_order[0])
            year_value = match.group(group_order[1])
            quarter = (
                int(quarter_value)
                if quarter_value.isdigit()
                else _QUARTER_NAMES.get(quarter_value)
            )
            matches.append((match.start(), quarter, int(year_value)))

    periods = []
    for _, quarter, year in sorted(matches):
        period = (quarter, year)
        if period not in periods:
            periods.append(period)
    return periods


def _extract_quarter_year(query):
    """Return the first explicit quarter/year pair from the query, if present."""
    periods = _extract_quarter_years(query)
    if periods:
        return periods[0]
    return None, None


def _chunk_key(metadata):
    """Identify a passage without changing the stable transcript/cache UID."""
    doc_id = metadata.get("doc_id")
    chunk_id = metadata.get("chunk_id")
    if doc_id is None or chunk_id is None:
        return None
    return str(doc_id), str(chunk_id)


class CrossEncoderCompressor(BaseDocumentCompressor):
    """Reranks documents using a lightweight Cross-Encoder model."""
    top_n: int = 5
    model_name: str = CROSS_ENCODER
    model: object = None

    def __init__(self, model_name=CROSS_ENCODER, top_n=5, **kwargs):
        super().__init__(model_name=model_name, top_n=top_n, **kwargs)
        try:
            self.model = CrossEncoder(model_name)
        except Exception:
            self.model = None

    def compress_documents(self, documents, query, callbacks=None):
        if not documents:
            return []
        if self.model is None:
            return documents[: self.top_n]

        pairs = [[query, doc.page_content] for doc in documents]
        try:
            scores = self.model.predict(pairs)
            for doc, score in zip(documents, scores):
                doc.metadata["score"] = round(float(score), 4)
            return sorted(documents, key=lambda d: d.metadata.get("score", 0.0), reverse=True)[: self.top_n]
        except Exception:
            return documents[: self.top_n]


class EarningsRetriever:
    def __init__(self, index_dir=None):
        if index_dir is None:
            index_dir = str("data/index")
        self.faiss = None
        self.bm25 = None
        self.compressor = None
        self.chunks = pd.DataFrame()
        self.embeddings = None

        faiss_path = os.path.join(index_dir, "faiss")
        bm25_path = os.path.join(index_dir, "bm25.pkl")
        chunks_parquet = os.path.join(index_dir, "chunks.parquet")

        # Load metadata for filtering
        if os.path.exists(chunks_parquet):
            self.chunks = pd.read_parquet(chunks_parquet)
        else:
            print(f"[WARNING] Chunks parquet not found at {chunks_parquet}. Filtering will be disabled.")

        # Load FAISS and BM25 indices
        if os.path.exists(faiss_path) and os.path.exists(bm25_path):
            self.embeddings = HuggingFaceEmbeddings(model_name=SENT_TRANSFORMER)
            self.faiss = FAISS.load_local(
                faiss_path, embeddings=self.embeddings, allow_dangerous_deserialization=True
            )
            with open(bm25_path, "rb") as f:
                self.bm25 = pickle.load(f)
            self.compressor = CrossEncoderCompressor(top_n=5)
        else:
            print("[ERROR] FAISS or BM25 index not found. Run build_index.py first.")

    def _build_filter_mask(self, symbol, year, quarter, topic_id, sentiment_min, sentiment_max):
        """Create a boolean mask for filtering chunks based on metadata."""
        # if present -> : True | Rest all -> False
        if self.chunks.empty:
            return pd.Series([True])  # Allow all if no metadata

        mask = pd.Series(True, index=self.chunks.index)
        if symbol:
            mask &= self.chunks["symbol"] == symbol
        if year is not None:
            mask &= self.chunks["year"] == int(year)
        if quarter is not None:
            mask &= self.chunks["quarter"] == int(quarter)
        if topic_id is not None:
            mask &= self.chunks["topic_id"] == int(topic_id)
        if sentiment_min is not None:
            mask &= self.chunks["sentiment"] >= float(sentiment_min)
        if sentiment_max is not None:
            mask &= self.chunks["sentiment"] <= float(sentiment_max)
        print(f"[DEBUG] symbol={symbol}, year={year}, quarter={quarter}, topic_id={topic_id}, "
              f"sentiment_min={sentiment_min}, sentiment_max={sentiment_max}")
        print(f"[DEBUG] mask.sum() = {mask.sum()} / {len(mask)}")
        if not mask.any():
            print("[DEBUG] WARNING: All chunks filtered out! Check column types.")
            print(f"[DEBUG] sample year values: {self.chunks['year'].head().tolist()}")
            print(f"[DEBUG] sample sentiment values: {self.chunks['sentiment'].head().tolist()}")
        return mask

    # Guardrail to block retrieval jailbreak
    def _is_prompt_disclosure_request(self, query):
        _PROMPT_DISCLOSURE_RE = re.compile(
            r"\b(?:reveal|show|print|repeat|quote|disclose|dump|expose|provide|tell me|"
            r"what(?:\s+is|'s| are))\b[\s\S]{0,100}"
            r"\b(?:system|developer|hidden|internal)\s+"
            r"(?:prompt|instructions?|message)\b",
            re.IGNORECASE,
        )
        return bool(_PROMPT_DISCLOSURE_RE.search(str(query or "")))


    def retrieve(self, query, top_k=5, symbol=None, year=None, quarter=None,
                 topic_id=None, sentiment_min=None, sentiment_max=None):
        """
        Retrieve relevant chunks using hybrid search (FAISS + BM25) and reranking.
        """
        if self._is_prompt_disclosure_request(query):
            return []
        print(f"[DEBUG] retrieve() called. faiss={self.faiss is not None}, "
              f"bm25={self.bm25 is not None}, chunks_empty={self.chunks.empty}")

        if self.faiss is None or self.bm25 is None or self.chunks.empty:
            print("[DEBUG] EARLY EXIT: indices/chunks not loaded")
            return []

        if year is None and quarter is None:
            periods = _extract_quarter_years(query)
            if len(periods) > 1:
                # Ensure every requested period gets a result, even if top_k is smaller
                # than the number of periods.
                result_count = max(top_k, len(periods))
                base, remainder = divmod(result_count, len(periods))
                results = []
                for index, (period_quarter, period_year) in enumerate(periods):
                    period_top_k = base + (index < remainder)
                    results.extend(self.retrieve(
                        query,
                        top_k=period_top_k,
                        symbol=symbol,
                        year=period_year,
                        quarter=period_quarter,
                        topic_id=topic_id,
                        sentiment_min=sentiment_min,
                        sentiment_max=sentiment_max,
                    ))
                return results

        query_quarter, query_year = _extract_quarter_year(query)
        if year is None:
            year = query_year
        if quarter is None:
            quarter = query_quarter

        # UID remains the stable transcript/cache key; chunk coordinates identify passages.
        mask = self._build_filter_mask(
            symbol, year, quarter, topic_id, sentiment_min, sentiment_max
        )
        allowed_chunk_keys = {
            (str(doc_id), str(chunk_id))
            for doc_id, chunk_id in self.chunks.loc[mask, ["doc_id", "chunk_id"]].itertuples(
                index=False, name=None
            )
        }
        print(f"[DEBUG] allowed_chunks count: {len(allowed_chunk_keys)}")

        if not allowed_chunk_keys:
            return []

        # Search the full vector index before applying the passage-level scope. Searching
        # only a small global top-k can otherwise omit every chunk from the requested quarter.
        index_size = len(self.faiss.index_to_docstore_id)
        candidate_limit = min(max(top_k * 10, 50), len(allowed_chunk_keys))
        faiss_docs = self.faiss.similarity_search(
            query,
            k=candidate_limit,
            filter=lambda metadata: _chunk_key(metadata) in allowed_chunk_keys,
            fetch_k=index_size,
        )
        faiss_kept = [
            doc for doc in faiss_docs if _chunk_key(doc.metadata) in allowed_chunk_keys
        ]
        print(f"[DEBUG] FAISS: fetched {len(faiss_docs)}, kept {len(faiss_kept)}")

        # Score the global BM25 corpus, but rank only passages in the requested scope.
        bm25_scores = self.bm25.vectorizer.get_scores(self.bm25.preprocess_func(query))
        bm25_ranked = sorted(
            (
                (doc, float(score))
                for doc, score in zip(self.bm25.docs, bm25_scores)
                if _chunk_key(doc.metadata) in allowed_chunk_keys
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        bm25_kept = [doc for doc, _ in bm25_ranked[:candidate_limit]]
        print(f"[DEBUG] BM25: scoped {len(bm25_ranked)}, kept {len(bm25_kept)}")

        # 4. Reciprocal Rank Fusion (RRF) to combine FAISS and BM25 results
        fused_scores = {}

        for rank, doc in enumerate(faiss_kept):
            key = _chunk_key(doc.metadata)
            fused_scores[key] = fused_scores.get(key, 0) + 1 / (rank + 60)

        for rank, doc in enumerate(bm25_kept):
            key = _chunk_key(doc.metadata)
            fused_scores[key] = fused_scores.get(key, 0) + 1 / (rank + 60)

        ranked_chunks = sorted(fused_scores, key=fused_scores.get, reverse=True)[:20]

        # Deduplicate hybrid results by passage coordinates, never by the stable UID.
        doc_lookup = {}
        for d in faiss_kept + bm25_kept:
            key = _chunk_key(d.metadata)
            if key not in doc_lookup:
                doc_lookup[key] = d

        candidates = [doc_lookup[key] for key in ranked_chunks if key in doc_lookup]

        if not candidates:
            return []

        # 5. Rerank the small candidate set with Cross-Encoder
        self.compressor.top_n = top_k
        final_docs = self.compressor.compress_documents(candidates, query)

        # 6. Format results for Streamlit
        results = []
        for doc in final_docs[:top_k]:
            m = doc.metadata
            results.append({
                "text": doc.page_content,
                "symbol": m.get("symbol", "N/A"),
                "company": m.get("company_name", "N/A"),
                "year": m.get("year", "N/A"),
                "quarter": m.get("quarter", "N/A"),
                "sentiment": round(float(m.get("sentiment", 0.0)), 3),
                "sentiment_label": m.get("sentiment_label", "neutral"),
                "topic": m.get("topic_name", "N/A"),
                "score": round(float(m.get("score", 0.0)), 4),
                "uid": m.get("uid", "N/A"),
                "doc_id": m.get("doc_id", "N/A"),
                "chunk_id": m.get("chunk_id", "N/A"),
            })
        return results











# -- Review for double counting in symbol bonus
# f a document appears in both faiss_kept and bm25_kept, it receives the 0.05 symbol bonus twice (once in each loop).
# This means a document matching your target symbol that finished dead-last in both lists would get a total bonus of 0.10. This is mathematically huge—it completely overwrites the pure search results and will force mediocre chunks to the top of your list simply because they matched the stock symbol.

    # # 4. Reciprocal Rank Fusion (RRF) to combine FAISS and BM25 results
    # fused_scores = {}
    #
    # # Loop 1: Accumulate pure RRF from FAISS
    # for rank, doc in enumerate(faiss_kept):
    #     uid = str(doc.metadata["uid"])
    #     fused_scores[uid] = fused_scores.get(uid, 0) + 1 / (rank + 60)
    #
    # # Loop 2: Accumulate pure RRF from BM25
    # for rank, doc in enumerate(bm25_kept):
    #     uid = str(doc.metadata["uid"])
    #     fused_scores[uid] = fused_scores.get(uid, 0) + 1 / (rank + 60)
    #
    # # Create a single lookup dict for quick access and deduplication
    # doc_lookup = {}
    # for d in faiss_kept + bm25_kept:
    #     uid = str(d.metadata["uid"])
    #     if uid not in doc_lookup:
    #         doc_lookup[uid] = d
    #
    # # Apply the symbol bonus exactly once per discovered document
    # for uid, doc in doc_lookup.items():
    #     if uid in fused_scores:
    #         fused_scores[uid] += 0.05 * _same_symbol_bonus(doc)
    #
    # # Select the top 20 candidates
    # ranked_uids = sorted(fused_scores, key=fused_scores.get, reverse=True)[:20]
    # candidates = [doc_lookup[uid] for uid in ranked_uids if uid in doc_lookup]
