"""BM25 search implementation for video transcript segments."""

import math
import re
from collections import Counter
from typing import Dict, List, Any


def tokenize(text: str) -> List[str]:
    """Lowercase and split text into tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def build_bm25_index(segments: List[Dict[str, Any]]) -> Dict:
    """
    Build a BM25 index from transcript segments.

    Returns a dict with:
      - idf: mapping term -> IDF value
      - tf_per_doc: list of Counter (one per segment)
      - doc_lengths: list of token counts per segment
      - avg_dl: average document length
    """
    corpus = [tokenize(seg["text"]) for seg in segments]
    N = len(corpus)
    doc_lengths = [len(doc) for doc in corpus]
    avg_dl = sum(doc_lengths) / N if N > 0 else 1.0

    # Document frequency for each term
    df: Counter = Counter()
    tf_per_doc = []
    for doc in corpus:
        tf = Counter(doc)
        tf_per_doc.append(tf)
        for term in set(doc):
            df[term] += 1

    # IDF with BM25 formula: log((N - n_i + 0.5) / (n_i + 0.5) + 1)
    idf: Dict[str, float] = {}
    for term, n_i in df.items():
        idf[term] = math.log((N - n_i + 0.5) / (n_i + 0.5) + 1)

    return {
        "idf": idf,
        "tf_per_doc": tf_per_doc,
        "doc_lengths": doc_lengths,
        "avg_dl": avg_dl,
    }


def search_bm25(
    query: str,
    segments: List[Dict[str, Any]],
    bm25_data: Dict,
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
) -> List[Dict[str, Any]]:
    """
    Score every segment against `query` using BM25 and return the top-k results.

    Each result dict contains the original segment fields plus:
      - score (float): BM25 relevance score
      - bm25_breakdown (list): per-term scoring breakdown for inspection
    """
    idf = bm25_data["idf"]
    tf_per_doc = bm25_data["tf_per_doc"]
    doc_lengths = bm25_data["doc_lengths"]
    avg_dl = bm25_data["avg_dl"]

    query_terms = tokenize(query)
    scores = []

    for idx, (seg, tf, dl) in enumerate(zip(segments, tf_per_doc, doc_lengths)):
        score = 0.0
        breakdown = []
        for term in query_terms:
            if term not in idf:
                continue
            idf_val = idf[term]
            tf_val = tf.get(term, 0)
            numerator = tf_val * (k1 + 1)
            denominator = tf_val + k1 * (1 - b + b * dl / avg_dl)
            weight = idf_val * (numerator / denominator) if denominator else 0.0
            score += weight
            breakdown.append(
                {
                    "term": term,
                    "tf": tf_val,
                    "n_i": sum(1 for t in tf_per_doc if term in t),
                    "dl": dl,
                    "avdl": avg_dl,
                    "weight": weight,
                }
            )
        scores.append((score, idx, breakdown))

    scores.sort(key=lambda x: x[0], reverse=True)
    results = []
    for score, idx, breakdown in scores[:top_k]:
        result = dict(segments[idx])
        result["score"] = score
        result["bm25_breakdown"] = breakdown
        results.append(result)

    return results
