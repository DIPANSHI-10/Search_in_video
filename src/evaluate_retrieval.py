"""
evaluate_retrieval.py
---------------------
Extended offline evaluation script: compares multiple embeddings (SBERT, E5, BGE, BERT-CLS, GTE)
across different retrieval algorithms (Flat, HNSW, MMR, Hybrid RRF), plus BM25, TF-IDF, 
and Topic Modeling (LDA, NMF).

Usage:
    python src/evaluate_retrieval.py ground_truth_combined.csv
"""

import argparse
import csv
import os
import sys
import json
import time
from typing import List, Dict, Any, Optional

import numpy as np
import faiss

from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Topic modeling imports are grouped with sklearn

# Adjust path so we can import sibling modules when run from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bm25_search import build_bm25_index, search_bm25
from main import rechunk_segments

# Dependency checks
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("Run: pip install sentence-transformers")
    sys.exit(1)

try:
    import torch
    from transformers import AutoTokenizer, AutoModel
except ImportError:
    print("Run: pip install transformers torch")
    sys.exit(1)

try:
    import whisper
except ImportError:
    print("Run: pip install openai-whisper")
    sys.exit(1)

try:
    import ffmpeg
except ImportError:
    pass


# Constants
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)
AUDIO_FILENAME = "eval_audio.wav"
TOP_K = 5
TOLERANCE_SEC = 30  # evaluation hit tolerance

def resolve_video_path(video_path_from_csv, ground_truth_csv_path):
    candidates = [
        video_path_from_csv,
        os.path.join(os.path.dirname(os.path.abspath(ground_truth_csv_path)), video_path_from_csv),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', video_path_from_csv),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), video_path_from_csv),
    ]
    for c in candidates:
        if os.path.exists(os.path.normpath(c)):
            return os.path.normpath(c)
    return None

def extract_audio(video_path: str, audio_path: str) -> None:
    import subprocess
    os.makedirs(os.path.dirname(audio_path) or ".", exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        audio_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")

def transcribe_video(video_path: str, whisper_model_size: str = "small") -> List[Dict[str, Any]]:
    audio_path = os.path.join(OUTPUT_DIR, AUDIO_FILENAME)
    extract_audio(video_path, audio_path)
    model = whisper.load_model(whisper_model_size)
    result = model.transcribe(audio_path, word_timestamps=True)
    return rechunk_segments(result.get("segments", []))


# Metrics
def is_hit(result_start: float, ground_truth_start: float, tolerance: float = TOLERANCE_SEC) -> bool:
    return abs(result_start - ground_truth_start) <= tolerance

def calculate_metrics(results: List[Dict[str, Any]], gt_start: float, method_name: str = "", query_text: str = ""):
    if not results and method_name:
        print(f"    [WARNING] {method_name} returned EMPTY results for query '{query_text}'")
    hits = [is_hit(float(r["start"]), gt_start) for r in results]
    p1 = 1.0 if len(hits) > 0 and hits[0] else 0.0
    p3 = sum(hits[:3]) / 3.0 if len(hits) >= 3 else (sum(hits) / len(hits) if hits else 0.0)
    p5 = sum(hits[:5]) / 5.0 if len(hits) >= 5 else (sum(hits) / len(hits) if hits else 0.0)
    
    mrr = 0.0
    for i, h in enumerate(hits):
        if h:
            mrr = 1.0 / (i + 1)
            break
            
    num_hits = 0
    ap_sum = 0.0
    for i, h in enumerate(hits):
        if h:
            num_hits += 1
            ap_sum += num_hits / (i + 1)
    ap = ap_sum / num_hits if num_hits > 0 else 0.0
    
    return p1, p3, p5, mrr, ap

def load_ground_truth(csv_path: str) -> List[Dict[str, Any]]:
    rows = []
    try:
        f = open(csv_path, newline="", encoding="utf-8")
        reader = csv.DictReader(f)
        data = list(reader)
        f.close()
    except UnicodeDecodeError:
        f = open(csv_path, newline="", encoding="cp1252")
        reader = csv.DictReader(f)
        data = list(reader)
        f.close()

    for row in data:
        video_name = row.get("video_name") or row.get("video_id") or ""
        query = row.get("query") or row.get("query_text") or ""
        gt_start_str = row.get("ground_truth_start") or row.get("ground_truth_timestamp_seconds") or "0"
        
        rows.append({
            "video_name": video_name.strip(),
            "video_path": row.get("video_path", "").strip(),
            "query_id": row.get("query_id", "").strip(),
            "query": query.strip(),
            "ground_truth_start": float(gt_start_str),
        })
    return rows

# Embedding loading logic
def encode_all_segments(segments, model, prefix=""):
    texts = [prefix + seg["text"] for seg in segments]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.array(embeddings, dtype=np.float32)

def encode_all_segments_bert_cls(segments, tokenizer, model):
    texts = [seg["text"] for seg in segments]
    embeddings = []
    for text in texts:
        emb = bert_cls_encode(text, tokenizer, model)
        embeddings.append(emb)
    return np.array(embeddings, dtype=np.float32)

def bert_cls_encode(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    norm = np.linalg.norm(cls_embedding)
    return cls_embedding / norm if norm > 0 else cls_embedding

# Caching logic
def _cache_path(video_path: str) -> str:
    base = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(OUTPUT_DIR, f"eval_cache_segments_{base}.json")

def load_cache(video_path: str) -> Optional[Dict]:
    path = _cache_path(video_path)
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
            if data.get("mtime") == os.path.getmtime(video_path):
                return data
    return None

def save_cache(video_path: str, segments: List[Dict]) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = _cache_path(video_path)
    data = {
        "mtime": os.path.getmtime(video_path),
        "segments": segments,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)

# ---------------------------------------------------------------------------
# Retrieval Algorithms
# ---------------------------------------------------------------------------

def retrieve_flat(query_emb, segment_embeddings, segments, top_k=5):
    d = segment_embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(segment_embeddings)
    scores, I = index.search(query_emb.reshape(1, -1), top_k)
    return [{"start": segments[i]["start"], "text": segments[i]["text"], "score": float(scores[0][j])} for j, i in enumerate(I[0]) if i != -1]

def retrieve_hnsw(query_emb, segment_embeddings, segments, top_k=5):
    d = segment_embeddings.shape[1]
    index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
    index.add(segment_embeddings)
    scores, I = index.search(query_emb.reshape(1, -1), top_k)
    return [{"start": segments[i]["start"], "text": segments[i]["text"], "score": float(scores[0][j])} for j, i in enumerate(I[0]) if i != -1]

def retrieve_mmr(query_emb, segment_embeddings, segments, top_k=5, lambda_mult=0.5):
    d = segment_embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(segment_embeddings)
    pool_size = min(20, len(segments))
    scores, I = index.search(query_emb.reshape(1, -1), pool_size)
    
    candidates = I[0].tolist()
    candidate_scores = scores[0].tolist()
    
    if not candidates or candidates[0] == -1:
        return []
        
    selected = []
    unselected = list(range(len(candidates)))
    
    best_idx = 0
    selected.append(candidates[best_idx])
    unselected.remove(best_idx)
    
    while len(selected) < top_k and unselected:
        best_score = -float('inf')
        best_item_idx = -1
        
        for idx in unselected:
            sim_to_query = candidate_scores[idx]
            
            c_emb = segment_embeddings[candidates[idx]]
            max_sim_to_selected = max([np.dot(c_emb, segment_embeddings[sel]) for sel in selected])
            
            mmr_score = lambda_mult * sim_to_query - (1 - lambda_mult) * max_sim_to_selected
            if mmr_score > best_score:
                best_score = mmr_score
                best_item_idx = idx
                
        selected.append(candidates[best_item_idx])
        unselected.remove(best_item_idx)
        
    return [{"start": segments[i]["start"], "text": segments[i]["text"], "score": 1.0/(j+1)} for j, i in enumerate(selected)]

def retrieve_hybrid_rrf(query_emb, segment_embeddings, segments, bm25_results, top_k=5, rrf_k=60):
    d = segment_embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(segment_embeddings)
    scores, I = index.search(query_emb.reshape(1, -1), len(segments))
    dense_ranks = {idx: rank for rank, idx in enumerate(I[0]) if idx != -1}
    
    # ensure bm25 mapping to indices
    segment_starts = [s["start"] for s in segments]
    bm25_ranks = {}
    for rank, res in enumerate(bm25_results):
        try:
            idx = segment_starts.index(res["start"])
            bm25_ranks[idx] = rank
        except ValueError:
            pass
    
    hybrid_scores = []
    for i in range(len(segments)):
        dense_rank = dense_ranks.get(i, len(segments))
        sparse_rank = bm25_ranks.get(i, len(segments))
        score = (1.0 / (rrf_k + dense_rank + 1)) + (1.0 / (rrf_k + sparse_rank + 1))
        hybrid_scores.append((score, i))
        
    hybrid_scores.sort(key=lambda x: x[0], reverse=True)
    return [{"start": segments[i]["start"], "text": segments[i]["text"], "score": float(score)} for score, i in hybrid_scores[:top_k]]


# ---------------------------------------------------------------------------
# Standalone Baseline Retrievers
# ---------------------------------------------------------------------------

class TfidfRetriever:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.doc_tfidf = None
        self.is_trained = False
        
    def fit(self, segments):
        if not segments:
            return
        texts = [seg["text"] for seg in segments]
        self.doc_tfidf = self.vectorizer.fit_transform(texts)
        self.is_trained = True
        
    def search(self, query, segments, top_k=5):
        if not self.is_trained:
            return []
        q_tfidf = self.vectorizer.transform([query])
        scores = cosine_similarity(q_tfidf, self.doc_tfidf)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [{"start": segments[i]["start"], "text": segments[i]["text"], "score": float(scores[i])} for i in top_indices]


class NmfRetriever:
    def __init__(self, n_components=10):
        self.vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
        self.nmf = NMF(n_components=n_components, random_state=42, max_iter=500)
        self.doc_topics = None
        self.is_trained = False
        
    def fit(self, segments):
        if not segments:
            return
        texts = [seg["text"] if len(seg["text"].split()) >= 3 else "" for seg in segments]
        tfidf = self.vectorizer.fit_transform(texts)
        self.doc_topics = self.nmf.fit_transform(tfidf)
        self.is_trained = True
        
    def search(self, query, segments, top_k=5):
        if not self.is_trained:
            print("  [WARNING] NmfRetriever search called but not trained.")
            return []
        q_tfidf = self.vectorizer.transform([query])
        q_topic = self.nmf.transform(q_tfidf)
        
        norm_q = np.linalg.norm(q_topic, axis=1, keepdims=True)
        norm_d = np.linalg.norm(self.doc_topics, axis=1, keepdims=True)
        q_topic_norm = np.divide(q_topic, norm_q, out=np.zeros_like(q_topic), where=norm_q!=0)
        doc_topics_norm = np.divide(self.doc_topics, norm_d, out=np.zeros_like(self.doc_topics), where=norm_d!=0)
        
        scores = np.dot(q_topic_norm, doc_topics_norm.T)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]
        res = [{"start": segments[i]["start"], "text": segments[i]["text"], "score": float(scores[i])} for i in top_indices if i < len(segments)]
        return res


class LdaRetriever:
    def __init__(self, n_components=10):
        self.vectorizer = CountVectorizer(stop_words='english', lowercase=True)
        self.lda = LatentDirichletAllocation(
            n_components=n_components, 
            random_state=42, 
            max_iter=100, 
            learning_decay=0.7,
            evaluate_every=-1
        )
        self.doc_topics = None
        self.is_trained = False
        
    def fit(self, segments):
        if not segments:
            return
        texts = [seg["text"] if len(seg["text"].split()) >= 3 else "" for seg in segments]
        counts = self.vectorizer.fit_transform(texts)
        self.doc_topics = self.lda.fit_transform(counts)
        self.is_trained = True
        
    def search(self, query, segments, top_k=5):
        if not self.is_trained:
            print("  [WARNING] LdaRetriever search called but not trained.")
            return []
        q_counts = self.vectorizer.transform([query])
        q_topic = self.lda.transform(q_counts)
        
        norm_q = np.linalg.norm(q_topic, axis=1, keepdims=True)
        norm_d = np.linalg.norm(self.doc_topics, axis=1, keepdims=True)
        q_topic_norm = np.divide(q_topic, norm_q, out=np.zeros_like(q_topic), where=norm_q!=0)
        doc_topics_norm = np.divide(self.doc_topics, norm_d, out=np.zeros_like(self.doc_topics), where=norm_d!=0)
        
        scores = np.dot(q_topic_norm, doc_topics_norm.T)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]
        res = [{"start": segments[i]["start"], "text": segments[i]["text"], "score": float(scores[i])} for i in top_indices if i < len(segments)]
        return res





# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def evaluate(ground_truth_csv: str, whisper_size: str = "small", no_cache: bool = False) -> None:
    print("Loading models...")
    sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
    e5_model = SentenceTransformer("intfloat/e5-small-v2")
    bge_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    bert_model = AutoModel.from_pretrained("bert-base-uncased")
    bert_model.eval()
    gte_model = SentenceTransformer("thenlper/gte-small")

    embeddings_dict = {
        "SBERT": sbert_model,
        "E5": e5_model,
        "BGE": bge_model,
        "BERT-CLS": (bert_tokenizer, bert_model),
        "GTE": gte_model
    }

    algorithms = ["Flat", "HNSW", "MMR", "Hybrid"]

    rows = load_ground_truth(ground_truth_csv)
    if not rows:
        print("No ground-truth rows found.")
        return

    by_video: Dict[str, List[Dict]] = {}
    for row in rows:
        by_video.setdefault(row["video_path"], []).append(row)

    baselines = ["BM25", "TF-IDF", "TopicModel-LDA", "TopicModel-NMF-5", "TopicModel-NMF-10", "TopicModel-NMF-15", "TopicModel-NMF-20"]
    all_methods = baselines + [f"{emb}+{algo}" for emb in embeddings_dict.keys() for algo in algorithms]
    
    pooled_metrics = {m: [] for m in all_methods}
    
    total_videos = len(by_video)
    print(f"\nDetected {total_videos} videos in the dataset.")

    for video_path_from_csv, queries in by_video.items():
        video_name = queries[0]["video_name"]
        print(f"Processing video {video_name} ({len(queries)} queries)...")

        video_path = resolve_video_path(video_path_from_csv, ground_truth_csv)
        if video_path is None:
            print(f"  [ERROR] Video file not found: {video_path_from_csv}")
            continue

        cache = load_cache(video_path) if not no_cache else None
        if cache:
            segments = cache["segments"]
        else:
            try:
                segments = transcribe_video(video_path, whisper_size)
            except Exception as exc:
                print(f"  [ERROR] Transcription failed: {exc}")
                continue
            save_cache(video_path, segments)

        # Build / Fit Baselines
        bm25_data = build_bm25_index(segments)
        
        n_topics = max(5, min(20, len(segments) // 15))
        print(f"    [Topic Models] Dynamically set num_topics = {n_topics} based on {len(segments)} chunks.")
        
        tfidf_retriever = TfidfRetriever()
        tfidf_retriever.fit(segments)
        
        nmf_retrievers = {}
        for t in [5, 10, 15, 20]:
            r = NmfRetriever(n_components=min(t, max(1, len(segments))))
            r.fit(segments)
            nmf_retrievers[f"TopicModel-NMF-{t}"] = r
        
        lda_retriever = LdaRetriever(n_components=n_topics)
        lda_retriever.fit(segments)

        print("  Generating embeddings for segments...")
        video_emb_cache = {}
        video_emb_cache["SBERT"] = encode_all_segments(segments, sbert_model, prefix="")
        video_emb_cache["E5"] = encode_all_segments(segments, e5_model, prefix="passage: ")
        video_emb_cache["BGE"] = encode_all_segments(segments, bge_model, prefix="")
        video_emb_cache["BERT-CLS"] = encode_all_segments_bert_cls(segments, bert_tokenizer, bert_model)
        video_emb_cache["GTE"] = encode_all_segments(segments, gte_model, prefix="")

        for q in queries:
            query_text = q["query"]
            gt_start = q["ground_truth_start"]

            # BM25
            t0 = time.time()
            bm25_results = search_bm25(query_text, segments, bm25_data, top_k=TOP_K)
            t_bm25 = time.time() - t0
            pooled_metrics["BM25"].append(calculate_metrics(bm25_results, gt_start, "BM25", query_text) + (t_bm25,))
            
            # TF-IDF
            t0 = time.time()
            tfidf_results = tfidf_retriever.search(query_text, segments, top_k=TOP_K)
            t_tfidf = time.time() - t0
            pooled_metrics["TF-IDF"].append(calculate_metrics(tfidf_results, gt_start, "TF-IDF", query_text) + (t_tfidf,))
            
            # LDA
            t0 = time.time()
            lda_results = lda_retriever.search(query_text, segments, top_k=TOP_K)
            t_lda = time.time() - t0
            lda_metrics = calculate_metrics(lda_results, gt_start, "LDA", query_text)
            if all(m == 0.0 for m in lda_metrics[:5]):
                print(f"    [WARNING] LDA returned exact 0.0 for all metrics on query '{query_text}'")
            if q == queries[0]:
                q_counts = lda_retriever.vectorizer.transform([query_text])
                q_topic = lda_retriever.lda.transform(q_counts)
                print(f"    [LDA Sample] Query: '{query_text}' -> Topic Dist: {q_topic[0][:5]}...")
            pooled_metrics["TopicModel-LDA"].append(lda_metrics + (t_lda,))
            
            # NMF Sweeps
            for nmf_name, r in nmf_retrievers.items():
                t0 = time.time()
                nmf_results = r.search(query_text, segments, top_k=TOP_K)
                t_nmf = time.time() - t0
                nmf_metrics = calculate_metrics(nmf_results, gt_start, nmf_name, query_text)
                pooled_metrics[nmf_name].append(nmf_metrics + (t_nmf,))

            for emb_name, emb_model in embeddings_dict.items():
                if emb_name == "BGE" and q == queries[0] and video_path_from_csv == list(by_video.keys())[0]:
                    print(f"    [BGE Info] Embedding Dimension: {video_emb_cache['BGE'].shape[1]}")
                    q_prefix_test = "Represent this sentence for searching relevant passages: "
                    q_emb_test = emb_model.encode(q_prefix_test + query_text, normalize_embeddings=True)
                    sample_score = np.dot(q_emb_test, video_emb_cache['BGE'][0])
                    print(f"    [BGE Info] Sample similarity score (Query 0 vs Segment 0): {sample_score:.5f}")

                if emb_name == "E5":
                    q_prefix = "query: "
                elif emb_name == "BGE":
                    q_prefix = "Represent this sentence for searching relevant passages: "
                else:
                    q_prefix = ""
                
                if emb_name == "BERT-CLS":
                    q_emb = bert_cls_encode(query_text, emb_model[0], emb_model[1])
                else:
                    q_emb = emb_model.encode(q_prefix + query_text, normalize_embeddings=True)

                doc_embs = video_emb_cache[emb_name]

                # Flat
                t0 = time.time()
                flat_results = retrieve_flat(q_emb, doc_embs, segments, top_k=TOP_K)
                t_flat = time.time() - t0
                pooled_metrics[f"{emb_name}+Flat"].append(calculate_metrics(flat_results, gt_start, f"{emb_name}+Flat", query_text) + (t_flat,))

                # HNSW
                t0 = time.time()
                hnsw_results = retrieve_hnsw(q_emb, doc_embs, segments, top_k=TOP_K)
                t_hnsw = time.time() - t0
                pooled_metrics[f"{emb_name}+HNSW"].append(calculate_metrics(hnsw_results, gt_start, f"{emb_name}+HNSW", query_text) + (t_hnsw,))

                # MMR
                t0 = time.time()
                mmr_results = retrieve_mmr(q_emb, doc_embs, segments, top_k=TOP_K)
                t_mmr = time.time() - t0
                pooled_metrics[f"{emb_name}+MMR"].append(calculate_metrics(mmr_results, gt_start, f"{emb_name}+MMR", query_text) + (t_mmr,))

                # Hybrid
                t0 = time.time()
                bm25_res_full = search_bm25(query_text, segments, bm25_data, top_k=len(segments))
                hybrid_results = retrieve_hybrid_rrf(q_emb, doc_embs, segments, bm25_res_full, top_k=TOP_K)
                t_hybrid = time.time() - t0
                pooled_metrics[f"{emb_name}+Hybrid"].append(calculate_metrics(hybrid_results, gt_start, f"{emb_name}+Hybrid", query_text) + (t_hybrid,))


    total_queries = len(pooled_metrics["BM25"])
    if total_queries == 0:
        print("No queries evaluated.")
        return

    def avg(lst, i):
        return sum(x[i] for x in lst) / len(lst) if lst else 0.0

    import shutil
    metric_names = ["Precision@1", "Precision@3", "Precision@5", "MRR", "MAP", "QueryTime(s)"]
    
    overall = {sys_name: [avg(pooled_metrics[sys_name], i) for i in range(6)] for sys_name in all_methods}

    best_flags = []
    for i in range(6):
        if i == 5: # Query time
            best_val = min(overall[sys_name][i] for sys_name in all_methods)
            best_sys = [sys_name for sys_name in all_methods if abs(overall[sys_name][i] - best_val) < 1e-6]
        else:
            best_val = max(overall[sys_name][i] for sys_name in all_methods)
            best_sys = [sys_name for sys_name in all_methods if abs(overall[sys_name][i] - best_val) < 1e-6]
        best_flags.append(best_sys)

    formatted_cells = []
    for i in range(6):
        metric_dict = {}
        for sys_name in all_methods:
            val = overall[sys_name][i]
            val_str = f"{val:.4f}"
            if sys_name in best_flags[i]:
                val_str += "*"
            metric_dict[sys_name] = val_str
        formatted_cells.append(metric_dict)

    # 1. Print to terminal dynamically
    terminal_width = shutil.get_terminal_size().columns
    emb_names = list(embeddings_dict.keys())
    
    metric_col_width = 15
    algo_col_width = 9
    
    # Calculate how many embeddings can fit in one row
    emb_block_width = len(algorithms) * (algo_col_width + 3)
    
    chunks = []
    current_chunk = []
    current_width = metric_col_width + 3
    
    for emb in emb_names:
        if current_width + emb_block_width <= terminal_width and len(current_chunk) < len(emb_names):
            current_chunk.append(emb)
            current_width += emb_block_width
        else:
            if not current_chunk: # Terminal too small for even one, just force it
                current_chunk.append(emb)
            chunks.append(current_chunk)
            current_chunk = [emb]
            current_width = metric_col_width + 3 + emb_block_width
            
    if current_chunk and current_chunk not in chunks:
        chunks.append(current_chunk)
        
    print(f"\n{'='*min(terminal_width, 100)}")
    print(f"EVALUATION GRID RESULTS ({total_videos} videos, {total_queries} queries)")
    
    for chunk_idx, chunk_embs in enumerate(chunks):
        print(f"{'='*min(terminal_width, 100)}")
        
        # Top header: Embedding names
        header1 = f"{'':<{metric_col_width}} |"
        for emb in chunk_embs:
            total_emb_width = len(algorithms) * (algo_col_width + 3) - 3
            header1 += f" {emb:^{total_emb_width}} |"
            
        print(header1)
        
        # Second header: Algorithms
        header2 = f"{'Metric':<{metric_col_width}} |"
        for emb in chunk_embs:
            for algo in algorithms:
                header2 += f" {algo:^{algo_col_width}} |"
        print(header2)
        
        sep_line = "-" * (metric_col_width + 1) + "+"
        for emb in chunk_embs:
            for algo in algorithms:
                sep_line += "-" * (algo_col_width + 2) + "+"
        print(sep_line)
        
        # Rows: Metrics
        for i, m_name in enumerate(metric_names):
            row_str = f"{m_name:<{metric_col_width}} |"
            for emb in chunk_embs:
                for algo in algorithms:
                    sys_name = f"{emb}+{algo}"
                    val = formatted_cells[i][sys_name]
                    row_str += f" {val:>{algo_col_width}} |"
            print(row_str)
            
    # Print baselines 
    print(f"{'='*min(terminal_width, 120)}")
    print("BASELINES")
    print(f"{'-'*min(terminal_width, 120)}")
    header2 = f"{'Metric':<{metric_col_width}} |"
    for b in baselines:
        header2 += f" {b:^{max(15, len(b))}} |"
    print(header2)
    
    sep_line = "-" * (metric_col_width + 1) + "+"
    for b in baselines:
        sep_line += "-" * (max(15, len(b)) + 2) + "+"
    print(sep_line)
    
    for i, m_name in enumerate(metric_names):
        row_str = f"{m_name:<{metric_col_width}} |"
        for b in baselines:
            val = formatted_cells[i][b]
            row_str += f" {val:>{max(15, len(b))}} |"
        print(row_str)
    
    print(f"{'='*min(terminal_width, 120)}")

    # 2. Save FULL pivoted table to CSV
    csv_path = os.path.join(OUTPUT_DIR, "evaluation_grid_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        
        # Top header
        row1 = ["Metric"]
        for emb in emb_names:
            row1.append(emb)
            row1.extend([""] * (len(algorithms) - 1))
        row1.extend(["Baselines"] + [""] * (len(baselines)-1))
        w.writerow(row1)
        
        # Second header
        row2 = [""]
        for emb in emb_names:
            for algo in algorithms:
                row2.append(algo)
        row2.extend(baselines)
        w.writerow(row2)
        
        # Metrics rows
        for i, m_name in enumerate(metric_names):
            r = [m_name]
            for emb in emb_names:
                for algo in algorithms:
                    sys_name = f"{emb}+{algo}"
                    r.append(f"{overall[sys_name][i]:.5f}")
            for b in baselines:
                r.append(f"{overall[b][i]:.5f}")
            w.writerow(r)
            
    print(f"\nResults saved to: {csv_path}")
    
    # FINAL SUMMARY
    best_overall_method = None
    best_p1 = -1.0
    best_mrr = -1.0
    
    ranked_methods = []
    for sys_name in all_methods:
        p1 = overall[sys_name][0]
        mrr = overall[sys_name][3]
        ranked_methods.append((sys_name, p1, mrr, overall[sys_name]))
        
        if p1 > best_p1 or (p1 == best_p1 and mrr > best_mrr):
            best_p1 = p1
            best_mrr = mrr
            best_overall_method = sys_name
            
    ranked_methods.sort(key=lambda x: (x[1], x[2]), reverse=True)
    
    bm25_p1 = overall["BM25"][0]
    improvement = ((best_p1 - bm25_p1) / max(bm25_p1, 1e-9)) * 100
    
    print("\n" + "="*68)
    print("FINAL SUMMARY — BEST PERFORMING METHOD")
    print("="*68)
    print(f"Best Method: {best_overall_method}")
    best_metrics = [r for r in ranked_methods if r[0] == best_overall_method][0][3]
    print(f"P@1: {best_metrics[0]:.4f} | P@3: {best_metrics[1]:.4f} | P@5: {best_metrics[2]:.4f} | MRR: {best_metrics[3]:.4f} | MAP: {best_metrics[4]:.4f} | QueryTime: {best_metrics[5]:.4f}s")
    
    print(f"\nTOP 5 METHODS (by Precision@1):")
    for idx, (sys_name, p1, mrr, _) in enumerate(ranked_methods[:5]):
        print(f"{idx+1}. {sys_name:<20} - P@1: {p1:.4f}")
        
    print(f"\nImprovement over BM25 baseline: +{improvement:.1f}%")
    print("="*68)

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Retrieval: Embedding x Algorithm grid + Topic Modeling"
    )
    parser.add_argument(
        "ground_truth",
        help="Path to the ground-truth CSV file",
    )
    parser.add_argument(
        "--whisper-size",
        default="small",
        help="Whisper model size for transcription (default: small)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force fresh transcription and index rebuild (bypass cache)",
    )
    args = parser.parse_args()
    evaluate(args.ground_truth, args.whisper_size, args.no_cache)

if __name__ == "__main__":
    main()
