"""
evaluate_embeddings.py
Compare BM25 vs SBERT vs E5 vs BGE vs BERT-CLS vs GTE
on the same ground truth dataset.

Usage:
    python src/evaluate_embeddings.py ground_truth_combined.csv
    python src/evaluate_embeddings.py ground_truth_combined.csv --whisper-size base
"""

import argparse
import csv
import os
import sys
import time
from typing import List, Dict, Any

import numpy as np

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


OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)
AUDIO_FILENAME = "eval_audio.wav"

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


def load_ground_truth(csv_path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(csv_path):
        print(f"Error: Could not find ground truth file at '{csv_path}'.")
        print("Please check the path and try again (e.g., 'src/ground_truth_combined.csv').")
        sys.exit(1)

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


def is_relevant(result_start: float, ground_truth_start: float, tolerance: float = 5.0) -> bool:
    return abs(result_start - ground_truth_start) <= tolerance

def calculate_metrics(results: List[Dict[str, Any]], gt_start: float):
    # Same metric calculation logic as evaluate_retrieval.py, but tolerance = 5.0
    hits = [is_relevant(float(r["start"]), gt_start, tolerance=5.0) for r in results]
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


def dense_search(query_embedding, segment_embeddings, segments, top_k=5):
    """
    Cosine similarity search (embeddings already L2-normalized).
    Returns list of (segment_dict, score) sorted by score descending.
    """
    scores = segment_embeddings @ query_embedding
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [{"start": segments[i]["start"], "text": segments[i]["text"], "score": float(scores[i])} for i in top_indices]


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


def evaluate(ground_truth_csv: str, whisper_size: str = "small") -> None:
    print("Models will be downloaded on first run (~600MB total). Subsequent runs use cache.")
    
    print("[1/5] Loading SBERT (all-MiniLM-L6-v2)... done")
    sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
    
    print("[2/5] Loading E5 (intfloat/e5-small-v2)... downloading (~90MB, first run only)")
    e5_model = SentenceTransformer("intfloat/e5-small-v2")
    
    print("[3/5] Loading BGE (BAAI/bge-small-en-v1.5)... done")
    bge_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    
    print("[4/5] Loading BERT-CLS (bert-base-uncased)... done")
    bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    bert_model = AutoModel.from_pretrained("bert-base-uncased")
    bert_model.eval()
    
    print("[5/5] Loading GTE (thenlper/gte-small)... done")
    gte_model = SentenceTransformer("thenlper/gte-small")

    rows = load_ground_truth(ground_truth_csv)
    if not rows:
        print("No ground-truth rows found.")
        return

    by_video: Dict[str, List[Dict]] = {}
    for row in rows:
        by_video.setdefault(row["video_path"], []).append(row)

    pooled_metrics = {
        "BM25": [], "SBERT": [], "E5": [], "BGE": [], "BERT_CLS": [], "GTE": []
    }

    for video_path_from_csv, queries in by_video.items():
        video_name = queries[0]["video_name"]
        print(f"Processing video {video_name} ({len(queries)} queries)...")

        video_path = resolve_video_path(video_path_from_csv, ground_truth_csv)
        if video_path is None:
            print(f"  [ERROR] Video file not found: {video_path_from_csv}")
            continue

        try:
            segments = transcribe_video(video_path, whisper_size)
        except Exception as exc:
            print(f"  [ERROR] Transcription failed: {exc}")
            continue

        bm25_data = build_bm25_index(segments)
        sbert_embeddings = encode_all_segments(segments, sbert_model, prefix="")
        e5_embeddings = encode_all_segments(segments, e5_model, prefix="passage: ")
        bge_embeddings = encode_all_segments(segments, bge_model, prefix="")
        bert_cls_embeddings = encode_all_segments_bert_cls(segments, bert_tokenizer, bert_model)
        gte_embeddings = encode_all_segments(segments, gte_model, prefix="")

        for q in queries:
            query_text = q["query"]
            gt_start = q["ground_truth_start"]

            # BM25
            t0 = time.time()
            bm25_results = search_bm25(query_text, segments, bm25_data, top_k=5)
            t_bm25 = time.time() - t0
            pooled_metrics["BM25"].append(calculate_metrics(bm25_results, gt_start) + (t_bm25,))

            # SBERT
            t0 = time.time()
            q_emb = sbert_model.encode(query_text, normalize_embeddings=True)
            sbert_results = dense_search(q_emb, sbert_embeddings, segments, top_k=5)
            t_sbert = time.time() - t0
            pooled_metrics["SBERT"].append(calculate_metrics(sbert_results, gt_start) + (t_sbert,))

            # E5
            t0 = time.time()
            q_emb = e5_model.encode("query: " + query_text, normalize_embeddings=True)
            e5_results = dense_search(q_emb, e5_embeddings, segments, top_k=5)
            t_e5 = time.time() - t0
            pooled_metrics["E5"].append(calculate_metrics(e5_results, gt_start) + (t_e5,))

            # BGE
            t0 = time.time()
            q_emb = bge_model.encode("Represent this sentence for searching relevant passages: " + query_text, normalize_embeddings=True)
            bge_results = dense_search(q_emb, bge_embeddings, segments, top_k=5)
            t_bge = time.time() - t0
            pooled_metrics["BGE"].append(calculate_metrics(bge_results, gt_start) + (t_bge,))

            # BERT-CLS
            t0 = time.time()
            q_emb = bert_cls_encode(query_text, bert_tokenizer, bert_model)
            bert_cls_results = dense_search(q_emb, bert_cls_embeddings, segments, top_k=5)
            t_bert = time.time() - t0
            pooled_metrics["BERT_CLS"].append(calculate_metrics(bert_cls_results, gt_start) + (t_bert,))

            # GTE
            t0 = time.time()
            q_emb = gte_model.encode(query_text, normalize_embeddings=True)
            gte_results = dense_search(q_emb, gte_embeddings, segments, top_k=5)
            t_gte = time.time() - t0
            pooled_metrics["GTE"].append(calculate_metrics(gte_results, gt_start) + (t_gte,))


    total_queries = len(pooled_metrics["BM25"])
    if total_queries == 0:
        print("No queries evaluated.")
        return

    def avg(lst, i):
        return sum(x[i] for x in lst) / len(lst) if lst else 0.0

    system_order = ["BM25", "SBERT", "E5", "BGE", "BERT_CLS", "GTE"]
    metric_names = ["Precision@1", "Precision@3", "Precision@5", "MRR", "MAP", "Query Time(s)"]
    
    overall = {sys_name: [avg(pooled_metrics[sys_name], i) for i in range(6)] for sys_name in system_order}

    # Find best system per metric
    best_flags = []
    for i in range(6):
        if i == 5: # Query time
            best_val = min(overall[sys_name][i] for sys_name in system_order)
            best_sys = [sys_name for sys_name in system_order if abs(overall[sys_name][i] - best_val) < 1e-6]
        else:
            best_val = max(overall[sys_name][i] for sys_name in system_order)
            best_sys = [sys_name for sys_name in system_order if abs(overall[sys_name][i] - best_val) < 1e-6]
        best_flags.append(best_sys)

    print(f"\n{'='*60}")
    print(f"EMBEDDING COMPARISON — ALL VIDEOS ({total_queries} queries)")
    print(f"{'='*60}")
    print(f"{'Metric':<14}| {'BM25':<7}| {'SBERT':<7}| {'E5':<7}| {'BGE':<7}| {'BERT-CLS':<9}| {'GTE':<6}")
    print(f"{'-'*14}|{'-'*8}|{'-'*8}|{'-'*8}|{'-'*8}|{'-'*10}|{'-'*7}")
    
    for i, m_name in enumerate(metric_names):
        vals = []
        for sys_name in system_order:
            val = overall[sys_name][i]
            val_str = f"{val:.3f}"
            if sys_name in best_flags[i]:
                val_str += "*"
            vals.append(val_str)
        print(f"{m_name:<14}| {vals[0]:<7}| {vals[1]:<7}| {vals[2]:<7}| {vals[3]:<7}| {vals[4]:<9}| {vals[5]:<6}")

    print(f"{'='*60}")
    print("Best system per metric marked with *")
    print(f"{'='*60}")

    csv_path = os.path.join(OUTPUT_DIR, "embedding_comparison_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric"] + system_order)
        for i, m_name in enumerate(metric_names):
            w.writerow([m_name] + [f"{overall[sys_name][i]:.5f}" for sys_name in system_order])
            
    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ground_truth", help="Path to ground truth CSV")
    parser.add_argument("--whisper-size", default="small", help="Whisper model size")
    args = parser.parse_args()
    evaluate(args.ground_truth, args.whisper_size)
