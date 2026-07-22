import os
import sys
import argparse
import csv
import time
import uuid
import re
from pathlib import Path
from typing import List, Dict, Tuple
from difflib import SequenceMatcher

# Import Groq client
try:
    from groq import Groq
    import groq
except ImportError:
    print("Error: groq library not found. Please install it using `pip install groq`.")
    sys.exit(1)

# Import existing logic from main.py
try:
    from main import extract_audio, transcribe_audio, load_whisper_model
except ImportError:
    print("Error: Could not import functions from main.py. Ensure you are running this from the src directory.")
    sys.exit(1)

# Ensure the GROQ_API_KEY is available
if not os.environ.get("GROQ_API_KEY"):
    print("Error: GROQ_API_KEY environment variable is not set.")
    sys.exit(1)

# Initialize Groq client
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

STOPWORDS = set([
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers",
    "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does",
    "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until",
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here",
    "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now",
    # common filler words
    "like", "um", "uh", "you know", "i mean", "so", "actually", "basically", "literally",
    "right", "yeah", "okay", "well"
])

def score_chunk_density(text: str) -> float:
    """
    Scores the information density of a chunk text.
    Higher score = more information dense.
    """
    words = re.findall(r'\b\w+\b', text.lower())
    if not words:
        return 0.0
    
    unique_words = set(words)
    meaningful_words = [w for w in words if w not in STOPWORDS and not w.isdigit()]
    
    unique_ratio = len(unique_words) / len(words)
    meaningful_ratio = len(meaningful_words) / len(words)
    
    # We reward absolute length of meaningful content up to a point, plus ratios.
    # log1p prevents huge texts from dominating everything.
    import math
    meaningful_volume_score = math.log1p(len(meaningful_words)) 
    
    score = (unique_ratio * 0.3) + (meaningful_ratio * 0.4) + (meaningful_volume_score * 0.3)
    return score

def is_similar(query1: str, query2: str, threshold: float = 0.75) -> bool:
    """
    Check if two queries are too similar using SequenceMatcher.
    """
    return SequenceMatcher(None, query1.lower(), query2.lower()).ratio() > threshold

def generate_query_for_chunk(chunk_text: str, max_retries: int = 2) -> str:
    """
    Uses Groq to generate a search query for the given chunk text.
    """
    prompt = f"""
Given the following transcript segment from a video, generate ONE realistic, natural-language search query a user might type to find this exact moment. 
Vary the style (e.g., question forms like "how do I...", "what is...", "why does...", or short keyword-style queries).
Do NOT include any preamble, explanation, quotes, or formatting. Output ONLY the query text itself.

Transcript Segment:
"{chunk_text}"
"""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=100,
                temperature=0.7,
            )
            query = response.choices[0].message.content.strip()
            
            # Clean up potential extra quotes or formatting the model might add despite instructions
            query = query.strip('"\'')
            if query.lower().startswith("query:"):
                query = query[6:].strip()
                
            return query
        except groq.RateLimitError:
            if attempt < max_retries - 1:
                print("Rate limit hit. Waiting 5 seconds before retrying...")
                time.sleep(5)
            else:
                print("Rate limit hit. Max retries exceeded.")
                return ""
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"API Error: {e}. Retrying in 2 seconds...")
                time.sleep(2)
            else:
                print(f"API Error: {e}. Max retries exceeded.")
                return ""
    return ""

def process_video(video_path: Path, output_csv: Path, whisper_model):
    print(f"\n--- Processing Video: {video_path.name} ---")
    
    # 1. Transcribe and chunk
    audio_path = video_path.with_suffix(".wav")
    try:
        if not audio_path.exists():
            print("Extracting audio...")
            extract_audio(str(video_path), str(audio_path))
        
        print("Transcribing and chunking...")
        segments = transcribe_audio(str(audio_path), model=whisper_model)
    except Exception as e:
        print(f"Failed to process {video_path.name}: {e}")
        return
    finally:
        # Cleanup audio if we created it
        if audio_path.exists():
            try:
                os.remove(audio_path)
            except:
                pass
                
    if not segments:
        print("No segments found in video.")
        return
        
    video_duration = segments[-1]["end"]
    
    # Calculate target query count (target = duration / 55)
    target_count = int(video_duration / 55)
    if target_count < 1:
        target_count = 1
    
    min_target = int(target_count * 0.85)
    max_target = int(target_count * 1.15)
    print(f"Duration: {video_duration:.2f}s | Target Queries: {target_count} (Range: {min_target}-{max_target})")
    
    # 2. Score and rank chunks
    scored_chunks = []
    for idx, seg in enumerate(segments):
        text = seg.get("text", "").strip()
        if not text:
            continue
        score = score_chunk_density(text)
        scored_chunks.append({
            "index": idx,
            "start": seg["start"],
            "text": text,
            "score": score
        })
    
    # Sort by score descending
    scored_chunks.sort(key=lambda x: x["score"], reverse=True)
    
    # Select top chunks (take a bit more than max_target to account for duplicates/failures)
    pool_size = min(len(scored_chunks), int(max_target * 1.5))
    selected_pool = scored_chunks[:pool_size]
    
    # Sort back by timestamp to process chronologically (optional, but good for logging)
    selected_pool.sort(key=lambda x: x["start"])
    
    print(f"Evaluated {len(segments)} total chunks. Selected top {pool_size} high-density chunks for generation.")
    
    # 3. Generate Queries and Deduplicate
    generated_queries = []
    final_rows = []
    
    for i, chunk in enumerate(selected_pool):
        if len(final_rows) >= max_target:
            break
            
        print(f"  [{i+1}/{len(selected_pool)}] Generating query for chunk at {chunk['start']:.2f}s (Score: {chunk['score']:.2f})...")
        
        query_text = generate_query_for_chunk(chunk["text"])
        
        if not query_text:
            print("    -> Failed to generate query or empty result.")
            continue
            
        # Deduplication check
        is_dup = False
        for existing in generated_queries:
            if is_similar(query_text, existing):
                is_dup = True
                break
                
        if is_dup:
            print(f"    -> Skipped (Near-duplicate): '{query_text}'")
            continue
            
        print(f"    -> Success: '{query_text}'")
        generated_queries.append(query_text)
        
        # Add to rows
        # video_id,video_path,query_id,query_text,ground_truth_timestamp_seconds
        # query_id: using a short uuid segment to avoid collisions
        query_id = str(uuid.uuid4())[:8]
        video_id = video_path.stem
        # Ensure path uses forward slashes as requested in the CSV format usually
        formatted_video_path = f"videos/{video_path.name}"
        
        final_rows.append([
            video_id,
            formatted_video_path,
            query_id,
            query_text,
            int(chunk["start"])
        ])
        
        # Sleep slightly to respect rate limits on free tier
        time.sleep(1)
        
    print(f"\n--- Summary for {video_path.name} ---")
    print(f"Generated {len(final_rows)} queries (Target range: {min_target}-{max_target})")
    
    if len(final_rows) < min_target:
        print(f"Warning: Fell short of target range. Only generated {len(final_rows)} queries. Reason: Insufficient distinct high-density chunks or API errors.")
        
    # Append to CSV
    file_exists = output_csv.exists()
    try:
        with open(output_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["video_id", "video_path", "query_id", "query_text", "ground_truth_timestamp_seconds"])
            writer.writerows(final_rows)
        print(f"Appended {len(final_rows)} queries to {output_csv}")
    except Exception as e:
        print(f"Error writing to CSV: {e}")

def main():
    parser = argparse.ArgumentParser(description="Generate ground truth queries for videos using Groq API.")
    parser.add_argument("input_paths", nargs="*", help="Paths to video files or directories containing videos.")
    parser.add_argument("--output", default="ground_truth_AUTO_review.csv", help="Path to output CSV file.")
    parser.add_argument("--video", help="Process a single video by file name or path.")
    args = parser.parse_args()
    
    input_paths = args.input_paths
    
    # If --video is provided, override input_paths to just that video
    if args.video:
        input_paths = [args.video]
        
    if not input_paths:
        # Default to looking in ../videos/ relative to src/
        default_dir = Path(__file__).parent.parent / "videos"
        if default_dir.exists():
            input_paths = [str(default_dir)]
        else:
            print("Please provide a video file or directory.")
            return

    video_files = []
    for path_str in input_paths:
        p = Path(path_str)
        if p.is_file() and p.suffix.lower() in [".mp4", ".mkv", ".avi", ".mov"]:
            video_files.append(p)
        elif not p.is_absolute() and (Path(__file__).parent.parent / "videos" / path_str).is_file():
            # If they just provided "video1.mp4" and it exists in videos dir
            video_files.append(Path(__file__).parent.parent / "videos" / path_str)
        elif p.is_dir():
            for ext in ["*.mp4", "*.mkv", "*.avi", "*.mov"]:
                video_files.extend(p.glob(ext))
                
    if not video_files:
        print("No video files found.")
        return
        
    print(f"Found {len(video_files)} video(s) to process.")
    
    output_csv = Path(args.output)
    
    # Load Whisper once
    print("Loading Whisper model...")
    whisper_model = load_whisper_model()
    
    for vf in video_files:
        process_video(vf, output_csv, whisper_model)
        
    print("\nDone! Please review the generated queries in the output CSV.")

if __name__ == "__main__":
    main()
