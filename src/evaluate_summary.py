"""
evaluate_summary.py
Compute coverage scores for generated video summaries.
Usage:
    python evaluate_summary.py --video <path>
"""

import argparse
import re
import math
import sys
import os

# ── imports ──────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from main import transcribe_video
except ImportError:
    import whisper
    _model = None
    def transcribe_video(path):
        global _model
        if _model is None:
            _model = whisper.load_model("base")
        return _model.transcribe(path)["segments"]

from summary import generate_comprehensive_summary


def tokenize(text):
    """Lowercase, remove punctuation, split into words."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return [w for w in text.split() if w]


def coverage_score(summary, full_text):
    """
    Self-coverage: what fraction of the top-100 most frequent
    content words in the transcript appear in the summary.
    This works WITHOUT a reference summary.
    """
    STOPWORDS = {
        "a","an","the","of","in","on","at","for","with","to","from",
        "by","is","are","was","were","be","been","has","have","had",
        "it","this","that","and","but","or","so","as","if","we","i",
        "you","he","she","they","me","us","my","your","its","their",
        "do","did","does","not","no","just","also","very","can","will",
        "get","like","know","go","yeah","okay","right","uh","um","so",
        "really","kind","sort","well","now","here","there","what","how",
        "when","which","who","then","too","even","still","one","two",
        "want","need","let","make","see","come","back","look","think",
        "say","said","would","could","should","may","might","up","all"
    }
    
    def content_words(text):
        tokens = tokenize(text)
        return [w for w in tokens if w not in STOPWORDS and len(w) > 2]
    
    transcript_words = content_words(full_text)
    if not transcript_words:
        return 0.0
    
    # frequency count
    freq = {}
    for w in transcript_words:
        freq[w] = freq.get(w, 0) + 1
    
    # top-N most frequent content words = "key topics"
    top_n = min(80, len(freq))
    top_words = set(sorted(freq, key=lambda w: freq[w], reverse=True)[:top_n])
    
    summary_words = set(content_words(summary))
    covered = len(top_words & summary_words)
    
    return round(covered / len(top_words), 4)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--videos_base", default="",
                        help="Base dir containing the videos folder")
    args = parser.parse_args()

    # resolve video path
    vpath = args.video
    if args.videos_base:
        vpath = os.path.join(args.videos_base, vpath)
    vpath = os.path.normpath(vpath)

    if not os.path.exists(vpath):
        # try one level up from script
        alt = os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), '..', args.video))
        if os.path.exists(alt):
            vpath = alt
        else:
            print(f"ERROR: Video not found: {vpath}")
            sys.exit(1)

    print(f"Transcribing: {vpath}")
    segments = transcribe_video(vpath)
    full_transcript = " ".join(seg.get("text", "") for seg in segments)
    print(f"Transcript: {len(full_transcript)} characters, {len(segments)} segments")

    print("\nGenerating summary...")
    summary = generate_comprehensive_summary(segments)
    print(f"\n{'='*60}")
    print("GENERATED SUMMARY:")
    print('='*60)
    print(summary)
    print(f"\nLength: {len(summary)} characters")

    print(f"\n{'='*60}")
    print("EVALUATION SCORES:")
    print('='*60)

    # Mode A: self-coverage (always computed)
    cov = coverage_score(summary, full_transcript)
    print(f"\nMode A — Self-Coverage (no reference needed):")
    print(f"  Coverage Score : {cov:.4f}  ({cov*100:.1f}% of key transcript topics covered)")
    if cov >= 0.50:
        print(f"  -> GOOD: summary covers majority of key topics")
    elif cov >= 0.35:
        print(f"  -> ACCEPTABLE: summary covers main topics but misses some")
    else:
        print(f"  -> LOW: summary may be missing important topics")



    print(f"\n{'='*60}")


if __name__ == "__main__":
    main()
