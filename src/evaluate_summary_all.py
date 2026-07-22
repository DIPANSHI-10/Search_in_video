import os
import sys
import argparse
import csv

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

VIDEOS = [
    {"video_id": "video 1", "video_path": "videos/video(12 min).mp4"},
    {"video_id": "video 2", "video_path": "videos/video(15 min).mp4"},
    {"video_id": "video 3", "video_path": "videos/video(18 min).mp4"},
    {"video_id": "video 4", "video_path": "videos/video(1_18).mp4"},
    {"video_id": "video 5", "video_path": "videos/video(59s).mp4"},
    {"video_id": "video 6", "video_path": "videos/video(49s).mp4"},
]

def coverage_score(summary, full_text):
    import re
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
        "say","said","would","could","should","may","might","up","all",
        "going","gonna","thing","things","lot","bit","something",
        "everything","nothing","someone","anyone","actually","basically",
        "literally","probably","maybe","sure","great","nice","pretty",
        "quite","already","always","never","every","much","many","more",
        "got","put","take","give","use","used","using","way","ways"
    }

    def content_words(text):
        tokens = re.findall(r'[a-z]+', text.lower())
        return [w for w in tokens if w not in STOPWORDS and len(w) > 2]

    transcript_words = content_words(full_text)
    if not transcript_words:
        return 0.0

    freq = {}
    for w in transcript_words:
        freq[w] = freq.get(w, 0) + 1

    # Adaptive top_n: scale with vocabulary size so short videos aren't penalized
    unique_count = len(freq)
    if unique_count <= 20:
        top_n = max(5, unique_count // 2)       # very short video
    elif unique_count <= 60:
        top_n = max(10, unique_count // 3)      # short/medium video
    else:
        top_n = min(50, unique_count // 4)      # long video - cap at 50

    top_words = set(sorted(freq, key=lambda w: freq[w], reverse=True)[:top_n])
    summary_words = set(content_words(summary))
    covered = len(top_words & summary_words)

    return round(covered / len(top_words), 4)

def resolve_video_path(video_path, videos_base=""):
    import os
    candidates = [
        video_path,
        os.path.join(videos_base, video_path) if videos_base else None,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', video_path),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), video_path),
    ]
    for c in candidates:
        if c and os.path.exists(os.path.normpath(c)):
            return os.path.normpath(c)
    return None

def main():
    import argparse, csv, os

    parser = argparse.ArgumentParser()
    parser.add_argument("--videos_base", default="")
    args = parser.parse_args()

    results = []

    for v in VIDEOS:
        video_id = v["video_id"]
        vpath = resolve_video_path(v["video_path"], args.videos_base)

        print(f"\n{'='*60}")
        print(f"Processing: {video_id}")
        print(f"{'='*60}")

        if not vpath:
            print(f"  SKIPPED - file not found: {v['video_path']}")
            results.append({
                "video_id": video_id,
                "coverage_score": None,
                "summary_length": None,
                "status": "FILE NOT FOUND"
            })
            continue

        # transcribe
        print(f"  Transcribing...")
        segments = transcribe_video(vpath)
        full_text = " ".join(seg.get("text", "") for seg in segments)
        print(f"  Segments: {len(segments)}")

        # generate summary
        print(f"  Generating summary...")
        summary = generate_comprehensive_summary(segments)
        print(f"  Summary ({len(summary)} chars):")
        # Ensure we don't crash printing weird characters
        try:
            print(f"  {summary[:150]}...")
        except UnicodeEncodeError:
            print(f"  {summary[:150].encode('ascii', 'ignore').decode('ascii')}...")

        # compute coverage
        cov = coverage_score(summary, full_text)

        if cov >= 0.50:
            status = "Good"
        elif cov >= 0.35:
            status = "Acceptable"
        else:
            status = "Low"

        print(f"\n  Coverage Score : {cov:.4f} ({cov*100:.1f}%) -> {status}")

        results.append({
            "video_id": video_id,
            "coverage_score": cov,
            "summary_length": len(summary),
            "status": status
        })

    # -- Final Summary Table --------------------------------------
    valid = [r for r in results if r["coverage_score"] is not None]
    avg_cov = round(sum(r["coverage_score"] for r in valid) / len(valid), 4) if valid else 0.0

    print(f"\n\n{'='*60}")
    print(f"COVERAGE EVALUATION - ALL VIDEOS")
    print(f"{'='*60}")
    print(f"{'Video':<12} | {'Coverage':>10} | {'Length':>8} | {'Status'}")
    print(f"{'-'*12}-+-{'-'*10}-+-{'-'*8}-+-{'-'*12}")
    for r in results:
        cov_str = f"{r['coverage_score']:.4f} ({r['coverage_score']*100:.1f}%)" if r['coverage_score'] is not None else "   N/A   "
        length_str = str(r['summary_length']) if r['summary_length'] else "N/A"
        print(f"{r['video_id']:<12} | {cov_str:>10} | {length_str:>8} | {r['status']}")
    print(f"{'-'*12}-+-{'-'*10}-+-{'-'*8}-+-{'-'*12}")
    print(f"{'AVERAGE':<12} | {avg_cov:.4f} ({avg_cov*100:.1f}%) | {'':>8} |")
    print(f"{'='*60}")
    print(f"Videos evaluated: {len(valid)}/{len(VIDEOS)}")
    print(f"{'='*60}")

    # -- Save CSV -------------------------------------------------
    output_dir = os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'output')
    )
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, 'summary_evaluation_results.csv')

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'video_id', 'coverage_score', 'summary_length', 'status'
        ])
        writer.writeheader()
        writer.writerows(results)

    print(f"Results saved: {csv_path}")

if __name__ == '__main__':
    main()
