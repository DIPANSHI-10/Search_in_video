"""
verify_timestamps.py
Run: python verify_timestamps.py --ground_truth <csv> --videos_base <path to folder containing 'videos' folder>
"""

import argparse
import csv
import sys
import os
from collections import defaultdict

try:
    from main import transcribe_video
    USE_MAIN = True
except ImportError:
    USE_MAIN = False

if not USE_MAIN:
    try:
        import whisper
        _whisper_model = None
        def transcribe_video(video_path):
            global _whisper_model
            if _whisper_model is None:
                print("  [whisper] Loading model...")
                _whisper_model = whisper.load_model("base")
            result = _whisper_model.transcribe(video_path)
            return result["segments"]
    except ImportError:
        print("ERROR: Could not import from main.py and whisper is not installed.")
        sys.exit(1)

TOLERANCE = 5.0

def find_segment_for_timestamp(segments, timestamp):
    for i, seg in enumerate(segments):
        if seg["start"] <= timestamp <= seg["end"]:
            return i, seg, "INSIDE"
    best_dist = float("inf")
    best_idx = None
    for i, seg in enumerate(segments):
        dist = min(abs(timestamp - seg["start"]), abs(timestamp - seg["end"]))
        if dist < best_dist:
            best_dist = dist
            best_idx = i
    if best_dist <= TOLERANCE:
        return best_idx, segments[best_idx], f"NEAR ({best_dist:.1f}s away)"
    else:
        return best_idx, segments[best_idx], f"FAR ({best_dist:.1f}s away)"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground_truth", required=True)
    parser.add_argument("--videos_base", default="", help="Base folder containing the 'videos' subfolder")
    args = parser.parse_args()

    rows = []
    with open(args.ground_truth, newline="", encoding="cp1252") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    by_video = defaultdict(list)
    video_paths = {}
    for row in rows:
        vid = row["video_id"]
        by_video[vid].append(row)
        # resolve path relative to videos_base if provided
        vpath = row["video_path"]
        if args.videos_base:
            vpath = os.path.join(args.videos_base, vpath)
        video_paths[vid] = vpath

    report_rows = []
    total = 0
    good = 0
    bad = 0

    for vid, queries in by_video.items():
        vpath = video_paths[vid]
        print(f"\n{'='*70}")
        print(f"VIDEO: {vid}  |  path: {vpath}")
        print(f"{'='*70}")

        if not os.path.exists(vpath):
            print(f"  FILE NOT FOUND: {vpath}")
            print(f"  Skipping {len(queries)} queries.")
            for q in queries:
                report_rows.append({
                    "video_id": vid,
                    "query_id": q["query_id"],
                    "query_text": q["query_text"],
                    "ground_truth_ts": q["ground_truth_timestamp_seconds"],
                    "status": "FILE NOT FOUND",
                    "segment_start": "", "segment_end": "", "segment_text": ""
                })
            bad += len(queries)
            total += len(queries)
            continue

        print(f"  Transcribing... (this may take a minute)")
        segments = transcribe_video(vpath)
        print(f"  {len(segments)} segments, duration ~{segments[-1]['end']:.0f}s")

        for q in queries:
            ts = float(q["ground_truth_timestamp_seconds"])
            qid = q["query_id"]
            query_text = q["query_text"]

            idx, seg, status = find_segment_for_timestamp(segments, ts)
            total += 1

            flag = "OK" if "INSIDE" in status else ("~OK" if "NEAR" in status else "BAD")
            print(f"\n  Q{qid}: \"{query_text}\"")
            print(f"  GT: {ts}s  [{flag}] {status}")
            print(f"  Segment {idx}: {seg['start']:.1f}s-{seg['end']:.1f}s")
            print(f"  Text: \"{seg['text'].strip()[:120]}\"")

            if "FAR" in status:
                bad += 1
            else:
                good += 1

            report_rows.append({
                "video_id": vid,
                "query_id": qid,
                "query_text": query_text,
                "ground_truth_ts": ts,
                "status": status,
                "segment_start": seg["start"],
                "segment_end": seg["end"],
                "segment_text": seg["text"].strip()
            })

    print(f"\n{'='*70}")
    print(f"SUMMARY: {total} total | OK: {good} | BAD: {bad}")
    print(f"{'='*70}")

    report_path = "timestamp_verification_report.csv"
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "video_id","query_id","query_text","ground_truth_ts",
            "status","segment_start","segment_end","segment_text"
        ])
        writer.writeheader()
        writer.writerows(report_rows)
    print(f"\nReport saved: {report_path}")

if __name__ == "__main__":
    main()