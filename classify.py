import os
import csv
import time
import torch
import numpy as np
from transformers import pipeline

INTERIM_DIR = "data/interim"
OUTPUT_DIR = "data/processed"

# Break up longer transcripts
CHUNK_WORDS = 80

# 50% to flag video, 30% flagged across posts to flag creator
TOXIC_THRESHOLD = 0.5
POLITICAL_THRESHOLD = 0.5
FLAG_PCT = 0.3

device = 0 if torch.cuda.is_available() else -1

print("Loading toxicity model...")
toxic_pipe = pipeline(
    "text-classification",
    model="s-nlp/roberta_toxicity_classifier",
    device=device,
    top_k=None,
)

print("Loading political zero-shot model...")
political_pipe = pipeline(
    "zero-shot-classification",
    model="joeddav/xlm-roberta-large-xnli",
    device=device,
)


def chunk_text(text, max_words=CHUNK_WORDS):
    words = text.split()
    if not words:
        return []
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def toxic_scores(chunks):
    if not chunks:
        return [0.0]
    results = toxic_pipe(chunks, batch_size=32, truncation=True, max_length=128)
    scores = []
    for result in results:
        score = next(
            (s["score"] for s in result if s["label"].lower() == "toxic"), 0.0
        )
        scores.append(score)
    return scores


def political_scores(chunks):
    if not chunks:
        return [0.0]
    labels = ["politics", "non-political"]
    scores = []
    for chunk in chunks:
        result = political_pipe(chunk, candidate_labels=labels, truncation=True)
        idx = result["labels"].index("politics")
        scores.append(result["scores"][idx])
    return scores


def score_transcript(text):
    chunks = chunk_text(text)
    if not chunks:
        return {"toxic_max": 0.0, "toxic_mean": 0.0, "political_max": 0.0, "political_mean": 0.0}

    tox = toxic_scores(chunks)
    pol = political_scores(chunks)

    return {
        "toxic_max": float(np.max(tox)),
        "toxic_mean": float(np.mean(tox)),
        "political_max": float(np.max(pol)),
        "political_mean": float(np.mean(pol)),
    }


def load_transcripts(creator_dir):
    transcripts = []
    for filename in os.listdir(creator_dir):
        if not filename.endswith(".txt"):
            continue
        path = os.path.join(creator_dir, filename)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        if text:
            transcripts.append((filename, text))
    return transcripts


def classify_creator(creator, transcripts):
    video_scores = []
    for filename, text in transcripts:
        scores = score_transcript(text)
        scores["video"] = filename
        video_scores.append(scores)

    if not video_scores:
        return None, []

    n = len(video_scores)
    toxic_flagged = sum(1 for s in video_scores if s["toxic_max"] >= TOXIC_THRESHOLD) / n
    political_flagged = sum(1 for s in video_scores if s["political_max"] >= POLITICAL_THRESHOLD) / n

    summary = {
        "creator": creator,
        "num_videos": n,
        "toxic_max": float(np.max([s["toxic_max"] for s in video_scores])),
        "toxic_mean": float(np.mean([s["toxic_mean"] for s in video_scores])),
        "toxic_pct": float(toxic_flagged),
        "political_max": float(np.max([s["political_max"] for s in video_scores])),
        "political_mean": float(np.mean([s["political_mean"] for s in video_scores])),
        "political_pct": float(political_flagged),
    }
    summary["flag_toxic"] = toxic_flagged >= FLAG_PCT
    summary["flag_political"] = political_flagged >= FLAG_PCT
    summary["brand_safe"] = not (summary["flag_toxic"] or summary["flag_political"])

    return summary, video_scores


os.makedirs(OUTPUT_DIR, exist_ok=True)

all_summaries = []
all_video_scores = []
creator_times = []

t_total_start = time.time()

# CLassify videos
for creator in sorted(os.listdir(INTERIM_DIR)):
    creator_dir = os.path.join(INTERIM_DIR, creator)
    if not os.path.isdir(creator_dir):
        continue

    transcripts = load_transcripts(creator_dir)
    if not transcripts:
        print(f"  Skipping {creator} (no transcripts)")
        continue

    print(f"Classifying {creator} ({len(transcripts)} videos)...")
    t_start = time.time()
    summary, video_scores = classify_creator(creator, transcripts)
    t_elapsed = time.time() - t_start
    creator_times.append((creator, t_elapsed))

    if summary:
        all_summaries.append(summary)
        for vs in video_scores:
            vs["creator"] = creator
            all_video_scores.append(vs)

        status = "SAFE" if summary["brand_safe"] else "UNSAFE"
        flags = []
        if summary["flag_toxic"]:
            flags.append(f"toxic={summary['toxic_pct']:.0%}")
        if summary["flag_political"]:
            flags.append(f"political={summary['political_pct']:.0%}")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        print(f"  -> {status}{flag_str}")

# Write creator-level summary
summary_path = os.path.join(OUTPUT_DIR, "creator_scores.csv")
with open(summary_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "creator", "num_videos", "brand_safe",
        "flag_toxic", "toxic_max", "toxic_mean", "toxic_pct",
        "flag_political", "political_max", "political_mean", "political_pct",
    ])
    writer.writeheader()
    writer.writerows(all_summaries)

# Write video-level scores
video_path = os.path.join(OUTPUT_DIR, "video_scores.csv")
with open(video_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "creator", "video", "toxic_max", "toxic_mean", "political_max", "political_mean",
    ])
    writer.writeheader()
    writer.writerows(all_video_scores)

print(f"\n{'='*100}")
print(f"Results written to:")
print(f"  {summary_path}")
print(f"  {video_path}")
print(f"\nSummary:")
for s in all_summaries:
    label = "SAFE" if s["brand_safe"] else "UNSAFE"
    print(f"  {s['creator']:30s} {label:6s}  toxic={s['toxic_pct']:.0%}  political={s['political_pct']:.0%}")

t_total = time.time() - t_total_start

print(f"\n{'='*100}")
print(f"Timing:")
for name, t in creator_times:
    print(f"  {name:30s} {t:.1f}s")
print(f"\n  Total:   {t_total:.1f}s")
print(f"  Average: {t_total / len(creator_times):.1f}s per creator")

# Write timing
timing_path = os.path.join(OUTPUT_DIR, "timing.csv")
with open(timing_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["creator", "time_seconds"])
    writer.writeheader()
    for name, t in creator_times:
        writer.writerow({"creator": name, "time_seconds": round(t, 2)})
    writer.writerow({"creator": "TOTAL", "time_seconds": round(t_total, 2)})
    writer.writerow({"creator": "AVERAGE", "time_seconds": round(t_total / len(creator_times), 2)})
print(f"  Saved:   {timing_path}")
