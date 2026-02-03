import os
import whisper

RAW_DIR = "data/raw"
INTERIM_DIR = "data/interim"

model = whisper.load_model("base")

errors = []

for creator in os.listdir(RAW_DIR):
    creator_raw = os.path.join(RAW_DIR, creator)
    if not os.path.isdir(creator_raw):
        continue

    creator_interim = os.path.join(INTERIM_DIR, creator)
    os.makedirs(creator_interim, exist_ok=True)

    # Transcribe videos
    for filename in os.listdir(creator_raw):
        if not filename.endswith(".mp4"):
            continue

        input_path = os.path.join(creator_raw, filename)
        output_path = os.path.join(creator_interim, filename.replace(".mp4", ".txt"))

        if os.path.exists(output_path):
            print(f"Skipping (already exists): {output_path}")
            continue

        print(f"Transcribing: {input_path}")
        try:
            result = model.transcribe(input_path)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(result["text"])
            print(f"Saved: {output_path}")
        except Exception as e:
            errors.append(input_path)
            print(f"ERROR: {input_path} - {e}")

# Check for empty transcripts
empty = []
for creator in os.listdir(INTERIM_DIR):
    creator_interim = os.path.join(INTERIM_DIR, creator)
    if not os.path.isdir(creator_interim):
        continue
    for filename in os.listdir(creator_interim):
        if not filename.endswith(".txt"):
            continue
        path = os.path.join(creator_interim, filename)
        if os.path.getsize(path) == 0:
            empty.append(path)

# Summary
print("\n" + "=" * 100)
if errors:
    print(f"\nFailed to transcribe ({len(errors)}):")
    for path in errors:
        print(f"  {path}")
else:
    print("\nNo transcription errors.")

if empty:
    print(f"\nEmpty transcripts ({len(empty)}):")
    for path in empty:
        print(f"  {path}")
else:
    print("\nNo empty transcripts.")

print("\nDone.")
