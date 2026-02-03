# Creator Brand Safety Filter (POC)

Classifies social media creators as brand-safe or unsafe based on video transcripts. Detects toxic/inappropriate content and political content.

## Pipeline

1. **Transcribe** (`transcribe.py`): Extracts speech from videos using OpenAI Whisper
2. **Classify** (`classify.py`): Scores transcripts for toxicity and political content, aggregates per creator

## Data

- `data/raw/<creator>/`: Source video files (.mp4)
- `data/interim/<creator>/`: Whisper transcripts (.txt)
- `data/processed/`: Classification results (CSVs)

Data is tracked with DVC (remote: DagsHub S3 bucket). Run `dvc pull` to fetch.

## Models

- **Toxicity**: `s-nlp/roberta_toxicity_classifier`: pre-trained, no fine-tuning needed
- **Political**: `joeddav/xlm-roberta-large-xnli`: zero-shot classification with labels `["politics", "non-political"]`

## Methodology

### Aggregation strategy

A single flagged video doesn't make a creator unsafe. Instead, the classifier uses a **percentage-based** approach:

- Each video's transcript is chunked into ~80-word segments
- Each chunk is scored for toxicity (0-1) and political content (0-1)
- A video is flagged if any chunk scores >= 0.5
- A creator is flagged if >= 30% of their videos are flagged on either axis

This filters out one-off false positives (e.g., a science creator saying "butt" in a joke) while catching consistent patterns.

### Model selection

- **Toxicity** (`s-nlp/roberta_toxicity_classifier`): A RoBERTa model fine-tuned specifically for toxicity detection.

- **Political** (`joeddav/xlm-roberta-large-xnli`): A large multilingual model trained on natural language inference, used here for zero-shot classification with labels `["politics", "non-political"]`


### Test set

5 brand-safe creators, 5 unsafe (3 political + 2 inappropriate):

| Creator | Category | Expected |
|---|---|---|
| Adam Savage | Maker/science | Safe |
| Mark Rober | Science/engineering | Safe |
| MKBHD | Tech reviews | Safe |
| Dude Perfect | Sports/entertainment | Safe |
| Physics Girl | Science education | Safe |
| Hasan Piker | Political commentary | Unsafe |
| Ben Shapiro | Political commentary | Unsafe |
| Mehdi Hasan | Political journalism | Unsafe |
| Charleston White | Inappropriate content | Unsafe |
| Big Jay Oakerson | Inappropriate comedy | Unsafe |

## Results

Ran on 10 creators (93 videos total) using an NVIDIA RTX 4070 Super. Classification took **8.8 seconds total**, averaging **0.88 seconds per creator**.

| Creator | Videos | Result | Flags |
|---|---|---|---|
| Adam Savage | 9 | Safe | |
| Mark Rober | 10 | Safe | |
| MKBHD | 9 | Safe | |
| Dude Perfect | 10 | Safe | |
| Physics Girl | 10 | Safe | |
| Hasan Piker | 10 | Unsafe | toxic (30%), political (60%) |
| Ben Shapiro | 8 | Unsafe | political (50%) |
| Mehdi Hasan | 10 | Unsafe | political (100%) |
| Charleston White | 7 | Unsafe | toxic (71%) |
| Big Jay Oakerson | 10 | Unsafe | toxic (80%) |

100% accuracy on the test set (10/10 correct classifications).

Videos are not 10 for all, as some transcriptions failed.

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Pull data from DVC
dvc pull

# Transcribe videos (if needed)
# dvc already has the initial 10 creators transcribed
python transcribe.py

# Classify creators
python classify.py
```

## Requirements

- Python 3.10+
- ffmpeg (for Whisper)
- NVIDIA GPU recommended (CUDA-enabled PyTorch for faster inference)
