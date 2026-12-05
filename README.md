# AI Meeting Minutes Generator

An end-to-end local audio transcription and meeting summarization pipeline built with **Hugging Face Transformers** and **PyTorch**. Transcribes raw meeting audio via `openai/whisper-base` and synthesizes structured executive minutes using `Qwen/Qwen2.5-1.5B-Instruct` with automatic GPU (`float16`) and CPU (`float32`) hardware detection.

## Pipeline Architecture

```text
[Meeting Audio (.wav / .mp3)]
          │
          ▼
┌───────────────────────────────────────┐
│  ASR Pipeline: openai/whisper-base    │
│  (30-second chunked transcription)    │
└─────────────────┬─────────────────────┘
                  │ Raw Transcript
                  ▼
┌───────────────────────────────────────┐
│  LLM Pipeline: Qwen2.5-1.5B-Instruct  │
│  (Executive Assistant Prompting)      │
└─────────────────┬─────────────────────┘
                  │
                  ▼
  [Structured Markdown Meeting Minutes]
   • Executive Summary
   • Key Discussion Points
   • Decisions Made
   • Action Items (Owner + Task)
```

## Key Features
- **Local Open-Weight Inference:** Runs completely offline without paid API dependencies using `openai/whisper-base` for Automatic Speech Recognition (ASR) and `Qwen/Qwen2.5-1.5B-Instruct` for instruction-tuned summarization.
- **Hardware-Aware Precision:** Automatically detects CUDA GPU availability (`torch.cuda.is_available()`) to select half-precision (`torch.float16`) on GPU or full-precision (`torch.float32`) on CPU.
- **Long-Form Audio Chunking:** Uses `chunk_length_s=30` to process multi-minute meeting recordings reliably.

## Tech Stack
- **Language:** Python
- **Deep Learning & Inference:** `torch`, `transformers` (`pipeline`)
- **Models:** `openai/whisper-base`, `Qwen/Qwen2.5-1.5B-Instruct`

## Setup & Usage

```bash
git clone [https://github.com/chuzzy0/Minute-meeting.git](https://github.com/chuzzy0/Minute-meeting.git)
cd Minute-meeting
python3 -m venv .venv && source .venv/bin/activate
pip install torch transformers accelerate python-dotenv

# Place your meeting audio file (e.g., sample_meeting.wav) in the project root
python minutes.py
```

*(Note: Replace `minutes.py` with your main filename if it is named `main.py`.)*
