# Speech-To-Text-Summary

A web-based Speech-to-Text and AI Summarization application designed to help students convert lectures, audio recordings, and video files into readable text and structured study notes.

The application supports audio/video transcription, real-time microphone transcription, and automatic summarization using AI.

## Features

- **Audio & Video Transcription** — Upload audio or video files and convert speech into text.
- **Real-Time Speech Recognition** — Transcribe speech directly from your microphone.
- **AI-Powered Summarization** — Convert long transcripts into concise summaries and key points.
- **Indonesian Language Support** — Configured for Indonesian speech recognition by default.
- **Transcript Management** — View, copy, and download transcription results.
- **Performance Benchmarking** — Evaluate speech recognition performance using Word Error Rate (WER), inference time, and Real-Time Factor (RTF).

## Tech Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Speech Recognition | Faster-Whisper |
| ASR Model | Whisper Base (default) |
| Real-Time Communication | WebSocket |
| Audio Processing | FFmpeg, NumPy |
| AI Summarization | OpenAI API |
| Frontend | HTML, CSS, JavaScript |
| Evaluation | WER, RTF, Inference Time |

## Project Structure

```text
Speech-To-Text-Summary/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── routes.py
│   ├── audio_utils.py
│   ├── whisper_engine.py
│   ├── summarizer.py
│   │
│   ├── static/
│   │   └── index.html
│   │
│   └── scripts/
│       └── benchmark_models.py
│
├── test_audio/
│   ├── test_01.wav
│   ├── test_02.wav
│   └── test_03.wav
│
├── .env.example
├── .gitignore
└── README.md
```

*The structure above describes the main application files. Additional files may be present depending on the repository version.*

## Requirements

Before installing the project, make sure you have:

- Python 3.10 or newer
- Git
- FFmpeg
- Internet connection for downloading the Whisper model and installing dependencies
- OpenAI API key (optional, required for OpenAI-powered summarization)

### 1. Install FFmpeg

FFmpeg is required to decode audio and video files into the format used by the speech recognition model.

**Windows**

Using Winget:

```powershell
winget install Gyan.FFmpeg
```

After installation, restart your terminal and verify:

```powershell
ffmpeg -version
```

**Linux (Ubuntu/Debian)**

```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS**

```bash
brew install ffmpeg
```

## Installation

### 2. Clone the Repository

Open your terminal and clone the repository:

```bash
git clone https://github.com/KevinLie06/Speech-To-Text-Summary.git
```

Navigate into the project directory:

```bash
cd Speech-To-Text-Summary
```

### 3. Create a Python Virtual Environment

Creating a virtual environment helps isolate project dependencies from other Python projects.

**Windows (PowerShell)**

```powershell
python -m venv venv
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, you can use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required packages:

```bash
python -m pip install numpy faster-whisper fastapi "uvicorn[standard]" python-multipart openai python-dotenv
```

For WER evaluation, install:

```bash
python -m pip install jiwer
```

## Configuration

### 5. Configure Environment Variables

Create a `.env` file in the project root directory.

Copy the contents of `.env.example` into `.env`.

**Windows:**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**

```bash
cp .env.example .env
```

Edit the `.env` file:

```env
# Speech Recognition Configuration
ASR_MODEL=base
ASR_DEVICE=cpu
ASR_COMPUTE_TYPE=int8
ASR_LANGUAGE=id
ASR_CPU_THREADS=4

# Audio Configuration
SAMPLE_RATE=16000

# Real-Time Configuration
REALTIME_CHUNK_SECONDS=2.5
REALTIME_OVERLAP_SECONDS=0.4

# Upload Configuration
MAX_UPLOAD_MB=500

# OpenAI Configuration
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4.1-mini

# Summarization Configuration
SUMMARY_MAX_CHARS_PER_CHUNK=14000
SUMMARY_MAX_CHUNKS=12
```

### Configuration Explanation

| Variable | Description | Default |
|---|---|---|
| `ASR_MODEL` | Whisper model size | `base` |
| `ASR_DEVICE` | Processing device | `cpu` |
| `ASR_COMPUTE_TYPE` | Model computation type | `int8` |
| `ASR_LANGUAGE` | Recognition language | `id` |
| `ASR_CPU_THREADS` | CPU threads used by the model | `4` |
| `SAMPLE_RATE` | Audio sample rate | `16000` |
| `REALTIME_CHUNK_SECONDS` | Duration of each real-time audio chunk | `2.5` |
| `REALTIME_OVERLAP_SECONDS` | Overlap between audio chunks | `0.4` |
| `MAX_UPLOAD_MB` | Maximum upload size in MB | `500` |
| `OPENAI_API_KEY` | OpenAI API key | Optional |
| `OPENAI_MODEL` | OpenAI summarization model | `gpt-4.1-mini` |
| `SUMMARY_MAX_CHARS_PER_CHUNK` | Maximum transcript characters per chunk | `14000` |
| `SUMMARY_MAX_CHUNKS` | Maximum summarization chunks | `12` |

**Note:** If `OPENAI_API_KEY` is not configured, the application can use its fallback extractive summarization method. AI-powered summarization through OpenAI requires a valid API key.

Never commit your `.env` file or expose your API key publicly.

## Running the Application

### 6. Start the FastAPI Server

Make sure your virtual environment is activated and your terminal is in the project root directory.

Run:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

Once the server starts, open your browser:

**Application:**

http://127.0.0.1:8001

**API Documentation:**

http://127.0.0.1:8001/docs

**Health Check:**

http://127.0.0.1:8001/health

The first startup may take longer because Faster-Whisper needs to download the selected model if it is not already available locally.

To stop the server, press:

```text
CTRL + C
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Main application interface |
| GET | `/health` | Check application and model status |
| POST | `/api/transcribe-file` | Transcribe uploaded audio/video |
| POST | `/api/summarize` | Generate a summary from a transcript |
| WebSocket | `/ws/realtime` | Real-time microphone transcription |

## Speech Recognition Benchmark

The project includes a benchmark script to evaluate speech recognition performance.

The benchmark measures:

- Word Error Rate (WER)
- Model loading time
- Audio duration
- Inference time
- Real-Time Factor (RTF)
- Processing speed

### 1. Prepare the Test Dataset

Create a JSON manifest containing audio paths and their corresponding reference transcripts.

Example: `app/scripts/test_manifest.json`

```json
[
    {
        "audio_path": "test_audio/test_01.wav",
        "reference": "This is the original reference transcript"
    },
    {
        "audio_path": "test_audio/test_02.wav",
        "reference": "Another example of the original spoken sentence"
    }
]
```

The reference transcript must accurately represent what was actually spoken in the audio.

Audio paths are interpreted relative to the directory from which the benchmark command is executed (normally the project root).

### 2. Run the Benchmark

Evaluate the Base model:

```powershell
python -m app.scripts.benchmark_models --manifest app/scripts/test_manifest.json --models base --out app/scripts/benchmark_result.json
```

Compare Base and Small models:

```powershell
python -m app.scripts.benchmark_models --manifest app/scripts/test_manifest.json --models base small --out app/scripts/benchmark_result.json
```

The benchmark results will be saved automatically as:

```text
app/scripts/benchmark_result.json
```

### 3. Evaluation Metrics

| Metric | Description |
|---|---|
| WER (%) | Percentage of word recognition errors compared to the reference transcript |
| RTF | Ratio between inference time and audio duration |
| Speed (x) | How many times faster the model processes audio compared to real-time duration |
| Load Time | Time required to initialize the model |
| Inference Time | Time required to transcribe the audio |

**WER Formula:**

```text
WER = (Substitutions + Deletions + Insertions)
      / Total Reference Words × 100%
```

**RTF Formula:**

```text
RTF = Total Inference Time / Total Audio Duration
```

An RTF below 1 indicates that the model processes audio faster than its actual playback duration.

### 4. Preliminary Benchmark Result

The following result was obtained using Faster-Whisper Base on CPU with INT8 computation.

| Metric | Result |
|---|---:|
| Model | Base |
| Device | CPU |
| Compute Type | INT8 |
| Test Samples | 3 |
| Total Audio Duration | 16.68 seconds |
| Model Loading Time | 2.21 seconds |
| Inference Time | 3.93 seconds |
| RTF | 0.236 |
| Processing Speed | 4.24x |
| WER | 23.33% |

**Important:** This is a preliminary result based on only three audio samples. It should not be treated as a definitive evaluation of model accuracy. A larger and more diverse test dataset is needed for a more reliable evaluation.

## Troubleshooting

### FFmpeg Not Found

Verify that FFmpeg is installed:

```powershell
ffmpeg -version
```

If the command is not recognized, add the FFmpeg `bin` directory to your system PATH and restart the terminal.

### Uvicorn Not Recognized

Use Python to execute Uvicorn:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

### Microphone Not Working

- Allow microphone access in your browser.
- Use `localhost` or `127.0.0.1` for local development.
- Make sure no other application is exclusively using the microphone.
- Check the browser console for permission or WebSocket errors.

### Model Download or Loading Issues

Make sure you have an active internet connection during the first model download. Also ensure that your machine has sufficient memory and storage.

### OpenAI Summarization Not Working

Check that `OPENAI_API_KEY` is correctly configured in your `.env` file and that the API key is valid.

## Notes

- The default configuration uses CPU and INT8 computation.
- The first model initialization may take additional time.
- Real-time transcription performance depends on CPU capability, chunk size, and audio conditions.
- WER evaluation requires accurate reference transcripts.
- Real-time WER and file-based WER should be evaluated separately because their transcription pipelines and decoding configurations differ.

## Future Improvements

- Real-time WER and latency benchmarking.
- Improved chunk processing and transcription stability.
- Audio preprocessing and noise reduction.
- Support for additional languages.
- Improved summarization and structured lecture notes.
- GPU acceleration support.

## Author

**Yohanes Kevin Lie**

Computer Science — Intelligent Systems

GitHub: [KevinLie06](https://github.com/KevinLie06)

Project Repository: [Speech-To-Text-Summary](https://github.com/KevinLie06/Speech-To-Text-Summary)
