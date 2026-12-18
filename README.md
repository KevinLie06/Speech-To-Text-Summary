# Speech-To-Text-Summary

A web-based Speech-to-Text and AI Summarization application designed to help students convert lectures, audio recordings, and video files into readable text and structured study notes.

The application supports audio/video transcription, real-time microphone transcription, and automatic summarization using AI.

## Features

- **Audio & Video Transcription** â€” Upload audio or video files and convert speech into text.
- **Real-Time Speech Recognition** â€” Transcribe speech directly from your microphone.
- **AI-Powered Summarization** â€” Convert long transcripts into concise summaries and key points.
- **Indonesian Language Support** â€” Configured for Indonesian speech recognition by default.
- **Transcript Management** â€” View, copy, and download transcription results.
- **Performance Benchmarking** â€” Evaluate speech recognition performance using Word Error Rate (WER), inference time, and Real-Time Factor (RTF).

## Tech Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Speech Recognition | Faster-Whisper |
| ASR Model | Whisper Base (default) |
| Real-Time Communication | WebSocket |
| Audio Processing | FFmpeg, NumPy |
| AI Summarization | Gemini API or OpenAI API (text only; optional) |
| Frontend | HTML, CSS, JavaScript |
| Evaluation | WER, RTF, Inference Time |

## Project Structure

```text
Speech-To-Text-Summary/
â”‚
â”œâ”€â”€ app/
â”‚   â”œâ”€â”€ __init__.py
â”‚   â”œâ”€â”€ main.py
â”‚   â”œâ”€â”€ config.py
â”‚   â”œâ”€â”€ routes.py
â”‚   â”œâ”€â”€ realtime.py
â”‚   â”œâ”€â”€ audio_utils.py
â”‚   â”œâ”€â”€ whisper_engine.py
â”‚   â”œâ”€â”€ summarizer.py
â”‚   â”‚
â”‚   â”œâ”€â”€ static/
â”‚   â”‚   â””â”€â”€ index.html
â”‚   â”‚
â”‚   â””â”€â”€ scripts/
â”‚       â”œâ”€â”€ benchmark_models.py
â”‚       â”œâ”€â”€ benchmark_realtime.py
â”‚       â””â”€â”€ make_noisy_audio.py
â”‚
â”œâ”€â”€ test_audio/
â”‚   â”œâ”€â”€ test_01.wav
â”‚   â”œâ”€â”€ test_02.wav
â”‚   â””â”€â”€ test_03.wav
â”‚
â”œâ”€â”€ .env.example
â”œâ”€â”€ .gitignore
â””â”€â”€ README.md
```

*The structure above describes the main application files. Additional files may be present depending on the repository version.*

## Requirements

Before installing the project, make sure you have:

- Python 3.10 or newer
- Git
- FFmpeg
- Internet connection for downloading the Whisper model and installing dependencies
- Gemini or OpenAI API key (optional, only for AI-generated summaries; speech recognition always runs locally)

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

Install all required packages (including `jiwer` for WER evaluation):

```bash
python -m pip install -r requirements.txt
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
REALTIME_CHUNK_SECONDS=4.0
REALTIME_OVERLAP_SECONDS=0.4
REALTIME_PARTIAL_SECONDS=1.5
REALTIME_VAD=true

# Upload Configuration
MAX_UPLOAD_MB=500

# Summarization provider: auto | gemini | openai | extractive
SUMMARY_PROVIDER=auto
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_REASONING_EFFORT=low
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
| `REALTIME_CHUNK_SECONDS` | Duration of each final real-time window | `4.0` |
| `REALTIME_OVERLAP_SECONDS` | Overlap between audio chunks | `0.4` |
| `REALTIME_PARTIAL_SECONDS` | Interval of partial (interim) results between final results; `0` disables | `1.5` |
| `REALTIME_VAD` | Silero VAD in the real-time path to suppress hallucinations on silence | `true` |
| `MAX_UPLOAD_MB` | Maximum upload size in MB | `500` |
| `SUMMARY_PROVIDER` | `auto` uses Gemini if `GEMINI_API_KEY` is set, then OpenAI, then the local extractive summary | `auto` |
| `GEMINI_API_KEY` | Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) | Optional |
| `GEMINI_MODEL` | Gemini summarization model | `gemini-3.5-flash-lite` |
| `GEMINI_REASONING_EFFORT` | Gemini thinking level: `none`, `minimal`, `low`, `medium`, `high`, or empty for the model default (`none` only for 2.5 models) | `low` |
| `OPENAI_API_KEY` | OpenAI API key | Optional |
| `OPENAI_MODEL` | OpenAI summarization model | `gpt-4.1-mini` |
| `SUMMARY_MAX_CHARS_PER_CHUNK` | Maximum transcript characters per chunk | `14000` |
| `SUMMARY_MAX_CHUNKS` | Maximum summarization chunks | `12` |

**Note:** If no API key is configured, the application uses its fallback extractive summarization method. Gemini is called through its [OpenAI-compatible endpoint](https://ai.google.dev/gemini-api/docs/openai) with the existing `openai` package. Only the transcript text is sent to the summarization API; audio never leaves the machine. Restart the server after changing `.env`.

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

The `test_audio/` folder is not created automatically. Put your own `.wav` files there (or change the paths in the manifest). `.gitignore` ignores audio files by default but keeps `test_audio/*.wav` trackable. If a file in the manifest is missing, the benchmark stops and lists which ones.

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

### Two-Pass Transcription

Live transcription uses a light model (`ASR_MODEL=base`) so text appears while the user speaks. The live audio of each session is also saved to a temporary file. After **Stop**, the whole recording is transcribed again with a more accurate model (`REFINE_MODEL=small`) in file mode (beam 3, VAD, full context instead of 4-second windows), and the result replaces the live text. The UI shows progress, lets the user cancel or pick another model (`REFINE_MODELS`), and can switch between the live and refined versions.

| Variable | Description | Default |
|---|---|---|
| `REFINE_ENABLED` | Enable two-pass refinement | `true` |
| `REFINE_AUTO` | Start refinement automatically after Stop | `true` |
| `REFINE_MODEL` | Default refinement model | `small` |
| `REFINE_MODELS` | Models the user may choose (allow-list) | `small,large-v3-turbo` |
| `REFINE_MAX_RECORDINGS` | Number of recent recordings kept for refinement | `5` |

Refinement runs one job at a time on the same CPU, so it slows down a live session that starts meanwhile; starting a new recording cancels a running refinement. On a 4-core Ryzen 3 5300U, `small` took about 2.2Ã— the audio duration and `large-v3-turbo` about 12Ã—. Recordings are deleted when the server stops. The accuracy of the second pass equals file mode, so measure it with `benchmark_models.py --models small`.

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/refine` | Start refinement `{recording_id, model}` |
| GET | `/api/refine/{job_id}` | Job status, progress, and refined text |
| DELETE | `/api/refine/{job_id}` | Cancel a job |

### Real-Time Pipeline Benchmark

`benchmark_models.py` evaluates file mode (beam 3, whole file at once). To evaluate what users actually see during live transcription, use `benchmark_realtime.py`. It runs the same `RealtimeTranscriber` as `/ws/realtime` (4096-sample packets, windows, partial results, overlap removal) and reports WER, CER, substitutions/deletions/insertions, RTF, latency (mean/p50/p95) of final and partial results, and the most frequent errors.

```powershell
python -m app.scripts.benchmark_realtime --manifest app/scripts/test_manifest.json
python -m app.scripts.benchmark_realtime --manifest app/scripts/test_manifest.json --chunk-seconds 2.5 --partial-seconds 0 --no-vad
```

Latency is simulated with a virtual clock of a single-threaded server: a packet is processed after it arrives and after the previous inference finishes, and latency = time the result is ready âˆ’ time its last audio arrived. Network and browser capture buffering (~256 ms) are not included.

**Experimental conditions.** Add an optional `condition` field to each manifest entry (default `baseline`), e.g. `clean`, `noise`, `fast_speech`, `different_speaker`. Results are grouped per condition. To create a background-noise condition from your clean recordings:

```powershell
python -m app.scripts.make_noisy_audio --manifest app/scripts/test_manifest.json --snr 20 10 5
python -m app.scripts.make_noisy_audio --manifest app/scripts/test_manifest.json --snr 10 --noise-file noise/classroom.wav
python -m app.scripts.benchmark_realtime --manifest app/scripts/test_manifest_with_noise.json
```

**Choosing chunk size.** Whisper pads every call to a 30-second window, so each call costs roughly the same regardless of chunk length (~1.8â€“2.5 s for `base` on a 4-core Ryzen 3 5300U). With short chunks the server falls behind (RTF > 1), latency grows over time, and accuracy drops. Re-run the benchmark on your own hardware before changing the defaults.

**Live latency log.** During live transcription the UI shows the latest and average latency and inference time. Use *Download latency log (.csv)* after a session (e.g. during user testing) to keep the measurements as evidence.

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
      / Total Reference Words Ã— 100%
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

### AI Summarization Not Working

- Restart the server after editing `.env`; settings are read only at startup.
- Check that `GEMINI_API_KEY` or `OPENAI_API_KEY` is set and valid. The summary info line shows the provider that was used.
- `429 ... no credits remaining` from OpenAI means the API account has no balance (API billing is separate from ChatGPT subscriptions). Add credits or use Gemini.
- If Gemini returns 404 (`model ... is no longer available to new users`), set `GEMINI_MODEL` to a current model such as `gemini-3.5-flash-lite`. A 503 `high demand` error is temporary; retry later or pick another model.

## Notes

- The default configuration uses CPU and INT8 computation.
- The first model initialization may take additional time.
- Real-time transcription performance depends on CPU capability, chunk size, and audio conditions.
- Uploaded files are streamed to a temporary file and decoded by FFmpeg from disk (the temporary file is deleted afterwards), so large files and MP4/M4A/MOV files whose metadata is stored at the end of the file are supported.
- Microphone capture uses an `AudioWorklet`, which requires a modern browser and `localhost` or HTTPS.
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

Computer Science â€” Intelligent Systems

GitHub: [KevinLie06](https://github.com/KevinLie06)

Project Repository: [Speech-To-Text-Summary](https://github.com/KevinLie06/Speech-To-Text-Summary)
