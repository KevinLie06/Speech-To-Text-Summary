# Speech-To-Text Summary

Aplikasi asisten perkuliahan berbasis web menggunakan **FastAPI** dan **OpenAI Whisper** (*pre-trained*, non-INT8) untuk melakukan transkripsi ucapan menjadi teks baik dari **file audio/video** maupun **rekaman suara langsung (*real-time*)**, dilengkapi fitur **ringkasan otomatis** di akhir sesi.

## Fitur Utama

- **Upload File Audio & Video:** Mengekstrak trek audio dari berbagai format media (`.wav`, `.mp3`, `.m4a`, `.mp4`, `.mkv`, `.webm`) melalui **FFmpeg** ke format standar `16 kHz` mono sebelum ditranskripsi oleh Whisper.
- **Rekam Real-Time Pembicaraan Dosen:** Merekam audio mikrofon langsung dari *browser* melalui WebSocket (`/ws/realtime`) dan menampilkan hasil transkripsi secara bertahap.
- **Ringkasan di Akhir Sesi:** Meringkas poin-poin penting dari keseluruhan *transcript* tanpa memuat model tambahan ke memori.
- **Efisien Memori:** Menggunakan satu instance model Whisper (`base` atau `tiny`) yang dimuat sekali saat *startup*.

## Struktur Proyek

```text
Speech-To-Text-Summary/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
└── app/
    ├── __init__.py
    ├── config.py
    ├── audio_utils.py
    ├── summarizer.py
    └── main.py

Prasyarat
Python 3.10+

FFmpeg terpasang dan tersedia di PATH sistem

Instalasi & Menjalankan Aplikasi
1. Aktifkan virtual environment dan pasang dependensi:
    pip install -r requirements.txt

2. Siapkan konfigurasi lingkungan:
    cp .env.example .env
Sesuaikan WHISPER_MODEL (tiny atau base) pada file .env sesuai kapasitas RAM/GPU perangkat.

3. Jalankan server FastAPI:
    uvicorn app.main:app --host 0.0.0.0 --port 8001 

---

### 3. Perintah PowerShell untuk Merapikan & Memverifikasi Sebelum Push

Jalankan perintah berikut di direktori proyek Anda (`C:\KULIAH\SEMESTER 5\SPEECH RECOGNITION\LEC\RealTime_STT_Conformers`) untuk membuat file `.gitignore`, `.env.example`, `requirements.txt`, dan mengecek daftar file yang akan ter-track Git:

```powershell
# 1. Buat .gitignore
@"
__pycache__/
*.py[cod]
*$py.class
*.egg-info/
.pytest_cache/
.env
.venv/
venv/
env/
models/
*.onnx
*.pt
*.bin
*.tar.bz2
*.zip
*.wav
*.mp3
*.m4a
*.ogg
*.mp4
*.mkv
*.webm
.vscode/
.idea/
.DS_Store
Thumbs.db
"@ | Out-File -FilePath .gitignore -Encoding utf8

# 2. Buat .env.example
@"
WHISPER_MODEL=base
WHISPER_LANGUAGE=
SAMPLE_RATE=16000
REALTIME_BUFFER_SECONDS=3.5
"@ | Out-File -FilePath .env.example -Encoding utf8

# 3. Buat requirements.txt
@"
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
python-dotenv>=1.0.0
python-multipart>=0.0.9
numpy==1.23.5
openai-whisper>=20231117
torch>=2.0.0
"@ | Out-File -FilePath requirements.txt -Encoding utf8

# 4. Bersihkan file lama dari arsitektur sherpa-onnx jika masih ada
Remove-Item -Path "app\asr_engine.py", "app\vad_filter.py", "client_test.py" -ErrorAction SilentlyContinue