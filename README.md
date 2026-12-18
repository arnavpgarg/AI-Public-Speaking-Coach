# AI Public Speaking Coach - Setup & Usage Guide

## 🐳 Run It with Docker (Quickest Way)

You only need [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
docker run -p 7860:7860 arnavvgarrg11/ai-public-speaking-coach:latest
```

Then open **http://localhost:7860** and allow **camera and microphone** access.

- The first run downloads the image (a few GB). Later runs start straight away.
- The first start takes **1–2 minutes** while the AI models load. The page waits for them.
- Use a recent **Chrome or Edge**.
- If port 7860 is busy, use another port, for example `-p 7861:7860`, and open http://localhost:7861.
- On Windows PowerShell, run commands one at a time, not joined with `&&`.
- To stop it, press `Ctrl+C` in the terminal.

<details>
<summary>Prefer to build it from source?</summary>

```bash
git clone https://github.com/arnavpgarg/AI-Public-Speaking-Coach.git
cd AI-Public-Speaking-Coach
docker build -t coach .
docker run -p 7860:7860 coach
```

The first build takes a while because it downloads the AI models and libraries.

</details>

## 🎥 Demo

[Watch the demo video](https://youtu.be/W3-noHPxttc)

## ✨ Features

- **Real-time body language analysis:** eye contact, facial expression, hand movement and posture
- **Real-time audio analysis:** tone, pitch, pace and filler words
- **Overall score and grade** for every session
- **Downloadable PDF report** with all scores and areas to improve
- **Past performances:** your last 5 sessions, each with date, duration, key improvements, delete and download

## 🛠 Tech Stack

React · Vite · Tailwind CSS · Flask · Flask-SocketIO · MediaPipe · OpenAI Whisper · librosa · PyTorch · Docker


## 📋 Table of Contents

1. [Quick Start](#quick-start)
2. [System Requirements](#system-requirements)
3. [Installation](#installation)
4. [Project Structure](#project-structure)
5. [Usage Guide](#usage-guide)
6. [Customization](#customization)
7. [Troubleshooting](#troubleshooting)
8. [FAQ](#faq)

---

## 🚀 Quick Start

```bash
# 1. Clone or download the project
git clone https://github.com/yourrepo/ai-speaking-coach.git
cd ai-speaking-coach

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the integrated system
python integrated_coach.py
```

That's it! The system will open your webcam and microphone, and start analyzing your public speaking in real-time.

---

## 💻 System Requirements

### Minimum Requirements

| Component | Specification |
|-----------|---------------|
| **CPU** | Intel i5 / AMD Ryzen 5 (4 cores, 2.5 GHz) |
| **RAM** | 8 GB |
| **Webcam** | 720p @ 30fps |
| **Microphone** | Built-in or USB (16kHz capable) |
| **Storage** | 2 GB free space |
| **OS** | Windows 10, macOS 11, Ubuntu 20.04+ |
| **Python** | 3.8, 3.9, 3.10, or 3.11 |

### Recommended Requirements

| Component | Specification |
|-----------|---------------|
| **CPU** | Intel i7 / AMD Ryzen 7 (8 cores, 3.0+ GHz) |
| **RAM** | 16 GB |
| **Webcam** | 1080p @ 60fps |
| **Microphone** | USB studio microphone |
| **Storage** | 5 GB free space |
| **GPU** | NVIDIA GPU with CUDA (optional, for faster audio processing) |

---

## 🔧 Installation

### Step 1: Install Python

Ensure you have Python 3.8+ installed:

```bash
python --version  # Should show Python 3.8.x or higher
```

If not installed, download from [python.org](https://www.python.org/downloads/)

### Step 2: Platform-Specific Setup

#### macOS

```bash
# Install Homebrew (if not installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install portaudio (required for PyAudio)
brew install portaudio

# Install FFmpeg (required for audio processing)
brew install ffmpeg
```

#### Windows

```bash
# Install chocolatey (if not installed)
# Run PowerShell as Administrator:
Set-ExecutionPolicy Bypass -Scope Process -Force; [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.ServicePointManager]::SecurityProtocol -bor 3072; iex ((New-Object System.Net.WebClient).DownloadString('https://community.chocolatey.org/install.ps1'))

# Install FFmpeg
choco install ffmpeg
```

#### Linux (Ubuntu/Debian)

```bash
# Update package list
sudo apt-get update

# Install audio dependencies
sudo apt-get install -y portaudio19-dev python3-pyaudio python3-dev

# Install FFmpeg
sudo apt-get install -y ffmpeg

# Install build tools (if needed)
sudo apt-get install -y build-essential
```

### Step 3: Create Virtual Environment

```bash
# Create virtual environment
python -m venv speaking_coach_env

# Activate virtual environment
# macOS/Linux:
source speaking_coach_env/bin/activate

# Windows:
speaking_coach_env\Scripts\activate

# Verify activation (should show virtual env name in prompt)
which python  # Should point to virtual env
```

### Step 4: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install all dependencies
pip install -r requirements.txt

# This will install:
# - mediapipe, opencv-python (body language analysis)
# - pyaudio, librosa, whisper, parselmouth (audio analysis)
# - numpy, scipy (numerical computation)
# - torch, transformers (machine learning)
```

**Installation time**: 5-10 minutes depending on internet speed

### Step 5: Verify Installation

```bash
# Run verification script
python -c "
import mediapipe as mp
import cv2
import pyaudio
import librosa
import whisper
import parselmouth
import numpy as np
import scipy
print('✓ All dependencies installed successfully!')
"
```

If you see the success message, you're ready to go!

---

## 📁 Project Structure

```
ai-speaking-coach/
│
├── speaking_coach.py           # Body language analysis model
├── audio_analysis.py           # Verbal communication analysis model
├── integrated_coach.py         # Main integrated system
│
├── requirements.txt            # Python dependencies
├── SETUP_AND_USAGE_GUIDE.md   # This file
├── TECHNICAL_DOCUMENTATION.md # Detailed technical docs
│
├── models/                     # Pre-trained models (auto-downloaded)
│   ├── whisper_tiny/
│   └── mediapipe_models/
│
├── outputs/                    # Generated reports and logs
│   ├── reports/
│   └── logs/
│
├── tests/                      # Unit tests
│   ├── test_body_language.py
│   └── test_audio_analysis.py
│
└── examples/                   # Example scripts
    ├── body_language_only.py
    ├── audio_only.py
    └── custom_analysis.py
```

---

## 📖 Usage Guide

### Running the Integrated System

```bash
# Activate virtual environment
source speaking_coach_env/bin/activate

# Run the integrated coach
python integrated_coach.py
```

**What happens**:
1. System initializes both body language and audio analysis models
2. Webcam and microphone access requested (allow permissions)
3. Real-time analysis begins
4. Video window shows:
   - Annotated video feed with landmarks
   - Body language scores (left overlay)
   - Verbal communication scores (right overlay)
   - Combined overall score (bottom center)

### Keyboard Controls

| Key | Action |
|-----|--------|
| `q` | Quit session and show final report |
| `r` | Print detailed real-time report to console |
| `s` | Save current session report to file |
| `ESC` | Emergency stop |

### Running Body Language Analysis Only

```bash
python speaking_coach.py
```

This runs only the visual analysis without audio capture.

### Running Audio Analysis Only

```bash
python audio_analysis.py
```

This runs only the verbal analysis without video.

---

## 🎯 Understanding the Scores

### Body Language Analysis (50% of combined score)

**Eye Contact (30%)**
- Tracks gaze direction using iris landmarks
- Optimal: 60-70% direct eye contact
- Score interpretation:
  - 8-10: Excellent, natural engagement
  - 5-7: Adequate, room for improvement
  - 0-4: Poor, needs significant work

**Facial Expression (25%)**
- Analyzes smile, eyebrow movement, expression variance
- Looks for natural, animated expressions
- Score interpretation:
  - 8-10: Excellent, engaging expressions
  - 5-7: Good, but could be more animated
  - 0-4: Frozen or tense face

**Hand Movement (20%)**
- Tracks hand gestures and movement patterns
- Optimal: 2-3 purposeful gestures per minute
- Score interpretation:
  - 8-10: Excellent, natural gestures
  - 5-7: Good, but could be more purposeful
  - 0-4: Too much fidgeting or too static

**Posture (25%)**
- Monitors shoulder alignment and spine angle
- Looks for upright, confident posture
- Score interpretation:
  - 8-10: Excellent, confident stance
  - 5-7: Good, but could be more upright
  - 0-4: Slouching or asymmetric

### Verbal Communication Analysis (50% of combined score)

**Tone (25%)**
- Analyzes vocal warmth, clarity, and confidence
- Examines frequency distribution and HNR
- Score interpretation:
  - 8-10: Excellent, clear and warm voice
  - 5-7: Good, but could project more confidence
  - 0-4: Lacks clarity or warmth

**Pitch (25%)**
- Measures fundamental frequency variation
- Optimal: Natural variation (CV: 0.08-0.20)
- Score interpretation:
  - 8-10: Excellent, natural intonation
  - 5-7: Good, but somewhat monotonous
  - 0-4: Very monotonous or over-modulated

**Pace (25%)**
- Calculates words per minute
- Optimal: 140-160 WPM
- Score interpretation:
  - 8-10: Excellent, optimal pace
  - 5-7: Good, but slightly too fast/slow
  - 0-4: Much too fast or too slow

**Filler Words (25%)**
- Detects "um", "uh", "like", etc.
- Optimal: <2 fillers per minute
- Score interpretation:
  - 8-10: Excellent, minimal fillers
  - 5-7: Some fillers, but acceptable
  - 0-4: Excessive filler words

### Combined Overall Score

- **Grade A+ (9.0-10.0)**: Professional-level presentation
- **Grade A (8.5-8.9)**: Excellent, very polished
- **Grade A- (8.0-8.4)**: Very good, strong presenter
- **Grade B+ (7.5-7.9)**: Good, competent with polish
- **Grade B (7.0-7.4)**: Above average, solid skills
- **Grade B- (6.5-6.9)**: Satisfactory, room for growth
- **Grade C+ (6.0-6.4)**: Fair, noticeable issues
- **Grade C (5.0-5.9)**: Adequate, needs practice
- **Grade D (0.0-4.9)**: Needs significant improvement

---

## ⚙️ Customization

### Adjusting Scoring Weights

Edit the weights in `integrated_coach.py`:

```python
# Change domain weights (must sum to 1.0)
self.combined_weights = {
    'body_language': 0.60,  # Increase body language importance
    'verbal': 0.40          # Decrease verbal importance
}
```

Edit parameter weights in `speaking_coach.py`:

```python
self.weights = {
    'eye_contact': 0.40,        # Increase eye contact importance
    'facial_expression': 0.25,
    'hand_movement': 0.15,      # Decrease hand movement
    'posture': 0.20
}
```

### Changing Filler Words Dictionary

Edit `audio_analysis.py`:

```python
FILLER_WORDS = {
    'um', 'uh', 'er', 'ah', 'like',
    # Add custom fillers
    'basically', 'actually', 'literally',
    # Add language-specific fillers
    'donc', 'alors', 'euh'  # French
}
```

### Adjusting Audio Chunk Duration

```python
# In audio_analysis.py __init__
self.chunk_duration = 5.0  # Increase to 5 seconds for more stable analysis
```

### Modifying Video Resolution

```python
# In integrated_coach.py start_session
self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)   # 1080p
self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
```

---

## 🔍 Troubleshooting

### Issue: "No module named 'pyaudio'"

**Solution (macOS)**:
```bash
brew install portaudio
pip install pyaudio
```

**Solution (Windows)**:
```bash
pip install pipwin
pipwin install pyaudio
```

**Solution (Linux)**:
```bash
sudo apt-get install portaudio19-dev
pip install pyaudio
```

### Issue: "Camera not accessible" or "Permission denied"

**Solution**:
1. Check system permissions (Settings → Privacy → Camera)
2. Grant Python/Terminal camera access
3. Restart terminal and try again
4. Try different camera index:
   ```python
   self.cap = cv2.VideoCapture(1)  # Try 0, 1, 2, etc.
   ```

### Issue: Whisper model download fails

**Solution**:
```bash
# Download manually
import whisper
model = whisper.load_model("tiny", download_root="./models")
```

### Issue: Low FPS / Laggy video

**Solutions**:
1. Lower video resolution
2. Use MediaPipe complexity 0 (faster but less accurate)
3. Close other applications
4. Disable audio analysis temporarily:
   ```python
   # Set audio_enabled = False
   ```

### Issue: Audio transcription not working

**Solutions**:
1. Check microphone permissions
2. Test microphone in system settings
3. Verify PyAudio installation:
   ```python
   import pyaudio
   p = pyaudio.PyAudio()
   print(p.get_device_count())  # Should show >0
   ```
4. Use different microphone:
   ```python
   # List devices
   for i in range(p.get_device_count()):
       print(p.get_device_info_by_index(i))
   ```

### Issue: "CUDA out of memory" (if using GPU)

**Solution**:
```bash
# Use CPU instead
export CUDA_VISIBLE_DEVICES=""
python integrated_coach.py
```

---

## ❓ FAQ

### Q: How much data does this system store?

**A**: The system does NOT store any video or audio data permanently. All processing is done in real-time in memory. Only text reports are saved if you press 's'.

### Q: Can I use this for remote presentations (Zoom, Teams)?

**A**: Not directly, but you can use virtual camera software (OBS, ManyCam) to pipe the output into video conferencing apps.

### Q: Does this work with pre-recorded videos?

**A**: Yes! Modify the code to read from video file:
```python
cap = cv2.VideoCapture('path/to/video.mp4')
```

### Q: Can I analyze multiple people simultaneously?

**A**: The current version analyzes one person. Multi-person support requires modifications to the face/pose detection logic.

### Q: How accurate is the pitch analysis?

**A**: Pitch analysis using Praat (Parselmouth) is research-grade accurate (±1-2 Hz). It's used in phonetics research worldwide.

### Q: Can I export results to CSV/JSON?

**A**: Yes! Add this to `integrated_coach.py`:
```python
import json

def export_to_json(self, metrics, filename):
    data = {
        'combined_score': metrics.combined_overall_score,
        'body_language': {
            'eye_contact': metrics.body_language.eye_contact_score,
            # ... add all fields
        }
    }
    with open(filename, 'w') as f:
        json.dump(data, f, indent=2)
```

### Q: Does this work offline?

**A**: Yes! After the first run, all models are cached locally. No internet required after initial setup.

### Q: Can I train this on my own speaking style?

**A**: The current version uses fixed thresholds. For personalized calibration, you'd need to add a calibration phase that learns your baseline parameters.

---

## 📊 Performance Tips

### For Best Results

1. **Lighting**: Ensure good, even lighting on your face
2. **Background**: Use a clean, non-distracting background
3. **Distance**: Position yourself 2-4 feet from the camera
4. **Framing**: Show from waist up (for full body language analysis)
5. **Audio**: Use external microphone for better verbal analysis
6. **Environment**: Quiet room with minimal echo
7. **Practice**: Run multiple sessions to track improvement

### Optimizing Performance

```python
# Lower video resolution for speed
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Use faster Whisper model (less accurate)
whisper_model = whisper.load_model("tiny")  # tiny < base < small < medium < large

# Reduce MediaPipe complexity
pose = mp.solutions.pose.Pose(model_complexity=0)  # 0 < 1 < 2
```

---

Happy practicing! 🎤📊
