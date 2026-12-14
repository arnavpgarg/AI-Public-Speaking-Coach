import numpy as np
import librosa
import wave
from collections import deque
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
import time
import threading
import queue
import re
from scipy import signal
from scipy.stats import zscore

try:
    import parselmouth
    from parselmouth.praat import call
    PARSELMOUTH_AVAILABLE = True
except ImportError:
    PARSELMOUTH_AVAILABLE = False
    print("Warning: parselmouth not available. Pitch analysis will be limited.")

try:
    import torch
except ImportError:
    torch = None

try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    print("Warning: whisper not available. Using basic transcription.")


# Speech-gate and Whisper filtering thresholds
SPEECH_MIN_RMS = 0.005
INITIAL_NOISE_FLOOR_RMS = 0.003
ADAPTIVE_NOISE_ALPHA = 0.05
ADAPTIVE_NOISE_SNR_RATIO = 2.2
SPEECH_BAND_LOW_HZ = 180.0
SPEECH_BAND_HIGH_HZ = 3400.0
MIN_SPEECH_BAND_RATIO = 0.35
MIN_VOICED_PITCH_FRACTION = 0.12
VOICED_PITCH_MIN_HZ = 75.0
VOICED_PITCH_MAX_HZ = 400.0

WHISPER_MIN_INTERVAL_SECONDS = 1.0
WHISPER_MAX_NO_SPEECH_PROB = 0.6
WHISPER_MIN_AVG_LOGPROB = -1.0
WHISPER_MAX_COMPRESSION_RATIO = 2.4


@dataclass
class VerbalMetrics:
    """Container for verbal communication analysis metrics"""
    tone_score: float
    pitch_score: float
    filler_words_score: float
    pace_score: float
    overall_score: float
    feedback: Dict[str, str]
    detected_fillers: List[str]
    speech_rate: float  # words per minute
    avg_pitch: float  # Hz
    pitch_variance: float


class AudioAnalysisModel:
    """
    Main model class for analyzing verbal communication in real-time.
    """
    
    # Filler words to detect (can be expanded)
    FILLER_WORDS = {
        'um', 'uh', 'er', 'ah', 'like', 'you know', 'so', 'basically',
        'actually', 'literally', 'right', 'okay', 'well', 'hmm', 'mhm',
        'kind of', 'sort of', 'i mean', 'you see'
    }
    
    # Optimal ranges based on public speaking research
    OPTIMAL_PITCH_RANGE = (85, 255)  # Hz (male: 85-180, female: 165-255)
    OPTIMAL_PACE_RANGE = (140, 160)  # words per minute
    MAX_FILLER_RATE = 2.0  # fillers per minute
    
    def __init__(self, 
                 sample_rate: int = 16000,
                 chunk_duration: float = 0.5,
                 buffer_size: int = 1):
        """
        Initialize the audio analysis model.
        
        Args:
            sample_rate: Audio sampling rate (Hz)
            chunk_duration: Duration of audio chunks for analysis (seconds)
            buffer_size: Number of chunks to maintain for temporal analysis
        """
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.chunk_samples = int(sample_rate * chunk_duration)
        
        # Audio buffer for processing (1s step) and rolling context window (up to 3s)
        self.audio_buffer = np.array([], dtype=np.float32)
        self.rolling_audio = np.array([], dtype=np.float32)
        self.max_rolling_samples = int(sample_rate * 3.0)
        
        # Temporal buffers for smoothing
        self.pitch_buffer = deque(maxlen=buffer_size)
        self.pace_buffer = deque(maxlen=buffer_size)
        self.tone_buffer = deque(maxlen=buffer_size)
        self.filler_buffer = deque(maxlen=buffer_size)
        
        # Transcription history
        self.transcription_history = []
        self.total_words = 0
        self.total_fillers = 0
        self._prev_words: List[str] = []
        self.noise_floor_rms = INITIAL_NOISE_FLOOR_RMS
        self._last_whisper_at = 0.0
        self._last_transcription = ""
        
        # Performance tracking
        self.analysis_count = 0
        self.start_time = time.time()
        
        # Scoring weights
        self.weights = {
            'tone': 0.25,
            'pitch': 0.25,
            'filler_words': 0.25,
            'pace': 0.25
        }
        
        # Initialize Whisper model (lightweight version for real-time)
        self.whisper_device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        self.whisper_fp16 = (self.whisper_device == "cuda")
        if WHISPER_AVAILABLE:
            print(f"Loading Whisper model (tiny) on {self.whisper_device}...")
            self.whisper_model = whisper.load_model("tiny", device=self.whisper_device)
            # Warm up PyTorch/Whisper once at preload so the first live speech chunk is fast
            try:
                self.whisper_model.transcribe(
                    np.zeros(8000, dtype=np.float32),
                    language='en',
                    fp16=self.whisper_fp16,
                    condition_on_previous_text=False,
                    verbose=None
                )
            except Exception:
                pass
            print(f"Whisper model loaded successfully ({self.whisper_device})")
        else:
            self.whisper_model = None

        # Warm up librosa/numba JIT and parselmouth once at preload so the first live step is < 1s
        try:
            warmup_sig = 0.05 * np.sin(2 * np.pi * 200 * np.arange(8000) / self.sample_rate).astype(np.float32)
            self._analyze_tone(warmup_sig)
            self._analyze_pitch(warmup_sig)
            self._clear_score_buffers()
        except Exception:
            pass
    
    
    def reset_session(self):
        """Reset all counters and buffers for a new session"""
        self.audio_buffer = np.array([], dtype=np.float32)
        self.rolling_audio = np.array([], dtype=np.float32)
        self.pitch_buffer.clear()
        self.pace_buffer.clear()
        self.tone_buffer.clear()
        self.filler_buffer.clear()
        
        self.transcription_history = []
        self.total_words = 0
        self.total_fillers = 0
        self._prev_words = []
        self.noise_floor_rms = INITIAL_NOISE_FLOOR_RMS
        self._last_whisper_at = 0.0
        self._last_transcription = ""
        self.analysis_count = 0
        self.start_time = time.time()
        print("AudioAnalysisModel session reset.")

    def clear_speech_state(self):
        """Clear rolling audio and smoothing buffers after speech hold expires."""
        self.rolling_audio = np.array([], dtype=np.float32)
        self._prev_words = []
        self._last_transcription = ""
        self._last_whisper_at = 0.0
        self._clear_score_buffers()

    def _is_speech(self, step_chunk: np.ndarray) -> Tuple[bool, str]:
        """
        Speech gate combining adaptive noise floor, speech-band energy ratio,
        and voiced pitch fraction (parselmouth). Non-speech noise returns False.
        """
        rms = float(np.sqrt(np.mean(np.square(step_chunk, dtype=np.float64))))
        dynamic_threshold = max(SPEECH_MIN_RMS, self.noise_floor_rms * ADAPTIVE_NOISE_SNR_RATIO)
        if rms < dynamic_threshold:
            # Update adaptive noise floor only during low-energy non-speech
            self.noise_floor_rms = (
                (1.0 - ADAPTIVE_NOISE_ALPHA) * self.noise_floor_rms
                + ADAPTIVE_NOISE_ALPHA * rms
            )
            return False, "No audible speech detected."

        # Speech-band energy ratio (300 - 3400 Hz)
        fft_mag = np.abs(np.fft.rfft(step_chunk))
        freqs = np.fft.rfftfreq(len(step_chunk), d=1.0 / self.sample_rate)
        total_energy = float(np.sum(fft_mag ** 2)) + 1e-12
        band_mask = (freqs >= SPEECH_BAND_LOW_HZ) & (freqs <= SPEECH_BAND_HIGH_HZ)
        band_energy = float(np.sum(fft_mag[band_mask] ** 2))
        speech_band_ratio = band_energy / total_energy
        if speech_band_ratio < MIN_SPEECH_BAND_RATIO:
            self.noise_floor_rms = (
                (1.0 - ADAPTIVE_NOISE_ALPHA) * self.noise_floor_rms
                + ADAPTIVE_NOISE_ALPHA * min(rms, SPEECH_MIN_RMS)
            )
            return False, "No audible speech detected."

        # Voiced pitch fraction via parselmouth (rejects fans, claps, keyboard clicks)
        if PARSELMOUTH_AVAILABLE:
            try:
                snd = parselmouth.Sound(step_chunk, sampling_frequency=self.sample_rate)
                pitch = call(snd, "To Pitch", 0.0, VOICED_PITCH_MIN_HZ, VOICED_PITCH_MAX_HZ)
                freq_arr = pitch.selected_array['frequency']
                voiced_fraction = float(np.mean((freq_arr >= VOICED_PITCH_MIN_HZ) & (freq_arr <= VOICED_PITCH_MAX_HZ)))
                if voiced_fraction < MIN_VOICED_PITCH_FRACTION:
                    return False, "No sustained speech detected."
            except Exception:
                pass

        return True, ""

    def analyze_audio_chunk(self, audio_data: np.ndarray) -> Optional[VerbalMetrics]:
        """
        Analyze the given audio chunk directly without touching self.audio_buffer.
        """
        new_audio = np.asarray(audio_data, dtype=np.float32).reshape(-1)
        if new_audio.size == 0:
            return None
        if not np.isfinite(new_audio).all():
            new_audio = np.nan_to_num(new_audio, copy=False)

        step_start = time.perf_counter()
        step_chunk = new_audio[-self.chunk_samples:] if len(new_audio) >= self.chunk_samples else new_audio
        self.analysis_count += 1

        t0 = time.perf_counter()
        is_speech, no_speech_reason = self._is_speech(step_chunk)
        t_gate = time.perf_counter() - t0
        if not is_speech:
            return self._create_no_speech_metrics(no_speech_reason)

        # Maintain up to 3s of rolling audio context while advancing in real time
        self.rolling_audio = np.concatenate([self.rolling_audio, new_audio])
        if len(self.rolling_audio) > self.max_rolling_samples:
            self.rolling_audio = self.rolling_audio[-self.max_rolling_samples:]
        audio_chunk = self.rolling_audio

        t1 = time.perf_counter()
        tone_score, tone_feedback = self._analyze_tone(audio_chunk)
        t_tone = time.perf_counter() - t1

        t2 = time.perf_counter()
        pitch_score, pitch_feedback, avg_pitch, pitch_var = self._analyze_pitch(audio_chunk)
        t_pitch = time.perf_counter() - t2

        now = time.monotonic()
        t_whisper = 0.0
        if now - self._last_whisper_at >= WHISPER_MIN_INTERVAL_SECONDS or not self._last_transcription:
            t3 = time.perf_counter()
            self._last_transcription = self._transcribe_audio(audio_chunk)
            t_whisper = time.perf_counter() - t3
            self._last_whisper_at = now

        transcription = self._last_transcription
        if transcription and transcription.strip():
            pace_score, pace_feedback, speech_rate = self._analyze_pace(audio_chunk, transcription)
            filler_score, filler_feedback, detected_fillers = self._analyze_filler_words(audio_chunk, transcription)
        else:
            pace_score, pace_feedback, speech_rate = 0.0, "Listening for words...", 0.0
            filler_score, filler_feedback, detected_fillers = 0.0, "Listening for words...", []

        t_total = time.perf_counter() - step_start
        print(
            f"[AudioStep] device={self.whisper_device} gate={t_gate:.3f}s "
            f"tone={t_tone:.3f}s pitch={t_pitch:.3f}s whisper={t_whisper:.3f}s total={t_total:.3f}s"
        )

        # Calculate overall score
        overall_score = (
            tone_score * self.weights['tone'] +
            pitch_score * self.weights['pitch'] +
            filler_score * self.weights['filler_words'] +
            pace_score * self.weights['pace']
        )
        
        return VerbalMetrics(
            tone_score=tone_score,
            pitch_score=pitch_score,
            filler_words_score=filler_score,
            pace_score=pace_score,
            overall_score=overall_score,
            feedback={
                'tone': tone_feedback,
                'pitch': pitch_feedback,
                'filler_words': filler_feedback,
                'pace': pace_feedback
            },
            detected_fillers=detected_fillers,
            speech_rate=speech_rate,
            avg_pitch=avg_pitch,
            pitch_variance=pitch_var
        )

    def process_external_audio_chunk(self, audio_data: np.ndarray) -> Optional[VerbalMetrics]:
        """
        Process externally provided audio data (buffering standalone calls).
        """
        audio_data = np.asarray(audio_data, dtype=np.float32).reshape(-1)
        if audio_data.size == 0:
            return None
        if not np.isfinite(audio_data).all():
            audio_data = np.nan_to_num(audio_data, copy=False)

        self.audio_buffer = np.concatenate([self.audio_buffer, audio_data])
        if len(self.audio_buffer) < self.chunk_samples:
            return None

        new_audio = self.audio_buffer
        self.audio_buffer = np.array([], dtype=np.float32)
        return self.analyze_audio_chunk(new_audio)

    def _clear_score_buffers(self) -> None:
        """Prevent stale speech scores from carrying through silence."""
        self.pitch_buffer.clear()
        self.pace_buffer.clear()
        self.tone_buffer.clear()
        self.filler_buffer.clear()

    def _create_no_speech_metrics(self, feedback: str) -> VerbalMetrics:
        """Return zero scores when there is no usable speech evidence."""
        return VerbalMetrics(
            tone_score=0.0,
            pitch_score=0.0,
            filler_words_score=0.0,
            pace_score=0.0,
            overall_score=0.0,
            feedback={
                'tone': feedback,
                'pitch': feedback,
                'filler_words': feedback,
                'pace': feedback
            },
            detected_fillers=[],
            speech_rate=0.0,
            avg_pitch=0.0,
            pitch_variance=0.0
        )
    
    
    def _analyze_tone(self, audio_chunk: np.ndarray) -> Tuple[float, str]:
        """
        Analyze tone quality (emotional warmth, confidence indicators).
        
        Algorithm:
        1. Extract spectral features (MFCCs, spectral centroid)
        2. Calculate energy distribution across frequency bands
        3. Analyze harmonic-to-noise ratio (HNR)
        4. Score based on vocal warmth and clarity
        
        Returns:
            Tuple of (score 0-10, feedback string)
        """
        # Remove silence
        audio_chunk = self._remove_silence(audio_chunk)
        
        if len(audio_chunk) < self.sample_rate * 0.25:  # Less than 250ms of speech
            return 0.0, "Insufficient speech detected"
        
        # Extract MFCCs (Mel-frequency cepstral coefficients)
        mfccs = librosa.feature.mfcc(
            y=audio_chunk,
            sr=self.sample_rate,
            n_mfcc=13
        )
        
        # Calculate spectral centroid (brightness indicator)
        spectral_centroid = librosa.feature.spectral_centroid(
            y=audio_chunk,
            sr=self.sample_rate
        )[0]
        
        # Calculate spectral rolloff (energy distribution)
        spectral_rolloff = librosa.feature.spectral_rolloff(
            y=audio_chunk,
            sr=self.sample_rate,
            roll_percent=0.85
        )[0]
        
        # Calculate zero crossing rate (clarity indicator)
        zcr = librosa.feature.zero_crossing_rate(audio_chunk)[0]
        
        # Energy in different frequency bands
        # Low (80-250 Hz): warmth
        # Mid (250-2000 Hz): clarity
        # High (2000-8000 Hz): brightness
        
        fft = np.abs(librosa.stft(audio_chunk))
        freqs = librosa.fft_frequencies(sr=self.sample_rate)
        
        low_energy = np.mean(fft[(freqs >= 80) & (freqs <= 250)])
        mid_energy = np.mean(fft[(freqs >= 250) & (freqs <= 2000)])
        high_energy = np.mean(fft[(freqs >= 2000) & (freqs <= 8000)])
        
        # Normalize energies
        total_energy = low_energy + mid_energy + high_energy + 1e-6
        low_ratio = low_energy / total_energy
        mid_ratio = mid_energy / total_energy
        high_ratio = high_energy / total_energy
        
        # Calculate harmonic-to-noise ratio (if parselmouth available)
        hnr = self._calculate_hnr(audio_chunk)
        
        # Scoring logic
        # Optimal: balanced energy, good HNR, moderate brightness
        
        tone_score = 10.0
        
        # Penalize extreme spectral characteristics
        avg_centroid = np.mean(spectral_centroid)
        if avg_centroid < 800 or avg_centroid > 4000:
            tone_score -= 2.0  # Too dark or too bright
        
        # Reward balanced energy distribution
        # Optimal: mid_ratio > 0.5 (clarity), some low (warmth)
        if mid_ratio < 0.4:
            tone_score -= 2.5  # Lacks clarity
        if low_ratio < 0.1:
            tone_score -= 1.0  # Lacks warmth
        if high_ratio > 0.4:
            tone_score -= 1.5  # Too harsh
        
        # HNR scoring (higher is better, 10+ is good)
        if hnr is not None:
            if hnr < 5:
                tone_score -= 3.0  # Very noisy/breathy
            elif hnr < 10:
                tone_score -= 1.5  # Somewhat breathy
        
        tone_score = max(0.0, min(10.0, tone_score))
        
        # Add to buffer
        self.tone_buffer.append(tone_score)
        
        # Smooth score
        if len(self.tone_buffer) >= 1:
            smoothed_score = float(np.mean(self.tone_buffer))
            
            if smoothed_score >= 8.0:
                feedback = "Excellent tone! Clear, warm, and confident."
            elif smoothed_score >= 6.0:
                feedback = "Good tone. Maintain clarity and vocal warmth."
            elif smoothed_score >= 4.0:
                feedback = "Tone needs improvement. Speak with more confidence."
            else:
                feedback = "Tone issues detected. Project your voice more clearly."
        else:
            smoothed_score = tone_score
            feedback = "Analyzing vocal tone..."
        
        return smoothed_score, feedback
    
    
    def _analyze_pitch(self, audio_chunk: np.ndarray) -> Tuple[float, str, float, float]:
        """
        Analyze pitch characteristics (fundamental frequency variation).
        
        Algorithm:
        1. Extract F0 (fundamental frequency) using autocorrelation or Praat
        2. Calculate mean pitch and variance
        3. Assess monotony vs. dynamic range
        4. Score based on appropriate variation
        
        Returns:
            Tuple of (score 0-10, feedback string, avg_pitch Hz, pitch_variance)
        """
        # Remove silence
        audio_chunk = self._remove_silence(audio_chunk)
        
        if len(audio_chunk) < self.sample_rate * 0.25:
            return 0.0, "Insufficient speech detected", 0.0, 0.0
        
        # Extract pitch using parselmouth (Praat) or librosa
        if PARSELMOUTH_AVAILABLE:
            pitches = self._extract_pitch_parselmouth(audio_chunk)
        else:
            pitches = self._extract_pitch_librosa(audio_chunk)
        
        # Filter out invalid pitches
        valid_pitches = pitches[(pitches > 50) & (pitches < 500)]
        
        if len(valid_pitches) < 3:
            return 0.0, "Unable to detect clear pitch", 0.0, 0.0
        
        # Calculate statistics
        avg_pitch = np.mean(valid_pitches)
        pitch_std = np.std(valid_pitches)
        pitch_range = np.max(valid_pitches) - np.min(valid_pitches)
        
        # Calculate coefficient of variation (normalized variance)
        pitch_cv = pitch_std / (avg_pitch + 1e-6)
        
        # Scoring logic
        pitch_score = 10.0
        
        # Check if pitch is in optimal range
        if avg_pitch < self.OPTIMAL_PITCH_RANGE[0]:
            pitch_score -= 2.0  # Too low (might sound unconfident)
        elif avg_pitch > self.OPTIMAL_PITCH_RANGE[1]:
            pitch_score -= 1.5  # Too high (might sound tense)
        
        # Assess variation (monotony vs. over-modulation)
        # Optimal CV: 0.08 - 0.20 (natural variation)
        if pitch_cv < 0.05:
            pitch_score -= 3.0  # Too monotonous
            variation_feedback = "monotonous"
        elif pitch_cv < 0.08:
            pitch_score -= 1.5  # Somewhat monotonous
            variation_feedback = "slightly monotonous"
        elif pitch_cv <= 0.20:
            variation_feedback = "good variation"
        else:
            pitch_score -= 2.0  # Over-modulated
            variation_feedback = "excessive variation"
        
        pitch_score = max(0.0, min(10.0, pitch_score))
        
        # Add to buffer
        self.pitch_buffer.append(pitch_score)
        
        # Smooth score
        if len(self.pitch_buffer) >= 1:
            smoothed_score = float(np.mean(self.pitch_buffer))
            feedback = self.format_pitch_feedback(smoothed_score, pitch_cv)
        else:
            smoothed_score = pitch_score
            feedback = "Analyzing pitch patterns..."
        
        return smoothed_score, feedback, avg_pitch, pitch_std

    @staticmethod
    def format_tone_feedback(score: float) -> str:
        if score >= 8.0:
            return "Excellent tone! Clear, warm, and confident."
        if score >= 6.0:
            return "Good tone. Maintain clarity and vocal warmth."
        if score >= 4.0:
            return "Tone needs improvement. Speak with more confidence."
        return "Tone issues detected. Project your voice more clearly."

    @staticmethod
    def format_pitch_feedback(score: float, pitch_cv: float) -> str:
        if pitch_cv < 0.05:
            variation_feedback = "monotonous"
        elif pitch_cv < 0.08:
            variation_feedback = "slightly monotonous"
        elif pitch_cv <= 0.20:
            variation_feedback = "good variation"
        else:
            variation_feedback = "excessive variation"

        if variation_feedback == "excessive variation":
            return "Excessive pitch variation. Keep intonation steadier."
        if variation_feedback == "monotonous":
            return "Pitch is monotonous. Vary your intonation more."
        if score >= 8.0:
            return f"Excellent pitch! Natural variation ({variation_feedback})."
        if score >= 6.0:
            return f"Good pitch control. {variation_feedback.capitalize()}."
        if score >= 4.0:
            return f"Pitch {variation_feedback}. Vary your intonation more."
        return f"Pitch issues: {variation_feedback}. Practice modulation."

    @staticmethod
    def format_pace_feedback(score: float, speech_rate: float) -> str:
        if speech_rate < 100:
            pace_feedback = "too slow"
        elif speech_rate < 130:
            pace_feedback = "slightly slow"
        elif speech_rate <= 170:
            pace_feedback = "optimal"
        elif speech_rate <= 190:
            pace_feedback = "slightly fast"
        else:
            pace_feedback = "too fast"

        if score >= 8.5:
            return f"Excellent pace! Speaking at {speech_rate:.0f} WPM ({pace_feedback})."
        if score >= 6.5:
            return f"Good pace ({speech_rate:.0f} WPM). {pace_feedback.capitalize()}."
        if score >= 4.0:
            return f"Pace is {pace_feedback} ({speech_rate:.0f} WPM). Adjust speed."
        return f"Pace {pace_feedback} ({speech_rate:.0f} WPM). Needs adjustment."

    @staticmethod
    def format_filler_feedback(score: float, filler_count: int = 0) -> str:
        if score >= 9.0:
            base = "Excellent! Minimal filler words."
        elif score >= 7.5:
            base = "Very good. Few filler words detected."
        elif score >= 5.5:
            base = "Some filler words detected. Try to reduce them."
        elif score >= 3.0:
            base = "Frequent filler words. Practice pausing instead."
        else:
            base = "Excessive filler words detected. Pause more often."
        if filler_count > 0:
            return f"{base} ({filler_count} total detected)"
        return base
    
    
    def _analyze_pace(self, audio_chunk: np.ndarray, transcription: str = None) -> Tuple[float, str, float]:
        """
        Analyze speaking pace (words per minute).
        
        Algorithm:
            1. Detect speech segments (VAD - Voice Activity Detection)
            2. Transcribe using Whisper (if not provided)
            3. Count words and calculate WPM
            4. Score based on optimal pace range
        
        Returns:
            Tuple of (score 0-10, feedback string, speech_rate WPM)
        """
        # Remove silence and get speech duration
        audio_clean = self._remove_silence(audio_chunk)
        speech_duration = len(audio_clean) / self.sample_rate
        
        if speech_duration < 0.25:
            return 0.0, "Insufficient speech for pace analysis", 0.0
        
        # Transcribe audio if not provided
        if transcription is None:
            transcription = self._transcribe_audio(audio_chunk)
        
        if not transcription:
            return 0.0, "Unable to transcribe speech", 0.0
        
        # Count words
        words = transcription.split()
        word_count = len(words)
        
        # Calculate words per minute
        speech_rate = (word_count / speech_duration) * 60
        
        # Update totals
        self.total_words += word_count
        
        # Scoring logic
        # Optimal pace: 140-160 WPM
        
        pace_score = 10.0
        
        if speech_rate < 100:
            pace_score = 4.0  # Too slow
            pace_feedback = "too slow"
        elif speech_rate < 130:
            pace_score = 6.5  # Somewhat slow
            pace_feedback = "slightly slow"
        elif speech_rate <= 170:
            pace_score = 10.0 - abs(speech_rate - 150) / 20  # Optimal range
            pace_feedback = "optimal"
        elif speech_rate <= 190:
            pace_score = 6.5  # Somewhat fast
            pace_feedback = "slightly fast"
        else:
            pace_score = 3.5  # Too fast
            pace_feedback = "too fast"
        
        pace_score = max(0.0, min(10.0, pace_score))
        
        # Add to buffer
        self.pace_buffer.append(pace_score)
        
        # Smooth score
        if len(self.pace_buffer) >= 1:
            smoothed_score = float(np.mean(self.pace_buffer))
            
            if smoothed_score >= 8.5:
                feedback = f"Excellent pace! Speaking at {speech_rate:.0f} WPM ({pace_feedback})."
            elif smoothed_score >= 6.5:
                feedback = f"Good pace ({speech_rate:.0f} WPM). {pace_feedback.capitalize()}."
            elif smoothed_score >= 4.0:
                feedback = f"Pace is {pace_feedback} ({speech_rate:.0f} WPM). Adjust speed."
            else:
                feedback = f"Pace {pace_feedback} ({speech_rate:.0f} WPM). Needs adjustment."
        else:
            smoothed_score = pace_score
            feedback = f"Analyzing pace ({speech_rate:.0f} WPM)..."
        
        return smoothed_score, feedback, speech_rate
    
    
    def _analyze_filler_words(self, audio_chunk: np.ndarray, transcription: str = None) -> Tuple[float, str, List[str]]:
        """
        Detect and count filler words.
        
        Algorithm:
            1. Transcribe using Whisper (if not provided)
            2. Tokenize and match against filler word dictionary
            3. Calculate filler rate (fillers per minute)
            4. Score based on frequency
        
        Returns:
            Tuple of (score 0-10, feedback string, list of detected fillers)
        """
        # Check for sufficient audio/speech before transcribing
        if len(audio_chunk) < self.sample_rate * 0.25:
             return 0.0, "Insufficient audio for filler analysis", []

        # Transcribe audio if not provided
        if transcription is None:
            transcription = self._transcribe_audio(audio_chunk)
        
        if not transcription:
            return 0.0, "Unable to transcribe speech", []
        
        # Normalize transcription
        text_lower = transcription.lower()
        
        # Detect filler words and phrases
        detected_fillers = []
        
        # Check for multi-word phrases first
        for filler in self.FILLER_WORDS:
            if ' ' in filler:  # Multi-word filler
                pattern = r'\b' + re.escape(filler) + r'\b'
                matches = re.findall(pattern, text_lower)
                detected_fillers.extend(matches)
        
        # Check for single-word fillers
        words = re.findall(r'\b\w+\b', text_lower)
        for word in words:
            if word in self.FILLER_WORDS and ' ' not in word:
                detected_fillers.append(word)
        
        # Calculate filler rate (per minute)
        duration = len(audio_chunk) / self.sample_rate
        filler_rate = (len(detected_fillers) / duration) * 60
        
        # Count newly spoken fillers without double-counting overlapping rolling windows
        overlap = 0
        max_overlap = min(len(self._prev_words), len(words))
        for k in range(max_overlap, 0, -1):
            if self._prev_words[-k:] == words[:k]:
                overlap = k
                break
        new_words = words[overlap:]
        new_text = ' '.join(new_words)
        new_fillers = []
        for filler in self.FILLER_WORDS:
            if ' ' in filler:
                new_fillers.extend(re.findall(r'\b' + re.escape(filler) + r'\b', new_text))
        for word in new_words:
            if word in self.FILLER_WORDS and ' ' not in word:
                new_fillers.append(word)
        self.total_fillers += len(new_fillers)
        self._prev_words = words
        
        # Scoring logic
        # Optimal: < 2 fillers per minute
        # Acceptable: 2-4 per minute
        # Poor: > 4 per minute
        
        if filler_rate <= 1.0:
            filler_score = 10.0
            feedback = "Excellent! Minimal filler words."
        elif filler_rate <= 2.0:
            filler_score = 8.5
            feedback = "Very good. Few filler words detected."
        elif filler_rate <= 3.5:
            filler_score = 6.5
            feedback = "Some filler words detected. Try to reduce them."
        elif filler_rate <= 5.0:
            filler_score = 4.0
            feedback = "Frequent filler words. Practice pausing instead."
        else:
            filler_score = 2.0
            feedback = "Excessive filler words detected. Pause more often."
        
        # Add details about most common fillers
        if detected_fillers:
            from collections import Counter
            common_fillers = Counter(detected_fillers).most_common(3)
            filler_list = ', '.join([f"'{f[0]}' ({f[1]}x)" for f in common_fillers])
            feedback += f" Detected: {filler_list}"
        
        # Add to buffer
        self.filler_buffer.append(filler_score)
        
        # Smooth score
        if len(self.filler_buffer) >= 1:
            smoothed_score = float(np.mean(self.filler_buffer))
        else:
            smoothed_score = filler_score
        
        return smoothed_score, feedback, detected_fillers
    
    
    def _remove_silence(self, audio: np.ndarray, threshold: float = 0.005) -> np.ndarray:
        """Remove silent portions from audio"""
        # Calculate energy
        energy = librosa.feature.rms(y=audio)[0]
        
        # Find non-silent frames
        non_silent = energy > threshold
        
        # Expand mask to include context
        kernel = np.ones(10)
        non_silent = np.convolve(non_silent, kernel, mode='same') > 0
        
        # Extract non-silent audio
        hop_length = 512
        times = librosa.frames_to_samples(np.arange(len(energy)), hop_length=hop_length)
        
        # Create binary mask
        mask = np.zeros(len(audio), dtype=bool)
        for i, is_speech in enumerate(non_silent):
            if is_speech and i < len(times):
                start = times[i]
                end = min(start + hop_length, len(audio))
                mask[start:end] = True
        
        return audio[mask]
    
    
    def _calculate_hnr(self, audio: np.ndarray) -> Optional[float]:
        """Calculate Harmonics-to-Noise Ratio using Praat"""
        if not PARSELMOUTH_AVAILABLE:
            return None
        
        try:
            snd = parselmouth.Sound(audio, sampling_frequency=self.sample_rate)
            harmonicity = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
            hnr = call(harmonicity, "Get mean", 0, 0)
            return hnr if not np.isnan(hnr) else None
        except:
            return None
    
    
    def _extract_pitch_parselmouth(self, audio: np.ndarray) -> np.ndarray:
        """Extract pitch using Praat's algorithm (most accurate)"""
        try:
            snd = parselmouth.Sound(audio, sampling_frequency=self.sample_rate)
            pitch = call(snd, "To Pitch", 0.0, 75, 600)
            pitch_values = pitch.selected_array['frequency']
            return pitch_values[pitch_values > 0]
        except:
            return self._extract_pitch_librosa(audio)
    
    
    def _extract_pitch_librosa(self, audio: np.ndarray) -> np.ndarray:
        """Extract pitch using librosa's pyin algorithm"""
        f0, voiced_flag, voiced_probs = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=self.sample_rate
        )
        return f0[~np.isnan(f0)]
    
    
    def _transcribe_audio(self, audio: np.ndarray) -> str:
        """Transcribe audio using Whisper or fallback method"""
        if not WHISPER_AVAILABLE or self.whisper_model is None:
            return ""
            
        # Ensure 1D array
        if audio.ndim > 1:
            audio = audio.flatten()
            
        if len(audio) < self.sample_rate * 0.1: # Check for extremely short audio
             return ""
        
        try:
            # Check for silence (RMS energy)
            rms = np.sqrt(np.mean(audio**2))
            if rms < 0.0001: # Silence threshold (lowered for better detection)
                return ""

            # Check for NaN or infinite values in audio
            if not np.isfinite(audio).all():
                return ""

            # Whisper expects float32 in [-1, 1]
            max_val = np.max(np.abs(audio))
            
            # Auto-normalize if values look like int16 (e.g. > 1.0)
            if max_val > 1.0:
                # Assume int16 or similar, normalize to [-1, 1]
                audio_normalized = audio / max_val
            elif max_val > 0:
                audio_normalized = audio # Already in range, but maybe low volume
                # Optional: Boost volume if too low but not silent?
                # audio_normalized = audio / max_val # Normalize to max volume
            else:
                return ""
            
            # Final check after normalization
            if not np.isfinite(audio_normalized).all():
                return ""
            
            # Transcribe without conditioning on previous text to avoid noise hallucination loops
            result = self.whisper_model.transcribe(
                audio_normalized,
                language='en',
                fp16=self.whisper_fp16,
                condition_on_previous_text=False,
                verbose=None  # Suppress all Whisper output
            )

            segments = result.get('segments')
            if isinstance(segments, list) and segments:
                accepted_texts = []
                for seg in segments:
                    no_speech_prob = float(seg.get('no_speech_prob', 0.0))
                    avg_logprob = float(seg.get('avg_logprob', 0.0))
                    compression_ratio = float(seg.get('compression_ratio', 1.0))
                    if (
                        no_speech_prob > WHISPER_MAX_NO_SPEECH_PROB
                        or avg_logprob < WHISPER_MIN_AVG_LOGPROB
                        or compression_ratio > WHISPER_MAX_COMPRESSION_RATIO
                    ):
                        continue
                    seg_text = str(seg.get('text', '')).strip()
                    if seg_text:
                        accepted_texts.append(seg_text)
                return ' '.join(accepted_texts).strip()

            return result['text'].strip()
        except Exception as e:
            # Silently handle all Whisper errors to prevent server crashes
            error_msg = str(e).lower()
            # Don't print errors for known issues that are safe to ignore
            if any(keyword in error_msg for keyword in ["cannot reshape", "nan", "constraint", "logits", "tensor"]):
                return ""
            # Print other unexpected errors for debugging
            print(f"Transcription error: {e}")
            return ""
    
    
    def get_detailed_feedback(self, metrics: VerbalMetrics) -> str:
        """
        Generate comprehensive feedback report.
        
        Args:
            metrics: Verbal communication metrics
            
        Returns:
            Formatted feedback string
        """
        elapsed = time.time() - self.start_time
        avg_filler_rate = (self.total_fillers / elapsed) * 60 if elapsed > 0 else 0
        
        report = f"""
╔════════════════════════════════════════════════════════════════╗
║      AI PUBLIC SPEAKING COACH - VERBAL ANALYSIS REPORT         ║
╠════════════════════════════════════════════════════════════════╣
║ Overall Score: {metrics.overall_score:.1f}/10                                        ║
╠════════════════════════════════════════════════════════════════╣
║ TONE ({metrics.tone_score:.1f}/10)                                                   ║
║ {metrics.feedback['tone']:<60} ║
║                                                                ║
║ PITCH ({metrics.pitch_score:.1f}/10)                                                 ║
║ {metrics.feedback['pitch']:<60} ║
║ Average Pitch: {metrics.avg_pitch:.1f} Hz                                  ║
║ Pitch Variance: {metrics.pitch_variance:.1f}                                       ║
║                                                                ║
║ FILLER WORDS ({metrics.filler_words_score:.1f}/10)                                   ║
║ {metrics.feedback['filler_words']:<60} ║
║ Total Fillers Detected: {self.total_fillers:<10}                            ║
║ Filler Rate: {avg_filler_rate:.1f} per minute                                  ║
║                                                                ║
║ PACE ({metrics.pace_score:.1f}/10)                                                   ║
║ {metrics.feedback['pace']:<60} ║
║ Speaking Rate: {metrics.speech_rate:.1f} words/minute                      ║
║ Total Words: {self.total_words:<10}                                       ║
╚════════════════════════════════════════════════════════════════╝
"""
        return report
    
    
    def cleanup(self):
        """Release resources"""
        pass