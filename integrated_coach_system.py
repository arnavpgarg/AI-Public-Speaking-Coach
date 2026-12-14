import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional
import time
import threading

# Import both analysis models
from speaking_coach_model import SpeakingCoachModel, BodyLanguageMetrics
from audio_analysis_model import AudioAnalysisModel, VerbalMetrics

VIDEO_INPUT_TIMEOUT_SECONDS = 1.0
AUDIO_INPUT_TIMEOUT_SECONDS = 2.0
SPEECH_HOLD_SECONDS = 3.0


@dataclass
class ComprehensiveMetrics:
    """Container for complete analysis metrics"""
    # Body language metrics
    body_language: BodyLanguageMetrics
    
    # Verbal communication metrics
    verbal: VerbalMetrics
    
    # Combined overall score
    combined_overall_score: float
    
    # Performance grade
    grade: str
    
    # Timestamp
    timestamp: float


class IntegratedSpeakingCoach:
    """
    Integrated system combining body language and verbal analysis.
    
    This orchestrates both the visual (body language) and audio (verbal)
    analysis models to provide comprehensive public speaking feedback.
    """
    
    def __init__(self, 
                 video_buffer_size: int = 10,
                 audio_buffer_size: int = 1,
                 audio_chunk_duration: float = 0.5):
        """
        Initialize the integrated coaching system.
        
        Args:
            video_buffer_size: Frames for body language temporal analysis
            audio_buffer_size: Chunks for audio temporal analysis
            audio_chunk_duration: Duration of audio chunks (seconds)
        """
        print("Initializing Integrated AI Speaking Coach...")
        print("=" * 70)
        
        # Thread safety lock for MediaPipe
        self.processing_lock = threading.Lock()
        # Thread safety lock for Audio/Whisper
        self.audio_lock = threading.Lock()
        # Lightweight lock for reading/writing latest metrics and audio buffer
        self.metrics_lock = threading.Lock()
        self.audio_buffer_lock = threading.Lock()
        
        # Initialize body language model
        print("Loading body language analysis model...")
        self.body_language_model = SpeakingCoachModel(buffer_size=video_buffer_size)
        print("✓ Body language model ready")
        
        # Initialize audio analysis model
        print("Loading audio analysis model...")
        self.audio_model = AudioAnalysisModel(
            sample_rate=16000,
            chunk_duration=audio_chunk_duration,
            buffer_size=audio_buffer_size
        )
        print("✓ Audio analysis model ready")
        
        # Combined scoring weights
        # Body language and verbal get equal importance
        self.combined_weights = {
            'body_language': 0.50,
            'verbal': 0.50
        }
        
        # Performance tracking
        self.session_start = time.time()
        self.frame_count = 0
        self.metrics_history = []
        
        # Latest metrics
        self.latest_body_metrics: Optional[BodyLanguageMetrics] = None
        self.latest_verbal_metrics: Optional[VerbalMetrics] = None
        self.last_video_input_at: Optional[float] = None
        self.last_audio_input_at: Optional[float] = None
        self.last_speech_at: Optional[float] = None
        self.video_input_timeout = VIDEO_INPUT_TIMEOUT_SECONDS
        self.audio_input_timeout = AUDIO_INPUT_TIMEOUT_SECONDS
        self.audio_enabled = True
        
        print("\n✓ System initialization complete!")
        print("=" * 70)
    
    
    def start_session(self, enable_audio: bool = True):
        """Initialize session state"""
        print("\nStarting coaching session...")
        self.audio_enabled = enable_audio
        self.session_start = time.time()
        self.frame_count = 0
        self.metrics_history = []
        self.latest_body_metrics = None
        self.latest_verbal_metrics = None
        self.last_video_input_at = None
        self.last_audio_input_at = None
        self.last_speech_at = None
        
        # Reset sub-models
        print("DEBUG: Acquiring processing_lock...")
        with self.processing_lock:
            print("DEBUG: Acquired processing_lock. Resetting body language model...")
            self.body_language_model.reset_session()
            print("DEBUG: Body language model reset complete.")
            
        print("DEBUG: Acquiring audio_lock...")
        with self.audio_lock:
            print("DEBUG: Acquired audio_lock. Resetting audio model...")
            self.audio_model.reset_session()
            print("DEBUG: Audio model reset complete.")
        
        if not self.audio_enabled:
            print("Audio analysis disabled for this session.")
            self.latest_verbal_metrics = self._create_audio_disabled_metrics()
        
        print("\n" + "=" * 70)
        print("SESSION ACTIVE - WAITING FOR STREAM")
        print("=" * 70)
    
    
    def process_external_frame(self, frame: np.ndarray) -> Optional[ComprehensiveMetrics]:
        """
        Process a video frame received from external source (frontend).
        
        Args:
            frame: BGR image array
            
        Returns:
            ComprehensiveMetrics if available
        """
        if frame is None:
            return None
            
        # Flip frame horizontally for mirror effect (optional, usually handled by frontend)
        # frame = cv2.flip(frame, 1)
        
        # Analyze body language with thread safety
        with self.processing_lock:
            annotated_frame, body_metrics = self.body_language_model.analyze_frame(frame)
            with self.metrics_lock:
                self.latest_body_metrics = body_metrics
                self.last_video_input_at = time.monotonic()
                self.frame_count += 1
        
        comprehensive = self.get_current_metrics()
        if comprehensive is not None:
            with self.metrics_lock:
                self.metrics_history.append(comprehensive)
        return comprehensive

    def append_external_audio(self, audio_data: np.ndarray) -> bool:
        """Append incoming audio samples without blocking on Whisper inference."""
        if not self.audio_enabled or audio_data is None:
            return False
        samples = np.asarray(audio_data, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return False
        if not np.isfinite(samples).all():
            samples = np.nan_to_num(samples, copy=False)
        with self.audio_buffer_lock:
            self.audio_model.audio_buffer = np.concatenate([self.audio_model.audio_buffer, samples])
            return len(self.audio_model.audio_buffer) >= self.audio_model.chunk_samples

    def has_pending_audio(self) -> bool:
        """Return True when enough audio is buffered for the next analysis step."""
        with self.audio_buffer_lock:
            return len(self.audio_model.audio_buffer) >= self.audio_model.chunk_samples

    def analyze_pending_audio(self) -> Optional[VerbalMetrics]:
        """Run verbal analysis on currently buffered audio."""
        if not self.audio_enabled:
            return None
        with self.audio_buffer_lock:
            if len(self.audio_model.audio_buffer) < self.audio_model.chunk_samples:
                return None
            pending = self.audio_model.audio_buffer
            self.audio_model.audio_buffer = np.array([], dtype=np.float32)

        with self.audio_lock:
            verbal_metrics = self.audio_model.analyze_audio_chunk(pending)
            if verbal_metrics is not None:
                now = time.monotonic()
                with self.metrics_lock:
                    self.last_audio_input_at = now
                    if verbal_metrics.overall_score > 0.0:
                        self.last_speech_at = now
                        self.latest_verbal_metrics = verbal_metrics
                    elif (
                        self.last_speech_at is not None
                        and now - self.last_speech_at <= SPEECH_HOLD_SECONDS
                        and self.latest_verbal_metrics is not None
                    ):
                        # Hold last active speech scores during brief pauses
                        verbal_metrics = self.latest_verbal_metrics
                    else:
                        self.last_speech_at = None
                        self.audio_model.clear_speech_state()
                        self.latest_verbal_metrics = verbal_metrics

        if verbal_metrics is not None:
            comprehensive = self.get_current_metrics()
            if comprehensive is not None:
                with self.metrics_lock:
                    self.metrics_history.append(comprehensive)
        return verbal_metrics

    def clear_buffers(self):
        """Clear pending audio and rolling speech buffers when a session stops."""
        with self.audio_buffer_lock:
            self.audio_model.audio_buffer = np.array([], dtype=np.float32)
        self.audio_model.clear_speech_state()

    def process_external_audio(self, audio_data: np.ndarray):
        """
        Process audio data received from external source.
        
        Args:
            audio_data: Float32 array of audio samples
        """
        if self.append_external_audio(audio_data):
            self.analyze_pending_audio()

    
    def _create_comprehensive_metrics(self,
                                     body_metrics: BodyLanguageMetrics,
                                     verbal_metrics: VerbalMetrics) -> ComprehensiveMetrics:
        """
        Combine body language and verbal metrics into comprehensive score.
        
        Args:
            body_metrics: Body language analysis results
            verbal_metrics: Verbal communication analysis results
            
        Returns:
            ComprehensiveMetrics with combined scoring
        """
        # Calculate combined overall score
        if not self.audio_enabled:
            combined_score = body_metrics.overall_score
        else:
            combined_score = (
                body_metrics.overall_score * self.combined_weights['body_language'] +
                verbal_metrics.overall_score * self.combined_weights['verbal']
            )
        
        # Assign grade
        if combined_score >= 9.0:
            grade = "A+ (Exceptional)"
        elif combined_score >= 8.5:
            grade = "A (Excellent)"
        elif combined_score >= 8.0:
            grade = "A- (Very Good)"
        elif combined_score >= 7.5:
            grade = "B+ (Good)"
        elif combined_score >= 7.0:
            grade = "B (Above Average)"
        elif combined_score >= 6.5:
            grade = "B- (Satisfactory)"
        elif combined_score >= 6.0:
            grade = "C+ (Fair)"
        elif combined_score >= 5.0:
            grade = "C (Adequate)"
        else:
            grade = "D (Needs Improvement)"
        
        return ComprehensiveMetrics(
            body_language=body_metrics,
            verbal=verbal_metrics,
            combined_overall_score=combined_score,
            grade=grade,
            timestamp=time.time()
        )
    
    def get_current_metrics(self) -> Optional[ComprehensiveMetrics]:
        """
        Get the latest comprehensive metrics.
        
        Returns:
            ComprehensiveMetrics if both body and verbal metrics are available, None otherwise
        """
        now = time.monotonic()
        with self.metrics_lock:
            video_is_fresh = (
                self.last_video_input_at is not None
                and now - self.last_video_input_at <= self.video_input_timeout
            )
            audio_is_fresh = (
                self.last_audio_input_at is not None
                and now - self.last_audio_input_at <= self.audio_input_timeout
            )
            latest_body = self.latest_body_metrics
            latest_verbal = self.latest_verbal_metrics
            audio_enabled = self.audio_enabled

        body_metrics = (
            latest_body
            if video_is_fresh and latest_body is not None
            else self._create_no_video_metrics()
        )
        if not audio_enabled:
            verbal_metrics = self._create_audio_disabled_metrics()
        elif audio_is_fresh and latest_verbal is not None:
            verbal_metrics = latest_verbal
        else:
            verbal_metrics = self._create_audio_pending_metrics()

        return self._create_comprehensive_metrics(body_metrics, verbal_metrics)

    def get_final_metrics(self) -> ComprehensiveMetrics:
        """
        Compute the final session score from active observations during the session.
        Falls back to zeroed metrics if no person or speech was detected.
        """
        active_body = [
            m.body_language for m in self.metrics_history
            if m.body_language.overall_score > 0
        ]
        if active_body:
            avg_eye = float(np.mean([b.eye_contact_score for b in active_body]))
            avg_face = float(np.mean([b.facial_expression_score for b in active_body]))
            avg_hand = float(np.mean([b.hand_movement_score for b in active_body]))
            avg_posture = float(np.mean([b.posture_score for b in active_body]))
            avg_body_overall = float(np.mean([b.overall_score for b in active_body]))
            final_body = BodyLanguageMetrics(
                eye_contact_score=avg_eye,
                facial_expression_score=avg_face,
                hand_movement_score=avg_hand,
                posture_score=avg_posture,
                overall_score=avg_body_overall,
                feedback={
                    'eye_contact': SpeakingCoachModel.format_eye_contact_feedback(avg_eye),
                    'facial_expression': SpeakingCoachModel.format_facial_expression_feedback(avg_face),
                    'hand_movement': SpeakingCoachModel.format_hand_movement_feedback(avg_hand),
                    'posture': SpeakingCoachModel.format_posture_feedback(avg_posture),
                },
            )
        else:
            final_body = self._create_no_video_metrics()

        if not self.audio_enabled:
            final_verbal = self._create_audio_disabled_metrics()
        else:
            active_verbal = [
                m.verbal for m in self.metrics_history
                if m.verbal.overall_score > 0
            ]
            if active_verbal:
                avg_tone = float(np.mean([v.tone_score for v in active_verbal]))
                avg_pitch_score = float(np.mean([v.pitch_score for v in active_verbal]))
                avg_filler_score = float(np.mean([v.filler_words_score for v in active_verbal]))
                avg_pace_score = float(np.mean([v.pace_score for v in active_verbal]))
                avg_verbal_overall = float(np.mean([v.overall_score for v in active_verbal]))
                avg_speech_rate = float(np.mean([v.speech_rate for v in active_verbal]))
                avg_pitch_hz = float(np.mean([v.avg_pitch for v in active_verbal]))
                avg_pitch_var = float(np.mean([v.pitch_variance for v in active_verbal]))
                avg_pitch_cv = (avg_pitch_var / (avg_pitch_hz + 1e-6)) if avg_pitch_hz > 0 else 0.12
                total_fillers = self.audio_model.total_fillers
                final_verbal = VerbalMetrics(
                    tone_score=avg_tone,
                    pitch_score=avg_pitch_score,
                    filler_words_score=avg_filler_score,
                    pace_score=avg_pace_score,
                    overall_score=avg_verbal_overall,
                    feedback={
                        'tone': AudioAnalysisModel.format_tone_feedback(avg_tone),
                        'pitch': AudioAnalysisModel.format_pitch_feedback(avg_pitch_score, avg_pitch_cv),
                        'pace': AudioAnalysisModel.format_pace_feedback(avg_pace_score, avg_speech_rate),
                        'filler_words': AudioAnalysisModel.format_filler_feedback(avg_filler_score, total_fillers),
                    },
                    detected_fillers=['filler'] * total_fillers,
                    speech_rate=avg_speech_rate,
                    avg_pitch=avg_pitch_hz,
                    pitch_variance=avg_pitch_var,
                )
            else:
                final_verbal = self._create_audio_pending_metrics()

        return self._create_comprehensive_metrics(final_body, final_verbal)
    
    
    def get_comprehensive_report(self) -> str:
        """
        Generate detailed comprehensive report.
        
        Returns:
            Formatted report string
        """
        if not self.latest_body_metrics or not self.latest_verbal_metrics:
            return "Insufficient data for comprehensive report"
        
        comprehensive = self._create_comprehensive_metrics(
            self.latest_body_metrics,
            self.latest_verbal_metrics
        )
        
        elapsed = time.time() - self.session_start
        elapsed_min = int(elapsed // 60)
        elapsed_sec = int(elapsed % 60)
        
        report = f"""
╔════════════════════════════════════════════════════════════════════════╗
║          AI PUBLIC SPEAKING COACH - COMPREHENSIVE REPORT               ║
╠════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  OVERALL PERFORMANCE                                                   ║
║  ════════════════════                                                  ║
║  Combined Score: {comprehensive.combined_overall_score:.1f}/10                                               ║
║  Grade: {comprehensive.grade:<30}                           ║
║  Session Duration: {elapsed_min:02d}:{elapsed_sec:02d}                                              ║
║                                                                        ║
╠════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  BODY LANGUAGE ANALYSIS (50%)                                          ║
║  ════════════════════════════                                          ║
║  Overall Body Language Score: {comprehensive.body_language.overall_score:.1f}/10                            ║
║                                                                        ║
║  • Eye Contact: {comprehensive.body_language.eye_contact_score:.1f}/10                                      ║
║    {comprehensive.body_language.feedback['eye_contact']:<66} ║
║                                                                        ║
║  • Facial Expression: {comprehensive.body_language.facial_expression_score:.1f}/10                          ║
║    {comprehensive.body_language.feedback['facial_expression']:<66} ║
║                                                                        ║
║  • Hand Movement: {comprehensive.body_language.hand_movement_score:.1f}/10                                  ║
║    {comprehensive.body_language.feedback['hand_movement']:<66} ║
║                                                                        ║
║  • Posture: {comprehensive.body_language.posture_score:.1f}/10                                              ║
║    {comprehensive.body_language.feedback['posture']:<66} ║
║                                                                        ║
╠════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  VERBAL COMMUNICATION ANALYSIS (50%)                                   ║
║  ═══════════════════════════════════                                   ║
║  Overall Verbal Score: {comprehensive.verbal.overall_score:.1f}/10                                          ║
║                                                                        ║
║  • Tone: {comprehensive.verbal.tone_score:.1f}/10                                                           ║
║    {comprehensive.verbal.feedback['tone']:<66} ║
║                                                                        ║
║  • Pitch: {comprehensive.verbal.pitch_score:.1f}/10                                                         ║
║    {comprehensive.verbal.feedback['pitch']:<66} ║
║    Average Pitch: {comprehensive.verbal.avg_pitch:.1f} Hz | Variance: {comprehensive.verbal.pitch_variance:.1f}                  ║
║                                                                        ║
║  • Pace: {comprehensive.verbal.pace_score:.1f}/10                                                           ║
║    {comprehensive.verbal.feedback['pace']:<66} ║
║    Speaking Rate: {comprehensive.verbal.speech_rate:.1f} words/minute                              ║
║                                                                        ║
║  • Filler Words: {comprehensive.verbal.filler_words_score:.1f}/10                                           ║
║    {comprehensive.verbal.feedback['filler_words']:<66} ║
║    Total Fillers: {self.audio_model.total_fillers:<10} | Total Words: {self.audio_model.total_words:<10}               ║
║                                                                        ║
╠════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  KEY RECOMMENDATIONS                                                   ║
║  ══════════════════                                                    ║
{self._generate_recommendations(comprehensive)}
║                                                                        ║
╚════════════════════════════════════════════════════════════════════════╝
"""
        return report
    
    
    def _generate_recommendations(self, metrics: ComprehensiveMetrics) -> str:
        """Generate personalized recommendations based on scores"""
        recommendations = []
        
        # Analyze weakest areas
        scores = {
            'Eye Contact': metrics.body_language.eye_contact_score,
            'Facial Expression': metrics.body_language.facial_expression_score,
            'Hand Movement': metrics.body_language.hand_movement_score,
            'Posture': metrics.body_language.posture_score,
            'Tone': metrics.verbal.tone_score,
            'Pitch': metrics.verbal.pitch_score,
            'Pace': metrics.verbal.pace_score,
            'Filler Words': metrics.verbal.filler_words_score
        }
        
        # Find areas needing improvement (score < 7)
        weak_areas = [(k, v) for k, v in scores.items() if v < 7.0]
        weak_areas.sort(key=lambda x: x[1])  # Sort by score
        
        if not weak_areas:
            recommendations.append("║  • Excellent performance across all parameters!                       ║")
            recommendations.append("║  • Continue practicing to maintain this high level.                   ║")
        else:
            recommendations.append("║  Focus on these areas for improvement:                                ║")
            recommendations.append("║                                                                        ║")
            
            for i, (area, score) in enumerate(weak_areas[:3], 1):  # Top 3 weakest
                recommendations.append(f"║  {i}. {area:<25} (Score: {score:.1f}/10)                          ║")
        
        return '\\n'.join(recommendations)
    
    
    def save_report(self, filename: Optional[str] = None):
        """Save comprehensive report to file"""
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"speaking_coach_report_{timestamp}.txt"
        
        report = self.get_comprehensive_report()
        
        with open(filename, 'w') as f:
            f.write(report)
        
        print(f"\\n✓ Report saved to: {filename}")
    
    
    def cleanup(self):
        """Clean up resources"""
        print("\nCleaning up resources...")
        
        # Cleanup models with error handling
        try:
            self.audio_model.cleanup()
        except Exception as e:
            print(f"Warning: Error cleaning up audio model: {e}")
            
        try:
            self.body_language_model.cleanup()
        except Exception as e:
            print(f"Warning: Error cleaning up body language model: {e}")
        
        print("✓ Cleanup complete.")

    def _create_audio_disabled_metrics(self) -> VerbalMetrics:
        """Return placeholder metrics when audio analysis is disabled."""
        return VerbalMetrics(
            tone_score=0.0,
            pitch_score=0.0,
            filler_words_score=0.0,
            pace_score=0.0,
            overall_score=0.0,
            feedback={
                'tone': 'Audio analysis disabled for this session.',
                'pitch': 'Audio analysis disabled for this session.',
                'pace': 'Audio analysis disabled for this session.',
                'filler_words': 'Audio analysis disabled for this session.'
            },
            detected_fillers=[],
            speech_rate=0.0,
            avg_pitch=0.0,
            pitch_variance=0.0
        )

    def _create_audio_pending_metrics(self) -> VerbalMetrics:
        """Use zero until speech has actually been observed and analyzed."""
        return VerbalMetrics(
            tone_score=0.0,
            pitch_score=0.0,
            filler_words_score=0.0,
            pace_score=0.0,
            overall_score=0.0,
            feedback={
                'tone': 'No speech analyzed yet.',
                'pitch': 'No speech analyzed yet.',
                'pace': 'No speech analyzed yet.',
                'filler_words': 'No speech analyzed yet.'
            },
            detected_fillers=[],
            speech_rate=0.0,
            avg_pitch=0.0,
            pitch_variance=0.0
        )

    def _create_no_video_metrics(self) -> BodyLanguageMetrics:
        """Return zero body-language scores until a person is detected."""
        return BodyLanguageMetrics(
            eye_contact_score=0.0,
            facial_expression_score=0.0,
            hand_movement_score=0.0,
            posture_score=0.0,
            overall_score=0.0,
            feedback={
                'eye_contact': 'No face detected.',
                'facial_expression': 'No face detected.',
                'hand_movement': 'No person detected.',
                'posture': 'No person detected.'
            }
        )