import os
import warnings

# Suppress ALL progress bars and logs BEFORE any imports
os.environ["TQDM_DISABLE"] = "1"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'

# Suppress specific warnings
warnings.filterwarnings("ignore")

from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import base64
import io

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})
# Force threading mode to avoid issues with TensorFlow/MediaPipe
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global coach instance
coach = None
running = False
session_starting = False
session_generation = 0
session_sid = None
initialization_error = None
coach_initialization_lock = threading.Lock()
session_lock = threading.Lock()
audio_queue_lock = threading.Lock()
audio_task_in_flight = False
audio_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='audio-worker')
video_queue_lock = threading.Lock()
video_task_in_flight = False
latest_video_slot = None
video_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='video-worker')


def _reset_runtime_queues(active_coach=None):
    """Clear pending video/audio queues and model buffers."""
    global audio_task_in_flight, latest_video_slot, video_task_in_flight
    with video_queue_lock:
        latest_video_slot = None
        video_task_in_flight = False
    with audio_queue_lock:
        audio_task_in_flight = False
    if active_coach is not None:
        active_coach.clear_buffers()


def initialize_coach():
    """Load expensive analysis models once and reuse them across sessions."""
    global coach

    with coach_initialization_lock:
        if coach is None:
            print("Initializing IntegratedSpeakingCoach...")
            # Import model dependencies only in the background initializer so
            # the HTTP server can bind its port without waiting for ML imports.
            from integrated_coach_system import IntegratedSpeakingCoach

            coach = IntegratedSpeakingCoach()
            print("IntegratedSpeakingCoach initialized successfully.")

    return coach


def get_coach_metrics(active_coach):
    """Read a consistent snapshot without blocking on Whisper inference."""
    return active_coach.get_current_metrics()


def get_coach_final_metrics(active_coach):
    """Read the final session snapshot after in-flight processors finish."""
    with active_coach.processing_lock:
        with active_coach.audio_lock:
            return active_coach.get_final_metrics()


def start_session_in_background(audio_enabled):
    """Initialize models and reset the session without blocking HTTP requests."""
    global running, session_starting, session_generation, session_sid, initialization_error

    try:
        active_coach = initialize_coach()
        _reset_runtime_queues(active_coach)
        active_coach.start_session(enable_audio=audio_enabled)
        with session_lock:
            session_generation += 1
            session_sid = None
            running = True
            session_starting = False
            initialization_error = None
        print("Analysis session is ready for video and audio streams.")
    except Exception as error:
        import traceback
        traceback.print_exc()
        with session_lock:
            running = False
            session_starting = False
            initialization_error = str(error)


def warmup_coach():
    """Load expensive model imports in the background after the server binds."""
    global initialization_error

    try:
        initialize_coach()
    except Exception as error:
        import traceback
        traceback.print_exc()
        with session_lock:
            initialization_error = str(error)

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    with session_lock:
        return jsonify({
            'status': 'healthy',
            'running': running,
            'starting': session_starting,
            'preloaded': coach is not None,
            'initialization_error': initialization_error
        })

@app.route('/api/start', methods=['POST'])
def start_analysis():
    """Initialize the integrated coaching system"""
    global running, session_starting, session_generation, session_sid, initialization_error
    
    try:
        data = request.get_json(silent=True) or {}
        audio_enabled = bool(data.get('audio_enabled', True))

        with session_lock:
            if session_starting:
                return jsonify({'status': 'initializing', 'message': 'Analysis models are still loading.'}), 202

            if coach is not None:
                # Models are already warmed up: reset and start immediately (even if already running).
                _reset_runtime_queues(coach)
                coach.start_session(enable_audio=audio_enabled)
                session_generation += 1
                session_sid = None
                running = True
                initialization_error = None
                return jsonify({'status': 'success', 'message': 'Analysis started'})

            session_starting = True
            initialization_error = None
            threading.Thread(
                target=start_session_in_background,
                args=(audio_enabled,),
                name='coach-session-start',
                daemon=True
            ).start()

        return jsonify({'status': 'initializing', 'message': 'Analysis is starting.'}), 202
    except Exception as e:
        with session_lock:
            session_starting = False
            initialization_error = str(e)
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/stop', methods=['POST'])
def stop_analysis():
    """Stop the coaching system but keep it ready for next session"""
    global coach, running, session_generation, session_sid

    with session_lock:
        if not running:
            return jsonify({'error': 'No analysis running'}), 400

        try:
            running = False
            session_generation += 1
            session_sid = None
            active_coach = coach
            _reset_runtime_queues()
            final_metrics = None
            if active_coach is not None:
                # Wait for in-flight analysis before snapshotting the final score, then clear buffers.
                final_metrics = get_coach_final_metrics(active_coach)
                active_coach.clear_buffers()

            print("Session stopped (coach remains loaded for next session)")
            response = {'status': 'stopped', 'message': 'Analysis stopped'}
            if final_metrics is not None:
                response['final_metrics'] = format_metrics(final_metrics)
            return jsonify(response)
        except Exception as e:
            import traceback
            print(f"Error in stop_analysis: {e}")
            traceback.print_exc()
            return jsonify({'error': str(e)}), 500

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """Get current analysis metrics (fallback for polling)"""
    global coach, running
    
    if not running or coach is None:
        return jsonify({'error': 'Analysis not running'}), 400
    
    try:
        metrics = get_coach_metrics(coach)
        
        if metrics is None:
            return jsonify({'error': 'Metrics not available yet'}), 202
        
        return jsonify(format_metrics(metrics))
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def get_status_from_score(score):
    """Helper to determine status from score"""
    if score >= 8.0:
        return 'good'
    elif score >= 5.0:
        return 'warning'
    else:
        return 'poor'

def format_metrics(metrics):
    """Helper to format metrics for JSON response"""
    return {
        'body_language': {
            'eye_contact': {
                'score': metrics.body_language.eye_contact_score,
                'status': get_status_from_score(metrics.body_language.eye_contact_score),
                'feedback': metrics.body_language.feedback.get('eye_contact', '')
            },
            'facial_expression': {
                'score': metrics.body_language.facial_expression_score,
                'status': get_status_from_score(metrics.body_language.facial_expression_score),
                'feedback': metrics.body_language.feedback.get('facial_expression', '')
            },
            'hand_movement': {
                'score': metrics.body_language.hand_movement_score,
                'status': get_status_from_score(metrics.body_language.hand_movement_score),
                'feedback': metrics.body_language.feedback.get('hand_movement', '')
            },
            'posture': {
                'score': metrics.body_language.posture_score,
                'status': get_status_from_score(metrics.body_language.posture_score),
                'feedback': metrics.body_language.feedback.get('posture', '')
            },
            'overall_score': metrics.body_language.overall_score
        },
        'verbal': {
            'tone': {
                'score': metrics.verbal.tone_score,
                'feedback': metrics.verbal.feedback.get('tone', '')
            },
            'pitch': {
                'score': metrics.verbal.pitch_score,
                'avg_pitch': metrics.verbal.avg_pitch,
                'feedback': metrics.verbal.feedback.get('pitch', '')
            },
            'pace': {
                'score': metrics.verbal.pace_score,
                'wpm': metrics.verbal.speech_rate,
                'feedback': metrics.verbal.feedback.get('pace', '')
            },
            'fillers': {
                'score': metrics.verbal.filler_words_score,
                'count': len(metrics.verbal.detected_fillers),
                'feedback': metrics.verbal.feedback.get('filler_words', '')
            },
            'overall_score': metrics.verbal.overall_score
        },
        'combined_score': metrics.combined_overall_score,
        'grade': metrics.grade,
        'timestamp': metrics.timestamp
    }

# --- SocketIO Events ---

@socketio.on('connect')
def handle_connect():
    print('Client connected')

@socketio.on('disconnect')
def handle_disconnect():
    global running, session_generation, session_sid
    print('Client disconnected')
    with session_lock:
        if running and request.sid == session_sid:
            running = False
            session_generation += 1
            session_sid = None
            _reset_runtime_queues(coach)
            print('Bound session ended on client disconnect.')


def _process_video_task():
    """Process only the latest queued video frame, dropping stale frames."""
    global video_task_in_flight, latest_video_slot
    try:
        while True:
            with video_queue_lock:
                slot = latest_video_slot
                latest_video_slot = None
                if slot is None:
                    video_task_in_flight = False
                    return

            data, expected_generation, sid = slot
            with session_lock:
                if not running or coach is None or session_generation != expected_generation:
                    continue
                active_coach = coach

            import cv2
            import numpy as np
            from PIL import Image

            t_start = time.perf_counter()
            if "," in data:
                _, encoded = data.split(",", 1)
            else:
                encoded = data

            image_data = base64.b64decode(encoded)
            image = Image.open(io.BytesIO(image_data))
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

            metrics = active_coach.process_external_frame(frame)
            elapsed = time.perf_counter() - t_start
            if metrics:
                with session_lock:
                    if not running or session_generation != expected_generation:
                        continue
                socketio.emit('metrics_update', format_metrics(metrics), to=sid)
                if active_coach.frame_count % 30 == 0:
                    print(f"[VideoStep] frame={active_coach.frame_count} elapsed={elapsed:.3f}s")
    except Exception as e:
        import traceback
        print(f"Error processing video frame: {e}")
        traceback.print_exc()
        with video_queue_lock:
            video_task_in_flight = False


@socketio.on('video_frame')
def handle_video_frame(data):
    global coach, running, session_sid, latest_video_slot, video_task_in_flight
    with session_lock:
        if not running or coach is None:
            return
        if session_sid is None:
            session_sid = request.sid
        elif request.sid != session_sid:
            return
        expected_generation = session_generation
        
    if not data:
        return

    with video_queue_lock:
        # Single-slot latest-frame queue: overwrites any unprocessed older frame
        latest_video_slot = (data, expected_generation, request.sid)
        if video_task_in_flight:
            return
        video_task_in_flight = True

    video_executor.submit(_process_video_task)

def _process_audio_task(active_coach, expected_generation, sid):
    """Run audio analysis off the SocketIO receiver thread without queuing backlog."""
    global audio_task_in_flight
    try:
        while True:
            with session_lock:
                if not running or session_generation != expected_generation:
                    return

            verbal_metrics = active_coach.analyze_pending_audio()
            if verbal_metrics is None:
                return

            with session_lock:
                if not running or session_generation != expected_generation:
                    return

            metrics = get_coach_metrics(active_coach)
            if metrics:
                with session_lock:
                    if not running or session_generation != expected_generation:
                        return
                socketio.emit('metrics_update', format_metrics(metrics), to=sid)

            if not active_coach.has_pending_audio():
                return
    except Exception as e:
        import traceback
        print(f"Error processing audio chunk: {e}")
        traceback.print_exc()
    finally:
        should_reschedule = False
        with audio_queue_lock:
            with session_lock:
                if running and session_generation == expected_generation and active_coach.has_pending_audio():
                    should_reschedule = True
                else:
                    audio_task_in_flight = False
        if should_reschedule:
            audio_executor.submit(_process_audio_task, active_coach, expected_generation, sid)


@socketio.on('audio_chunk')
def handle_audio_chunk(data):
    global coach, running, session_sid, audio_task_in_flight
    with session_lock:
        if not running or coach is None:
            return
        if session_sid is None:
            session_sid = request.sid
        elif request.sid != session_sid:
            return
        active_coach = coach
        expected_generation = session_generation
        
    if not data:
        return

    try:
        import numpy as np

        if isinstance(data, (bytes, bytearray, memoryview)):
            audio_data = np.frombuffer(data, dtype=np.float32).copy()
        else:
            audio_data = np.asarray(data, dtype=np.float32).copy()

        ready = active_coach.append_external_audio(audio_data)
        if not ready:
            return

        with audio_queue_lock:
            if audio_task_in_flight:
                return
            audio_task_in_flight = True

        audio_executor.submit(
            _process_audio_task,
            active_coach,
            expected_generation,
            request.sid,
        )
        
    except Exception as e:
        import traceback
        print(f"Error queuing audio chunk: {e}")
        traceback.print_exc()

if __name__ == '__main__':
    print("Starting Flask-SocketIO backend server on http://localhost:5000")
    print("CRITICAL: The server will NOT exit after stopping a session!")
    print("Press CTRL+C to quit manually.")
    # Bind the HTTP/socket server first, then start model warmup after a short delay
    # so Vite and the browser UI load immediately without CPU/disk contention.
    warmup_timer = threading.Timer(1.5, warmup_coach)
    warmup_timer.daemon = True
    warmup_timer.start()
    try:
        socketio.run(app, host='0.0.0.0', port=5000, debug=False, use_reloader=False)
    except KeyboardInterrupt:
        print("\nServer shutdown requested")
    except Exception as e:
        print(f"\n!!! FATAL SERVER ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        video_executor.shutdown(wait=False)
        audio_executor.shutdown(wait=False)
        print("Server stopped")