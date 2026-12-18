import React, { useState, useEffect, useRef, useCallback } from 'react';
import { CameraOff, AlertCircle, CheckCircle, TrendingUp, Mic, MicOff, Download } from 'lucide-react';
import io, { Socket } from 'socket.io-client';
import { SessionRecord, buildSessionRecord } from './utils/sessionRecord';
import { generateReportPdf } from './utils/reportPdf';
import { saveSession } from './utils/sessionHistory';
import SessionHistory from './components/SessionHistory';

// In production the backend serves the frontend, so use the same origin; local dev is unchanged.
const API_BASE_URL = import.meta.env.PROD ? '/api' : 'http://localhost:5000/api';
const SOCKET_URL = import.meta.env.PROD ? window.location.origin : 'http://localhost:5000';

const getStatusFromScore = (score: number): 'good' | 'warning' | 'poor' => {
  if (score >= 8) return 'good';
  if (score >= 5) return 'warning';
  return 'poor';
};

// --- Interfaces ---

interface MetricData {
  score: number;
  status: 'good' | 'warning' | 'poor' | 'neutral';
  feedback: string;
}

interface BodyMetricsState {
  eyeContact: MetricData;
  facialExpression: MetricData;
  handMovement: MetricData;
  posture: MetricData;
}

interface VerbalMetricData extends MetricData {
  avgPitch?: number;
  wpm?: number;
  count?: number;
}

interface VerbalMetricsState {
  tone: VerbalMetricData;
  pitch: VerbalMetricData;
  pace: VerbalMetricData;
  fillers: VerbalMetricData;
}

interface BackendBodyMetrics {
  eye_contact: MetricData;
  facial_expression: MetricData;
  hand_movement: MetricData;
  posture: MetricData;
  overall_score: number;
}

interface BackendVerbalMetrics {
  tone: { score: number; feedback: string };
  pitch: { score: number; feedback: string; avg_pitch: number };
  pace: { score: number; feedback: string; wpm: number };
  fillers: { score: number; feedback: string; count: number };
  overall_score: number;
}

interface BackendMetricsData {
  body_language?: BackendBodyMetrics;
  verbal?: BackendVerbalMetrics;
  combined_score?: number;
  grade?: string;
}

interface BackendHealthData {
  running: boolean;
  starting?: boolean;
  preloaded?: boolean;
  initialization_error?: string | null;
}

const BACKEND_POLL_INTERVAL_MS = 2000;
const METRICS_STALE_TIMEOUT_MS = 2000;
const MAX_CONSECUTIVE_POLL_FAILURES = 2;
const FRAME_IN_FLIGHT_TIMEOUT_MS = 1000;
const STOP_REQUEST_TIMEOUT_MS = 4000;

// Extend Window interface for webkitAudioContext
declare global {
  interface Window {
    webkitAudioContext: typeof AudioContext;
  }
}

const IntegratedSpeakingCoachDemo: React.FC = () => {
  const [isActive, setIsActive] = useState<boolean>(false);
  const [isStarting, setIsStarting] = useState<boolean>(false);
  const [serverReady, setServerReady] = useState<boolean>(false);
  const [serverOfflineMessage, setServerOfflineMessage] = useState<string>('Analysis server offline');
  const [audioEnabled, setAudioEnabled] = useState<boolean>(true);
  const [sessionStatus, setSessionStatus] = useState<string>('Ready to start session.');
  const [error, setError] = useState<string | null>(null);
  const [grade, setGrade] = useState<string | null>(null);
  const [hasFinalScore, setHasFinalScore] = useState<boolean>(false);
  const [lastSessionRecord, setLastSessionRecord] = useState<SessionRecord | null>(null);
  const [historyRefreshKey, setHistoryRefreshKey] = useState<number>(0);

  // Refs
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const socketRef = useRef<Socket | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const scriptProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const sourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const videoIntervalRef = useRef<number | null>(null);
  const isActiveRef = useRef<boolean>(false);
  const frameInFlightRef = useRef<boolean>(false);
  const frameSentAtRef = useRef<number>(0);
  const lastMetricsAtRef = useRef<number>(0);
  const consecutivePollFailuresRef = useRef<number>(0);
  const sessionStartAtRef = useRef<number | null>(null);
  const savedSessionRef = useRef<boolean>(false);

  // State
  const [bodyMetrics, setBodyMetrics] = useState<BodyMetricsState>({
    eyeContact: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...' },
    facialExpression: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...' },
    handMovement: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...' },
    posture: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...' }
  });
  const [bodyScore, setBodyScore] = useState<number>(0);

  const [verbalMetrics, setVerbalMetrics] = useState<VerbalMetricsState>({
    tone: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...' },
    pitch: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...', avgPitch: 0 },
    pace: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...', wpm: 0 },
    fillers: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...', count: 0 }
  });
  const [verbalScore, setVerbalScore] = useState<number>(0);
  const [combinedScore, setCombinedScore] = useState<number>(0);

  const resetAllScores = useCallback((feedbackText: string = 'Waiting for analysis...') => {
    setGrade(null);
    setBodyScore(0);
    setVerbalScore(0);
    setCombinedScore(0);
    setBodyMetrics({
      eyeContact: { score: 0, status: 'neutral', feedback: feedbackText },
      facialExpression: { score: 0, status: 'neutral', feedback: feedbackText },
      handMovement: { score: 0, status: 'neutral', feedback: feedbackText },
      posture: { score: 0, status: 'neutral', feedback: feedbackText }
    });
    setVerbalMetrics({
      tone: { score: 0, status: 'neutral', feedback: feedbackText },
      pitch: { score: 0, status: 'neutral', feedback: feedbackText, avgPitch: 0 },
      pace: { score: 0, status: 'neutral', feedback: feedbackText, wpm: 0 },
      fillers: { score: 0, status: 'neutral', feedback: feedbackText, count: 0 }
    });
  }, []);

  const releaseLocalMedia = useCallback(() => {
    if (videoIntervalRef.current !== null) {
      window.clearInterval(videoIntervalRef.current);
      videoIntervalRef.current = null;
    }
    frameInFlightRef.current = false;

    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    if (scriptProcessorRef.current) {
      scriptProcessorRef.current.onaudioprocess = null;
      scriptProcessorRef.current.disconnect();
      scriptProcessorRef.current = null;
    }
    if (sourceRef.current) {
      sourceRef.current.disconnect();
      sourceRef.current = null;
    }
    if (audioContextRef.current) {
      void audioContextRef.current.close();
      audioContextRef.current = null;
    }
  }, []);

  const handleBackendLoss = useCallback(() => {
    if (!isActiveRef.current) return;
    isActiveRef.current = false;
    setIsActive(false);
    setIsStarting(false);
    setHasFinalScore(false);
    setServerReady(false);
    setServerOfflineMessage('Analysis server offline');
    releaseLocalMedia();
    if (socketRef.current?.connected) {
      socketRef.current.disconnect();
    }
    resetAllScores('Analysis server unavailable');
    setError('Analysis server unavailable');
    setSessionStatus('Analysis server unavailable');
  }, [releaseLocalMedia, resetAllScores]);

  const updateMetrics = useCallback((data: BackendMetricsData) => {
    if (!data) return;

    // Update Body Metrics
    if (data.body_language) {
      const bl = data.body_language;
      setBodyMetrics({
        eyeContact: {
          score: bl.eye_contact.score,
          status: bl.eye_contact.status,
          feedback: bl.eye_contact.feedback
        },
        facialExpression: {
          score: bl.facial_expression.score,
          status: bl.facial_expression.status,
          feedback: bl.facial_expression.feedback
        },
        handMovement: {
          score: bl.hand_movement.score,
          status: bl.hand_movement.status,
          feedback: bl.hand_movement.feedback
        },
        posture: {
          score: bl.posture.score,
          status: bl.posture.status,
          feedback: bl.posture.feedback
        }
      });
      setBodyScore(bl.overall_score);
    }

    // Update Verbal Metrics
    if (data.verbal) {
      const v = data.verbal;
      setVerbalMetrics({
        tone: {
          score: v.tone.score,
          status: getStatusFromScore(v.tone.score),
          feedback: v.tone.feedback
        },
        pitch: {
          score: v.pitch.score,
          status: getStatusFromScore(v.pitch.score),
          feedback: v.pitch.feedback,
          avgPitch: v.pitch.avg_pitch
        },
        pace: {
          score: v.pace.score,
          status: getStatusFromScore(v.pace.score),
          feedback: v.pace.feedback,
          wpm: v.pace.wpm
        },
        fillers: {
          score: v.fillers.score,
          status: getStatusFromScore(v.fillers.score),
          feedback: v.fillers.feedback,
          count: v.fillers.count
        }
      });
      setVerbalScore(v.overall_score);
    }

    if (data.combined_score !== undefined) {
      setCombinedScore(data.combined_score);
    }
    if (data.grade) {
      setGrade(data.grade);
    }
  }, []);

  // Initialize SocketIO
  useEffect(() => {
    socketRef.current = io(SOCKET_URL, {
      transports: ['websocket'],
      autoConnect: false
    });

    socketRef.current.on('connect', () => {
      console.log('Socket connected');
    });

    socketRef.current.on('disconnect', () => {
      console.log('Socket disconnected');
      if (isActiveRef.current) {
        handleBackendLoss();
      }
    });

    socketRef.current.on('connect_error', () => {
      if (isActiveRef.current) {
        handleBackendLoss();
      }
    });

    socketRef.current.on('error', () => {
      if (isActiveRef.current) {
        handleBackendLoss();
      }
    });

    socketRef.current.on('metrics_update', (data: BackendMetricsData) => {
      if (!isActiveRef.current) return;
      frameInFlightRef.current = false;
      lastMetricsAtRef.current = Date.now();
      consecutivePollFailuresRef.current = 0;
      updateMetrics(data);
    });

    return () => {
      if (socketRef.current) {
        socketRef.current.disconnect();
      }
    };
  }, [handleBackendLoss, updateMetrics]);

  // Poll /api/health every ~2 s while idle so Start is disabled when backend is offline/warming
  useEffect(() => {
    if (isActive || isStarting) return;

    let mounted = true;
    const checkHealth = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/health`, { cache: 'no-store' });
        if (!response.ok) {
          if (mounted) {
            setServerReady(false);
            setServerOfflineMessage('Analysis server offline');
          }
          return;
        }
        const health = await response.json() as BackendHealthData;
        if (!mounted) return;
        if (health.initialization_error) {
          setServerReady(false);
          setServerOfflineMessage(`Analysis server error: ${health.initialization_error}`);
        } else if (health.preloaded) {
          setServerReady(true);
          setServerOfflineMessage('');
        } else {
          setServerReady(false);
          setServerOfflineMessage('Analysis server offline (warming up models...)');
        }
      } catch {
        if (mounted) {
          setServerReady(false);
          setServerOfflineMessage('Analysis server offline');
        }
      }
    };

    void checkHealth();
    const interval = window.setInterval(() => void checkHealth(), BACKEND_POLL_INTERVAL_MS);
    return () => {
      mounted = false;
      window.clearInterval(interval);
    };
  }, [isActive, isStarting]);

  // Poll the backend as well as receiving socket updates, and detect backend loss
  useEffect(() => {
    if (!isActive) return;

    let mounted = true;
    consecutivePollFailuresRef.current = 0;
    lastMetricsAtRef.current = Date.now();

    const pollMetrics = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/metrics`, { cache: 'no-store' });
        if (response.ok && mounted && isActiveRef.current) {
          consecutivePollFailuresRef.current = 0;
          lastMetricsAtRef.current = Date.now();
          updateMetrics(await response.json() as BackendMetricsData);
        } else if (!response.ok && mounted && isActiveRef.current) {
          consecutivePollFailuresRef.current += 1;
          if (consecutivePollFailuresRef.current >= MAX_CONSECUTIVE_POLL_FAILURES) {
            handleBackendLoss();
          }
        }
      } catch {
        if (mounted && isActiveRef.current) {
          consecutivePollFailuresRef.current += 1;
          if (consecutivePollFailuresRef.current >= MAX_CONSECUTIVE_POLL_FAILURES) {
            handleBackendLoss();
          }
        }
      }
    };

    void pollMetrics();
    const interval = window.setInterval(() => void pollMetrics(), 1000);
    const watchdog = window.setInterval(() => {
      if (mounted && isActiveRef.current && Date.now() - lastMetricsAtRef.current > METRICS_STALE_TIMEOUT_MS) {
        handleBackendLoss();
      }
    }, 500);
    return () => {
      mounted = false;
      window.clearInterval(interval);
      window.clearInterval(watchdog);
    };
  }, [handleBackendLoss, isActive, updateMetrics]);

  const startSession = async () => {
    let backendStartPromise: Promise<Error | null> | null = null;

    try {
      setIsStarting(true);
      setError(null);
      setHasFinalScore(false);
      setLastSessionRecord(null);
      savedSessionRef.current = false;
      sessionStartAtRef.current = null;
      setGrade(null);
      setBodyScore(0);
      setVerbalScore(0);
      setCombinedScore(0);
      setSessionStatus('Starting camera and analysis backend...');
      setBodyMetrics({
        eyeContact: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...' },
        facialExpression: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...' },
        handMovement: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...' },
        posture: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...' }
      });
      setVerbalMetrics({
        tone: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...' },
        pitch: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...', avgPitch: 0 },
        pace: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...', wpm: 0 },
        fillers: { score: 0, status: 'neutral', feedback: 'Waiting for analysis...', count: 0 }
      });

      // Start the camera preview and microphone with explicit speech-friendly constraints.
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
        audio: audioEnabled ? {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1
        } : false
      });
      if (audioEnabled) {
        const audioTrack = stream.getAudioTracks()[0];
        if (audioTrack) {
          console.log('Applied audio track settings:', audioTrack.getSettings());
        }
      }
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => undefined);
      }

      // Initialize and resume AudioContext within the Start Session user gesture
      // so audio capture starts immediately alongside video without autoplay suspension.
      if (audioEnabled) {
        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
        const audioContext = new AudioContextClass({ sampleRate: 16000 });
        audioContextRef.current = audioContext;
        if (audioContext.state === 'suspended') {
          await audioContext.resume().catch((err) => console.error('Unable to resume audio context:', err));
        }
      }

      setSessionStatus('Starting session...');
      backendStartPromise = (async (): Promise<Error | null> => {
        try {
          const response = await fetch(`${API_BASE_URL}/start`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ audio_enabled: audioEnabled })
          });
          const result = await response.json().catch(() => ({}));
          if (!response.ok) {
            throw new Error(result.error || 'Failed to start backend session');
          }
          if (result.status === 'success') {
            return null;
          }

          setSessionStatus('Loading analysis models...');

          const deadline = Date.now() + 10 * 60 * 1000;
          while (result.status === 'initializing' || Date.now() < deadline) {
            const healthResponse = await fetch(`${API_BASE_URL}/health`, { cache: 'no-store' });
            if (!healthResponse.ok) {
              throw new Error('Unable to check backend readiness');
            }
            const health = await healthResponse.json() as BackendHealthData;
            if (health.running) return null;
            if (health.initialization_error) {
              throw new Error(`Analysis model initialization failed: ${health.initialization_error}`);
            }
            if (Date.now() >= deadline) break;
            await new Promise(resolve => window.setTimeout(resolve, 300));
          }

          throw new Error('Timed out waiting for the analysis models to load');
        } catch (err: unknown) {
          return err instanceof Error ? err : new Error('Unable to connect to the analysis backend');
        }
      })();

      const backendStartError = await backendStartPromise;
      if (backendStartError) throw backendStartError;

      const socket = socketRef.current;
      if (!socket) {
        throw new Error('Unable to connect to the analysis stream');
      }
      setSessionStatus('Connecting to live analysis...');
      await new Promise<void>((resolve, reject) => {
        if (socket.connected) {
          resolve();
          return;
        }

        const timeout = window.setTimeout(() => {
          socket.off('connect', onConnect);
          socket.off('connect_error', onError);
          reject(new Error('Timed out connecting to the analysis stream'));
        }, 10000);
        const onConnect = () => {
          window.clearTimeout(timeout);
          socket.off('connect_error', onError);
          resolve();
        };
        const onError = () => {
          window.clearTimeout(timeout);
          socket.off('connect', onConnect);
          reject(new Error('Unable to connect to the analysis stream'));
        };

        socket.once('connect', onConnect);
        socket.once('connect_error', onError);
        socket.connect();
      });

      isActiveRef.current = true;
      frameInFlightRef.current = false;
      lastMetricsAtRef.current = Date.now();
      sessionStartAtRef.current = Date.now();
      consecutivePollFailuresRef.current = 0;
      setIsActive(true);
      setIsStarting(false);
      setSessionStatus('Session active. Analyzing...');
      startVideoStreaming();
      if (audioEnabled) {
        startAudioStreaming(stream);
      }

    } catch (err: unknown) {
      console.error('Error starting session:', err);
      const errorMessage = err instanceof Error ? err.message : 'Unknown error occurred';
      setError(errorMessage);
      setSessionStatus('Error starting session');
      isActiveRef.current = false;
      setIsActive(false);
      setIsStarting(false);
      releaseLocalMedia();
      if (socketRef.current) {
        socketRef.current.disconnect();
      }
      if (backendStartPromise) {
        const backendStartError = await backendStartPromise;
        if (!backendStartError) {
          void fetch(`${API_BASE_URL}/stop`, { method: 'POST' }).catch(() => undefined);
        }
      }
    }
  };

  const stopSession = async () => {
    isActiveRef.current = false;
    setIsActive(false);
    setSessionStatus('Finishing analysis...');

    const durationSeconds = sessionStartAtRef.current
      ? Math.max(0, Math.round((Date.now() - sessionStartAtRef.current) / 1000))
      : 0;
    sessionStartAtRef.current = null;

    releaseLocalMedia();

    // Call Backend Stop API with a timeout so UI never hangs if backend is unreachable
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), STOP_REQUEST_TIMEOUT_MS);
    try {
      const response = await fetch(`${API_BASE_URL}/stop`, {
        method: 'POST',
        signal: controller.signal
      });
      const result = await response.json();
      if (!response.ok) {
        throw new Error(result.error || 'Unable to stop the backend session');
      }
      if (result.final_metrics) {
        updateMetrics(result.final_metrics as BackendMetricsData);
        setHasFinalScore(true);
        const record = buildSessionRecord(result.final_metrics, durationSeconds, audioEnabled);
        setLastSessionRecord(record);
        if (!savedSessionRef.current) {
          savedSessionRef.current = true;
          saveSession(record);
          setHistoryRefreshKey((prev) => prev + 1);
        }
        setSessionStatus(`Session complete. Final score: ${Number(result.final_metrics.combined_score).toFixed(1)}/10.`);
      } else {
        setSessionStatus('Session stopped. No final score was available.');
      }
    } catch (err) {
      console.error('Error stopping backend:', err);
      setSessionStatus('Session stopped. Unable to retrieve the final score.');
    } finally {
      window.clearTimeout(timeoutId);
    }

    // Stop Socket
    if (socketRef.current) {
      socketRef.current.disconnect();
    }
  };

  const startVideoStreaming = () => {
    if (videoIntervalRef.current !== null) {
      window.clearInterval(videoIntervalRef.current);
    }
    videoIntervalRef.current = window.setInterval(() => {
      if (!isActiveRef.current || !streamRef.current) {
        if (videoIntervalRef.current !== null) {
          window.clearInterval(videoIntervalRef.current);
          videoIntervalRef.current = null;
        }
        return;
      }

      if (frameInFlightRef.current && Date.now() - frameSentAtRef.current < FRAME_IN_FLIGHT_TIMEOUT_MS) {
        return;
      }

      if (videoRef.current && videoRef.current.readyState >= 2 && canvasRef.current && socketRef.current?.connected) {
        const context = canvasRef.current.getContext('2d');
        if (context) {
          context.drawImage(videoRef.current, 0, 0, 640, 480);

          // Convert to base64
          const dataUrl = canvasRef.current.toDataURL('image/jpeg', 0.7);
          frameInFlightRef.current = true;
          frameSentAtRef.current = Date.now();
          socketRef.current.emit('video_frame', dataUrl);
        }
      }
    }, 100); // 10 FPS max with at most 1 frame in flight
  };

  const startAudioStreaming = (stream: MediaStream) => {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    const audioContext = audioContextRef.current ?? new AudioContextClass({ sampleRate: 16000 });
    audioContextRef.current = audioContext;
    if (audioContext.state === 'suspended') {
      void audioContext.resume().catch((err) => console.error('Unable to resume audio context:', err));
    }

    const source = audioContext.createMediaStreamSource(stream);
    sourceRef.current = source;

    // Create ScriptProcessor (bufferSize, inputChannels, outputChannels)
    const processor = audioContext.createScriptProcessor(4096, 1, 1);
    scriptProcessorRef.current = processor;

    processor.onaudioprocess = (e) => {
      if (!isActiveRef.current || !socketRef.current?.connected) return;

      const inputData = e.inputBuffer.getChannelData(0);
      const targetSampleRate = 16000;
      const sourceSampleRate = audioContext.sampleRate;
      let audioChunk = inputData;

      if (sourceSampleRate !== targetSampleRate) {
        const outputLength = Math.floor(inputData.length * targetSampleRate / sourceSampleRate);
        const resampled = new Float32Array(outputLength);
        for (let i = 0; i < outputLength; i += 1) {
          const sourcePosition = i * sourceSampleRate / targetSampleRate;
          const leftIndex = Math.floor(sourcePosition);
          const rightIndex = Math.min(leftIndex + 1, inputData.length - 1);
          const fraction = sourcePosition - leftIndex;
          resampled[i] = inputData[leftIndex] * (1 - fraction) + inputData[rightIndex] * fraction;
        }
        audioChunk = resampled;
      }

      // Send binary audio rather than a JSON array to avoid large, slow payloads.
      socketRef.current.emit('audio_chunk', audioChunk.slice());
    };

    source.connect(processor);
    processor.connect(audioContext.destination); // Needed for processing to happen
  };

  // Helper for status colors
  const getStatusColor = (status: string) => {
    switch (status) {
      case 'good': return { text: 'text-green-500', bg: 'bg-green-500' };
      case 'warning': return { text: 'text-yellow-500', bg: 'bg-yellow-500' };
      case 'poor': return { text: 'text-red-500', bg: 'bg-red-500' };
      default: return { text: 'text-gray-400', bg: 'bg-gray-400' };
    }
  };

  const getScoreColor = (score: number) => {
    if (score >= 8) return 'text-green-600';
    if (score >= 5) return 'text-yellow-600';
    return 'text-red-600';
  };

  return (
    <div className="min-h-screen bg-gray-50 p-8 font-sans">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <header className="mb-8 flex justify-between items-center">
          <div>
            <h1 className="text-3xl font-bold text-gray-900">AI Public Speaking Coach</h1>
            <p className="text-gray-600 mt-2">Real-time analysis of your body language and verbal delivery</p>
          </div>
          <div className="flex items-center gap-4">
            <div className={`px-4 py-2 rounded-full flex items-center gap-2 ${isActive ? 'bg-green-100 text-green-700' : isStarting ? 'bg-blue-100 text-blue-700' : 'bg-gray-100 text-gray-700'}`}>
              <div className={`w-3 h-3 rounded-full ${isActive ? 'bg-green-500 animate-pulse' : isStarting ? 'bg-blue-500 animate-pulse' : 'bg-gray-400'}`}></div>
              <span className="font-medium">{isActive ? 'Live Analysis' : isStarting ? 'Starting' : 'Standby'}</span>
            </div>
          </div>
        </header>

        {/* Main Content Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">

          {/* Left Column: Video Feed & Controls */}
          <div className="lg:col-span-2 space-y-6">
            <div className="bg-white rounded-2xl shadow-sm border border-gray-200 overflow-hidden relative">
              <div className="aspect-video bg-gray-900 relative flex items-center justify-center">
                {/* Video Element */}
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  className={`w-full h-full object-cover ${!isActive && !isStarting ? 'opacity-50' : ''}`}
                />

                {/* Hidden Canvas for frame capture */}
                <canvas ref={canvasRef} width="640" height="480" className="hidden" />

                {!isActive && !isStarting && (
                  <div className="absolute inset-0 flex flex-col items-center justify-center text-white">
                    <CameraOff size={48} className="mb-4 opacity-50" />
                    <p className="text-lg font-medium">Camera is off</p>
                  </div>
                )}
                {isStarting && (
                  <div className="absolute bottom-4 left-4 rounded-lg bg-black/60 px-3 py-2 text-sm text-white">
                    {sessionStatus}
                  </div>
                )}

                {/* Overlay Status */}
                {isActive && (
                  <div className="absolute top-4 right-4 bg-black/50 backdrop-blur-sm text-white px-3 py-1.5 rounded-lg text-sm font-medium flex items-center gap-2">
                    <div className="w-2 h-2 bg-red-500 rounded-full animate-pulse"></div>
                    REC
                  </div>
                )}
              </div>

              {/* Controls */}
              <div className="p-6 border-t border-gray-100">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-4">
                    <button
                      disabled={isStarting || isActive}
                      onClick={() => setAudioEnabled(!audioEnabled)}
                      className={`p-3 rounded-xl transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${audioEnabled ? 'bg-blue-50 text-blue-600 hover:bg-blue-100' : 'bg-gray-100 text-gray-500 hover:bg-gray-200'}`}
                    >
                      {audioEnabled ? <Mic size={24} /> : <MicOff size={24} />}
                    </button>
                    <div className="text-sm text-gray-500">
                      {!isActive && !isStarting && !serverReady ? serverOfflineMessage : sessionStatus}
                      {error && <span className="text-red-500 ml-2">{error}</span>}
                    </div>
                  </div>

                  <button
                    onClick={isActive ? stopSession : startSession}
                    disabled={isStarting || (!isActive && !serverReady)}
                    className={`px-8 py-3 rounded-xl font-semibold text-white transition-all transform active:scale-95 ${isActive
                      ? 'bg-red-500 hover:bg-red-600 shadow-lg shadow-red-500/20'
                      : 'bg-blue-600 hover:bg-blue-700 shadow-lg shadow-blue-600/20 disabled:cursor-not-allowed disabled:opacity-60'
                      }`}
                  >
                    {isStarting ? 'Starting…' : isActive ? 'End Session' : 'Start Session'}
                  </button>
                </div>
              </div>
            </div>

            {/* Overall Score Card */}
            <div className="bg-white rounded-2xl shadow-sm border border-gray-200 p-6">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-lg font-semibold text-gray-900">{hasFinalScore ? 'Final Session Score' : 'Overall Performance'}</h3>
                <div className="flex items-center gap-3">
                  {hasFinalScore && lastSessionRecord && (
                    <button
                      type="button"
                      onClick={() => void generateReportPdf(lastSessionRecord)}
                      className="px-4 py-2 rounded-xl text-sm font-semibold bg-blue-600 text-white hover:bg-blue-700 transition-colors flex items-center gap-2"
                    >
                      <Download size={16} />
                      Download Report
                    </button>
                  )}
                  <TrendingUp className="text-gray-400" size={20} />
                </div>
              </div>
              <div className="flex items-end gap-4">
                <div className="text-5xl font-bold text-gray-900">{combinedScore.toFixed(1)}</div>
                <div className="text-sm text-gray-500 mb-2">/ 10.0</div>
              </div>
              {grade && <p className="mt-2 text-sm font-medium text-gray-600">Grade: {grade}</p>}
              <div className="mt-4 h-2 bg-gray-100 rounded-full overflow-hidden">
                <div
                  className={`h-full bg-gradient-to-r from-blue-500 to-purple-500 ${combinedScore === 0 ? '' : 'transition-all duration-500'}`}
                  style={{ width: `${combinedScore * 10}%` }}
                ></div>
              </div>
            </div>
          </div>

          {/* Right Column: Real-time Metrics */}
          <div className="space-y-6">

            {/* Body Language Section */}
            <div className="bg-white rounded-2xl shadow-sm border border-gray-200 p-6">
              <div className="flex items-center justify-between mb-6">
                <h3 className="text-lg font-semibold text-gray-900">Body Language</h3>
                <span className={`text-xl font-bold ${getScoreColor(bodyScore)}`}>{bodyScore.toFixed(1)}</span>
              </div>

              <div className="space-y-6">
                <MetricItem
                  label="Eye Contact"
                  metric={bodyMetrics.eyeContact}
                  icon={<CheckCircle size={16} />}
                  colors={getStatusColor(bodyMetrics.eyeContact.status)}
                />
                <MetricItem
                  label="Facial Expressions"
                  metric={bodyMetrics.facialExpression}
                  icon={<CheckCircle size={16} />}
                  colors={getStatusColor(bodyMetrics.facialExpression.status)}
                />
                <MetricItem
                  label="Hand Gestures"
                  metric={bodyMetrics.handMovement}
                  icon={<CheckCircle size={16} />}
                  colors={getStatusColor(bodyMetrics.handMovement.status)}
                />
                <MetricItem
                  label="Posture"
                  metric={bodyMetrics.posture}
                  icon={<CheckCircle size={16} />}
                  colors={getStatusColor(bodyMetrics.posture.status)}
                />
              </div>
            </div>

            {/* Verbal Delivery Section */}
            <div className="bg-white rounded-2xl shadow-sm border border-gray-200 p-6">
              <div className="flex items-center justify-between mb-6">
                <h3 className="text-lg font-semibold text-gray-900">Verbal Delivery</h3>
                <span className={`text-xl font-bold ${getScoreColor(verbalScore)}`}>{verbalScore.toFixed(1)}</span>
              </div>

              <div className="space-y-6">
                <MetricItem
                  label="Tone & Warmth"
                  metric={verbalMetrics.tone}
                  icon={<Mic size={16} />}
                  colors={getStatusColor(verbalMetrics.tone.status)}
                />
                <MetricItem
                  label="Pitch Variation"
                  metric={verbalMetrics.pitch}
                  icon={<TrendingUp size={16} />}
                  colors={getStatusColor(verbalMetrics.pitch.status)}
                  detail={`${verbalMetrics.pitch.avgPitch?.toFixed(0) || 0} Hz`}
                />
                <MetricItem
                  label="Pace (WPM)"
                  metric={verbalMetrics.pace}
                  icon={<TrendingUp size={16} />}
                  colors={getStatusColor(verbalMetrics.pace.status)}
                  detail={`${verbalMetrics.pace.wpm?.toFixed(0) || 0} WPM`}
                />
                <MetricItem
                  label="Filler Words"
                  metric={verbalMetrics.fillers}
                  icon={<AlertCircle size={16} />}
                  colors={getStatusColor(verbalMetrics.fillers.status)}
                  detail={`${verbalMetrics.fillers.count || 0} detected`}
                />
              </div>
            </div>

          </div>
        </div>

        <SessionHistory refreshKey={historyRefreshKey} />
      </div>
    </div>
  );
};
const getStatusColor = (status: string) => {
  switch (status) {
    case 'good': return { text: 'text-green-500', bg: 'bg-green-500' };
    case 'warning': return { text: 'text-yellow-500', bg: 'bg-yellow-500' };
    case 'poor': return { text: 'text-red-500', bg: 'bg-red-500' };
    default: return { text: 'text-gray-400', bg: 'bg-gray-400' };
  }
};

const getScoreColor = (score: number) => {
  if (score >= 8.0) return 'text-green-500';
  if (score >= 5.0) return 'text-yellow-500';
  return 'text-red-500';
};

interface MetricItemProps {
  label: string;
  metric: MetricData;
  icon: React.ReactNode;
  colors: { text: string; bg: string };
  detail?: string;
}

const MetricItem: React.FC<MetricItemProps> = ({ label, metric, icon, colors, detail }) => (
  <div>
    <div className="flex justify-between items-center mb-1">
      <span className="text-sm font-medium text-gray-700 flex items-center gap-2">
        {label}
        {detail && <span className="text-xs bg-gray-100 px-2 py-0.5 rounded text-gray-600">{detail}</span>}
      </span>
      <span className={`text-sm font-bold ${colors.text}`}>{metric.score.toFixed(1)}</span>
    </div>
    <div className="h-1.5 bg-gray-100 rounded-full overflow-hidden mb-2">
      <div
        className={`h-full rounded-full ${metric.score === 0 ? '' : 'transition-all duration-500'} ${colors.bg}`}
        style={{ width: `${metric.score * 10}%` }}
      ></div>
    </div>
    <p className="text-xs text-gray-500 leading-relaxed">{metric.feedback}</p>
  </div>
);

export default IntegratedSpeakingCoachDemo;