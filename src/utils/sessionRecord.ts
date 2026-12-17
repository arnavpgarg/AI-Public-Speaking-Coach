export interface SessionImprovement {
  category: 'Audio' | 'Body';
  label: string;
  score: number;
  feedback: string;
  isPolish: boolean;
}

export interface SessionParameterMetric {
  score: number;
  feedback: string;
}

export interface SessionVerbalMetrics {
  overall: number;
  tone: SessionParameterMetric;
  pitch: SessionParameterMetric & { avgPitch: number };
  pace: SessionParameterMetric & { wpm: number };
  fillers: SessionParameterMetric & { count: number };
}

export interface SessionBodyMetrics {
  overall: number;
  eyeContact: SessionParameterMetric;
  facialExpression: SessionParameterMetric;
  handMovement: SessionParameterMetric;
  posture: SessionParameterMetric;
}

export interface SessionRecord {
  id: string;
  timestamp: string;
  durationSeconds: number;
  combinedScore: number;
  grade: string;
  verbal: SessionVerbalMetrics | null;
  body: SessionBodyMetrics | null;
  improvements: SessionImprovement[];
}

export interface FinalMetricsPayload {
  body_language?: {
    eye_contact: { score: number; feedback: string };
    facial_expression: { score: number; feedback: string };
    hand_movement: { score: number; feedback: string };
    posture: { score: number; feedback: string };
    overall_score: number;
  };
  verbal?: {
    tone: { score: number; feedback: string };
    pitch: { score: number; avg_pitch: number; feedback: string };
    pace: { score: number; wpm: number; feedback: string };
    fillers: { score: number; count: number; feedback: string };
    overall_score: number;
  };
  combined_score?: number;
  grade?: string;
}

const GOOD_SCORE_THRESHOLD = 8.0;

export function formatDurationMmSs(totalSeconds: number): string {
  const safe = Number.isFinite(totalSeconds) && totalSeconds > 0 ? Math.floor(totalSeconds) : 0;
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function buildSessionRecord(
  finalMetrics: FinalMetricsPayload,
  durationSeconds: number,
  audioEnabled: boolean
): SessionRecord {
  const id =
    typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;

  const verbal: SessionVerbalMetrics | null =
    audioEnabled && finalMetrics.verbal
      ? {
        overall: Number(finalMetrics.verbal.overall_score ?? 0),
        tone: {
          score: Number(finalMetrics.verbal.tone?.score ?? 0),
          feedback: finalMetrics.verbal.tone?.feedback ?? '',
        },
        pitch: {
          score: Number(finalMetrics.verbal.pitch?.score ?? 0),
          avgPitch: Number(finalMetrics.verbal.pitch?.avg_pitch ?? 0),
          feedback: finalMetrics.verbal.pitch?.feedback ?? '',
        },
        pace: {
          score: Number(finalMetrics.verbal.pace?.score ?? 0),
          wpm: Number(finalMetrics.verbal.pace?.wpm ?? 0),
          feedback: finalMetrics.verbal.pace?.feedback ?? '',
        },
        fillers: {
          score: Number(finalMetrics.verbal.fillers?.score ?? 0),
          count: Number(finalMetrics.verbal.fillers?.count ?? 0),
          feedback: finalMetrics.verbal.fillers?.feedback ?? '',
        },
      }
      : null;

  const body: SessionBodyMetrics | null = finalMetrics.body_language
    ? {
      overall: Number(finalMetrics.body_language.overall_score ?? 0),
      eyeContact: {
        score: Number(finalMetrics.body_language.eye_contact?.score ?? 0),
        feedback: finalMetrics.body_language.eye_contact?.feedback ?? '',
      },
      facialExpression: {
        score: Number(finalMetrics.body_language.facial_expression?.score ?? 0),
        feedback: finalMetrics.body_language.facial_expression?.feedback ?? '',
      },
      handMovement: {
        score: Number(finalMetrics.body_language.hand_movement?.score ?? 0),
        feedback: finalMetrics.body_language.hand_movement?.feedback ?? '',
      },
      posture: {
        score: Number(finalMetrics.body_language.posture?.score ?? 0),
        feedback: finalMetrics.body_language.posture?.feedback ?? '',
      },
    }
    : null;

  const candidates: Omit<SessionImprovement, 'isPolish'>[] = [];

  if (verbal) {
    candidates.push(
      { category: 'Audio', label: 'Tone & Warmth', score: verbal.tone.score, feedback: verbal.tone.feedback },
      { category: 'Audio', label: 'Pitch Variation', score: verbal.pitch.score, feedback: verbal.pitch.feedback },
      { category: 'Audio', label: 'Pace (WPM)', score: verbal.pace.score, feedback: verbal.pace.feedback },
      { category: 'Audio', label: 'Filler Words', score: verbal.fillers.score, feedback: verbal.fillers.feedback }
    );
  }

  if (body) {
    candidates.push(
      { category: 'Body', label: 'Eye Contact', score: body.eyeContact.score, feedback: body.eyeContact.feedback },
      { category: 'Body', label: 'Facial Expressions', score: body.facialExpression.score, feedback: body.facialExpression.feedback },
      { category: 'Body', label: 'Hand Gestures', score: body.handMovement.score, feedback: body.handMovement.feedback },
      { category: 'Body', label: 'Posture', score: body.posture.score, feedback: body.posture.feedback }
    );
  }

  candidates.sort((a, b) => a.score - b.score);

  const belowGood = candidates.filter((item) => item.score < GOOD_SCORE_THRESHOLD);
  const improvements: SessionImprovement[] =
    belowGood.length > 0
      ? belowGood.map((item) => ({ ...item, isPolish: false }))
      : candidates.slice(0, 2).map((item) => ({ ...item, isPolish: true }));

  return {
    id,
    timestamp: new Date().toISOString(),
    durationSeconds: Math.max(0, Math.round(durationSeconds)),
    combinedScore: Number(finalMetrics.combined_score ?? 0),
    grade: finalMetrics.grade ?? 'N/A',
    verbal,
    body,
    improvements,
  };
}
