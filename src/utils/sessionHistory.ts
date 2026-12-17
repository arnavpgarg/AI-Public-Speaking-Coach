import { SessionRecord } from './sessionRecord';

const STORAGE_KEY = 'speaking_coach_session_history_v1';
export const MAX_HISTORY = 5;

function isValidRecord(item: unknown): item is SessionRecord {
  if (!item || typeof item !== 'object') return false;
  const r = item as Record<string, unknown>;
  return (
    typeof r.id === 'string' &&
    typeof r.timestamp === 'string' &&
    typeof r.durationSeconds === 'number' &&
    typeof r.combinedScore === 'number' &&
    typeof r.grade === 'string' &&
    Array.isArray(r.improvements)
  );
}

export function loadHistory(): SessionRecord[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(isValidRecord).slice(0, MAX_HISTORY);
  } catch {
    return [];
  }
}

export function saveSession(record: SessionRecord): SessionRecord[] {
  const existing = loadHistory().filter((item) => item.id !== record.id);
  const updated = [record, ...existing].slice(0, MAX_HISTORY);
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  } catch {
    // Ignore storage quota / privacy mode errors gracefully
  }
  return updated;
}

export function deleteSession(id: string): SessionRecord[] {
  const updated = loadHistory().filter((item) => item.id !== id);
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  } catch {
    // Ignore storage errors gracefully
  }
  return updated;
}
