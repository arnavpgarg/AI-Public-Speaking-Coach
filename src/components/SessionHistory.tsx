import React, { useEffect, useState } from 'react';
import { Calendar, Clock, Download, Trash2, TrendingUp } from 'lucide-react';
import { SessionRecord, formatDurationMmSs } from '../utils/sessionRecord';
import { deleteSession, loadHistory } from '../utils/sessionHistory';
import { generateReportPdf } from '../utils/reportPdf';

interface SessionHistoryProps {
  refreshKey: number;
}

const SessionHistory: React.FC<SessionHistoryProps> = ({ refreshKey }) => {
  const [records, setRecords] = useState<SessionRecord[]>(() => loadHistory());
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  useEffect(() => {
    setRecords(loadHistory());
  }, [refreshKey]);

  const handleConfirmDelete = (id: string) => {
    const updated = deleteSession(id);
    setRecords(updated);
    setConfirmDeleteId(null);
  };

  const formatTimestamp = (iso: string) => {
    const date = new Date(iso);
    return Number.isNaN(date.getTime()) ? 'Unknown date' : date.toLocaleString();
  };

  return (
    <section className="mt-8 bg-white rounded-2xl shadow-sm border border-gray-200 p-6">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h2 className="text-lg font-semibold text-gray-900">Last 5 Performances</h2>
          <p className="text-sm text-gray-500">Recent completed speaking sessions saved in your browser</p>
        </div>
        <TrendingUp className="text-gray-400" size={20} />
      </div>

      {records.length === 0 ? (
        <p className="text-sm text-gray-500 py-4">
          No past sessions yet. Complete an analysis to see it here.
        </p>
      ) : (
        <div className="space-y-4">
          {records.map((record) => {
            const topImprovements = record.improvements.slice(0, 3);
            const isConfirming = confirmDeleteId === record.id;

            return (
              <div
                key={record.id}
                className="rounded-xl border border-gray-200 p-4 flex flex-col md:flex-row md:items-center md:justify-between gap-4"
              >
                <div className="space-y-2 flex-1">
                  <div className="flex flex-wrap items-center gap-4 text-sm text-gray-600">
                    <span className="flex items-center gap-1.5 font-medium text-gray-900">
                      <Calendar size={15} className="text-gray-400" />
                      {formatTimestamp(record.timestamp)}
                    </span>
                    <span className="flex items-center gap-1.5">
                      <Clock size={15} className="text-gray-400" />
                      {formatDurationMmSs(record.durationSeconds)}
                    </span>
                    <span className="font-semibold text-gray-900">
                      {record.combinedScore.toFixed(1)} / 10.0
                    </span>
                    <span className="text-xs font-medium bg-gray-100 text-gray-700 px-2.5 py-0.5 rounded-full">
                      {record.grade}
                    </span>
                  </div>

                  {topImprovements.length > 0 && (
                    <div className="text-xs text-gray-600 space-y-1">
                      <span className="font-medium text-gray-700">Key areas of improvement:</span>
                      <ul className="list-disc list-inside space-y-0.5">
                        {topImprovements.map((item) => (
                          <li key={`${record.id}-${item.category}-${item.label}`}>
                            <span className="font-medium text-gray-700">
                              {item.label} ({item.score.toFixed(1)}/10):
                            </span>{' '}
                            {item.feedback}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>

                <div className="flex items-center gap-2 self-start md:self-center">
                  <button
                    type="button"
                    onClick={() => void generateReportPdf(record)}
                    className="px-3 py-2 rounded-xl text-sm font-medium bg-blue-50 text-blue-600 hover:bg-blue-100 transition-colors flex items-center gap-1.5"
                  >
                    <Download size={16} />
                    Download
                  </button>

                  {isConfirming ? (
                    <div className="flex items-center gap-1.5 bg-red-50 px-2.5 py-1.5 rounded-xl">
                      <span className="text-xs font-medium text-red-600">Delete?</span>
                      <button
                        type="button"
                        onClick={() => handleConfirmDelete(record.id)}
                        className="px-2 py-0.5 rounded-lg text-xs font-semibold bg-red-500 text-white hover:bg-red-600 transition-colors"
                      >
                        Yes
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(null)}
                        className="px-2 py-0.5 rounded-lg text-xs font-medium bg-white text-gray-600 hover:bg-gray-100 border border-gray-200 transition-colors"
                      >
                        No
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteId(record.id)}
                      className="px-3 py-2 rounded-xl text-sm font-medium bg-gray-100 text-gray-600 hover:bg-red-50 hover:text-red-600 transition-colors flex items-center gap-1.5"
                    >
                      <Trash2 size={16} />
                      Delete
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
};

export default SessionHistory;
