import { SessionRecord, formatDurationMmSs } from './sessionRecord';

function toLatin1(text: string): string {
  return String(text ?? '').replace(/[^\x20-\xFF]/g, '');
}

function formatScore(score: number | null | undefined): string {
  if (score === null || score === undefined || !Number.isFinite(score)) {
    return 'N/A';
  }
  return `${score.toFixed(1)}/10`;
}

function formatReportFilename(isoTimestamp: string): string {
  const date = new Date(isoTimestamp);
  const valid = Number.isNaN(date.getTime()) ? new Date() : date;
  const dd = String(valid.getDate()).padStart(2, '0');
  const yyyy = String(valid.getFullYear());
  const mm = String(valid.getMonth() + 1).padStart(2, '0');
  const hh = String(valid.getHours()).padStart(2, '0');
  const min = String(valid.getMinutes()).padStart(2, '0');
  return `Speech_Analysis_Report_${dd}-${yyyy}-${mm}_${hh}-${min}.pdf`;
}

function formatDisplayDate(isoTimestamp: string): string {
  const date = new Date(isoTimestamp);
  if (Number.isNaN(date.getTime())) return 'N/A';
  return toLatin1(date.toLocaleString());
}

export async function generateReportPdf(record: SessionRecord): Promise<void> {
  const { jsPDF } = await import('jspdf');
  const doc = new jsPDF({ unit: 'mm', format: 'a4' });
  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();
  const margin = 16;
  const maxWidth = pageWidth - margin * 2;
  const bottomLimit = pageHeight - 18;
  let y = 18;

  const ensureSpace = (neededMm: number) => {
    if (y + neededMm > bottomLimit) {
      doc.addPage();
      y = 18;
    }
  };

  const writeWrapped = (text: string, fontSize: number, bold = false, indent = 0, extraGap = 2) => {
    doc.setFont('helvetica', bold ? 'bold' : 'normal');
    doc.setFontSize(fontSize);
    const lines = doc.splitTextToSize(toLatin1(text), maxWidth - indent) as string[];
    const lineHeight = fontSize * 0.42;
    for (const line of lines) {
      ensureSpace(lineHeight + 1);
      doc.text(line, margin + indent, y);
      y += lineHeight;
    }
    y += extraGap;
  };

  const writeSectionHeading = (title: string) => {
    ensureSpace(12);
    y += 2;
    doc.setDrawColor(200, 200, 200);
    doc.line(margin, y, pageWidth - margin, y);
    y += 5;
    writeWrapped(title, 13, true, 0, 2);
  };

  // Title & Metadata
  writeWrapped('AI Public Speaking Coach - Speech Analysis Report', 16, true, 0, 3);
  writeWrapped(`Date: ${formatDisplayDate(record.timestamp)}`, 10, false, 0, 1);
  writeWrapped(`Duration: ${formatDurationMmSs(record.durationSeconds)}`, 10, false, 0, 1);
  writeWrapped(`Overall Score: ${formatScore(record.combinedScore)}`, 12, true, 0, 1);
  writeWrapped(`Grade: ${toLatin1(record.grade || 'N/A')}`, 11, false, 0, 3);

  // Audio Analysis
  writeSectionHeading('Audio Analysis (Verbal Delivery)');
  if (!record.verbal) {
    writeWrapped('Not analysed', 10, false, 2, 2);
  } else {
    writeWrapped(`Overall Audio Score: ${formatScore(record.verbal.overall)}`, 11, true, 2, 2);
    writeWrapped(
      `Tone & Warmth: ${formatScore(record.verbal.tone.score)} - ${record.verbal.tone.feedback || 'N/A'}`,
      10,
      false,
      2,
      2
    );
    writeWrapped(
      `Pitch Variation (${Number.isFinite(record.verbal.pitch.avgPitch) ? `${record.verbal.pitch.avgPitch.toFixed(0)} Hz` : 'N/A'}): ${formatScore(record.verbal.pitch.score)} - ${record.verbal.pitch.feedback || 'N/A'}`,
      10,
      false,
      2,
      2
    );
    writeWrapped(
      `Pace (${Number.isFinite(record.verbal.pace.wpm) ? `${record.verbal.pace.wpm.toFixed(0)} WPM` : 'N/A'}): ${formatScore(record.verbal.pace.score)} - ${record.verbal.pace.feedback || 'N/A'}`,
      10,
      false,
      2,
      2
    );
    writeWrapped(
      `Filler Words (${Number.isFinite(record.verbal.fillers.count) ? `${record.verbal.fillers.count} detected` : 'N/A'}): ${formatScore(record.verbal.fillers.score)} - ${record.verbal.fillers.feedback || 'N/A'}`,
      10,
      false,
      2,
      2
    );
  }

  // Body Analysis
  writeSectionHeading('Body Analysis (Body Language)');
  if (!record.body) {
    writeWrapped('N/A', 10, false, 2, 2);
  } else {
    writeWrapped(`Overall Body Score: ${formatScore(record.body.overall)}`, 11, true, 2, 2);
    writeWrapped(
      `Eye Contact: ${formatScore(record.body.eyeContact.score)} - ${record.body.eyeContact.feedback || 'N/A'}`,
      10,
      false,
      2,
      2
    );
    writeWrapped(
      `Facial Expressions: ${formatScore(record.body.facialExpression.score)} - ${record.body.facialExpression.feedback || 'N/A'}`,
      10,
      false,
      2,
      2
    );
    writeWrapped(
      `Hand Gestures: ${formatScore(record.body.handMovement.score)} - ${record.body.handMovement.feedback || 'N/A'}`,
      10,
      false,
      2,
      2
    );
    writeWrapped(
      `Posture: ${formatScore(record.body.posture.score)} - ${record.body.posture.feedback || 'N/A'}`,
      10,
      false,
      2,
      2
    );
  }

  // Improvements Required
  writeSectionHeading('Improvements Required');
  const audioImprovements = record.improvements.filter((item) => item.category === 'Audio');
  const bodyImprovements = record.improvements.filter((item) => item.category === 'Body');

  if (record.improvements.length === 0) {
    writeWrapped('N/A', 10, false, 2, 2);
  } else {
    if (audioImprovements.length > 0) {
      writeWrapped('Audio:', 10, true, 2, 1);
      for (const item of audioImprovements) {
        const tag = item.isPolish ? ' [Polish]' : '';
        writeWrapped(
          `- ${item.label}${tag} (${formatScore(item.score)}): ${item.feedback || 'N/A'}`,
          10,
          false,
          5,
          1.5
        );
      }
    }
    if (bodyImprovements.length > 0) {
      writeWrapped('Body:', 10, true, 2, 1);
      for (const item of bodyImprovements) {
        const tag = item.isPolish ? ' [Polish]' : '';
        writeWrapped(
          `- ${item.label}${tag} (${formatScore(item.score)}): ${item.feedback || 'N/A'}`,
          10,
          false,
          5,
          1.5
        );
      }
    }
  }

  // Page numbers
  const totalPages = doc.getNumberOfPages();
  for (let i = 1; i <= totalPages; i += 1) {
    doc.setPage(i);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(9);
    doc.setTextColor(120);
    doc.text(`Page ${i} of ${totalPages}`, pageWidth / 2, pageHeight - 10, { align: 'center' });
  }

  doc.save(formatReportFilename(record.timestamp));
}
