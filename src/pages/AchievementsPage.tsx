import { User } from 'firebase/auth';
import {
  ArrowRight,
  Award,
  CheckCircle2,
  ClipboardCheck,
  Cloud,
  Copy,
  Download,
  ExternalLink,
  Eye,
  Lock,
  LogIn,
  LogOut,
  Printer,
  ShieldAlert,
  ShieldCheck,
  UserCheck,
} from 'lucide-react';
import { useMemo, useState } from 'react';
import { CertificateCardA4 } from '../components/CertificateCardA4';
import { FirestoreConnectionState } from '../firebase';
import { ALL_ALGORITHMS } from '../data/algorithms';
import { CERTIFICATE_TRACKS, CertificateTrackSpec } from '../data/certificateTracks';
import { DATA_SCIENCE_LESSONS, FOUNDATIONS_LESSONS } from '../data/curriculumFoundations';
import { PYTHON_LESSONS } from '../data/curriculumPython';
import { MATH_TOPICS } from '../data/mathUniversity';
import { AppRoute, CertificateTrackId, IssuedCertificate, UserProgress } from '../types';
import { downloadCertificatePdf } from '../utils/certificatePdf';
import {
  buildOwnerDemoPreviewCertificate,
  computeEarnedBadges,
  computeOverallProgress,
  evaluateTrackEligibility,
  formatCertificateDate,
} from '../utils/progressStore';

interface AchievementsPageProps {
  progress: UserProgress;
  authUser: User | null;
  isAdminVerified?: boolean;
  cloudSyncing: boolean;
  firestoreConnState?: FirestoreConnectionState;
  onRetryConnection?: () => void;
  suppressPagePrint?: boolean;
  onSignInGoogle: () => void;
  onSignOutGoogle: () => void;
  onUpdateName: (name: string) => void;
  onRecordCertificateExam: (trackId: CertificateTrackId, score: number, total: number) => void;
  onNavigate: (route: AppRoute, targetId?: string) => void;
  onOpenVerify: (certId: string) => void;
  onPreviewCertificate: (cert: IssuedCertificate) => void;
}

export function AchievementsPage({
  progress,
  authUser,
  isAdminVerified = false,
  cloudSyncing,
  firestoreConnState = 'connecting',
  onRetryConnection,
  suppressPagePrint = false,
  onSignInGoogle,
  onSignOutGoogle,
  onUpdateName,
  onRecordCertificateExam,
  onNavigate,
  onOpenVerify,
  onPreviewCertificate,
}: AchievementsPageProps) {
  const [selectedTrackId, setSelectedTrackId] = useState<CertificateTrackId>(CERTIFICATE_TRACKS[0].id);
  const [takingExamTrackId, setTakingExamTrackId] = useState<CertificateTrackId | null>(null);
  const [examAnswers, setExamAnswers] = useState<Record<string, number>>({});
  const [examSubmitted, setExamSubmitted] = useState<boolean>(false);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [showDemoInline, setShowDemoInline] = useState<boolean>(false);

  const allLessonsMap = useMemo(() => {
    const map = new Map<string, string>();
    [...FOUNDATIONS_LESSONS, ...PYTHON_LESSONS, ...DATA_SCIENCE_LESSONS].forEach((l) => map.set(l.id, l.title));
    return map;
  }, []);

  const allMathMap = useMemo(() => {
    const map = new Map<string, string>();
    MATH_TOPICS.forEach((m) => map.set(m.id, m.title));
    return map;
  }, []);

  const allAlgoMap = useMemo(() => {
    const map = new Map<string, string>();
    ALL_ALGORITHMS.forEach((a) => map.set(a.id, a.name));
    return map;
  }, []);

  const selectedTrack: CertificateTrackSpec =
    CERTIFICATE_TRACKS.find((t) => t.id === selectedTrackId) ?? CERTIFICATE_TRACKS[0];

  const eligibilities = useMemo(() => {
    const map = new Map<CertificateTrackId, ReturnType<typeof evaluateTrackEligibility>>();
    for (const tr of CERTIFICATE_TRACKS) {
      map.set(tr.id, evaluateTrackEligibility(tr, progress));
    }
    return map;
  }, [progress]);

  const issuedMap = useMemo(() => {
    const map = new Map<CertificateTrackId, IssuedCertificate>();
    for (const c of progress.issuedCertificates) {
      if (c.certificateType === 'official') {
        map.set(c.trackId, c);
      }
    }
    return map;
  }, [progress.issuedCertificates]);

  const activeEligibility = eligibilities.get(selectedTrack.id)!;
  const activeIssuedCert = issuedMap.get(selectedTrack.id);
  const badges = computeEarnedBadges(progress);
  const overall = computeOverallProgress(progress);
  const demoCert = progress.issuedDemoCertificate;

  const enrollmentDisplay = progress.enrolledDateISO
    ? formatCertificateDate(progress.enrolledDateISO)
    : 'Not Recorded';

  const startExam = (trackId: CertificateTrackId) => {
    setTakingExamTrackId(trackId);
    setExamAnswers({});
    setExamSubmitted(false);
  };

  const handleSubmitExam = (track: CertificateTrackSpec) => {
    let score = 0;
    for (const q of track.examQuestions) {
      if (examAnswers[q.id] === q.correctIndex) score++;
    }
    setExamSubmitted(true);
    onRecordCertificateExam(track.id, score, track.examQuestions.length);
  };

  const handleDownloadPdf = async (cert: IssuedCertificate) => {
    setDownloadingId(cert.certificateId);
    try {
      await downloadCertificatePdf(cert);
    } finally {
      setDownloadingId(null);
    }
  };

  const handleCopyVerifyLink = async (cert: IssuedCertificate) => {
    try {
      await navigator.clipboard.writeText(cert.verificationUrl);
      setCopiedId(cert.certificateId);
      setTimeout(() => setCopiedId(null), 2000);
    } catch {
      onOpenVerify(cert.certificateId);
    }
  };

  const activeExamTrack = takingExamTrackId
    ? CERTIFICATE_TRACKS.find((t) => t.id === takingExamTrackId) ?? null
    : null;

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-8">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-5 border-b border-white/10 pb-6">
        <div className="space-y-1.5 max-w-2xl">
          <div className="text-xs font-semibold uppercase tracking-wider text-[#E2C068]">
            ALS AI (Artificial Learning Systems) · Issued via ALOK ML LAB
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white text-balance">
            My Achievements, Demo Preview &amp; Official Certificates
          </h1>
          <p className="text-sm text-slate-300">
            Reach <strong className="text-white">60% overall completion</strong> to preview a Sample Demo Certificate, or
            complete mandatory coursework and pass verification exams with{' '}
            <strong className="text-white">&gt;= 90%</strong> to earn official ALS AI credentials.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {authUser ? (
            firestoreConnState === 'offline' || firestoreConnState === 'error' ? (
              <div className="inline-flex items-center gap-2.5 px-3.5 py-2 rounded-lg bg-amber-950/40 border border-amber-500/45 text-xs">
                <ShieldAlert className="w-4 h-4 text-amber-400" />
                <span className="text-amber-200 font-medium">Cloud Offline</span>
                {onRetryConnection && (
                  <button
                    type="button"
                    onClick={onRetryConnection}
                    className="text-amber-100 hover:text-white underline underline-offset-2 font-semibold cursor-pointer"
                  >
                    Retry Sync
                  </button>
                )}
                <button
                  type="button"
                  onClick={onSignOutGoogle}
                  className="text-slate-300 hover:text-white inline-flex items-center gap-1 ml-1 cursor-pointer"
                  title="Sign out"
                >
                  <LogOut className="w-3.5 h-3.5" />
                </button>
              </div>
            ) : (
              <div className="inline-flex items-center gap-2.5 px-3.5 py-2 rounded-lg bg-emerald-950/35 border border-emerald-500/40 text-xs">
                <Cloud className="w-4 h-4 text-emerald-400" />
                <span className="text-emerald-200 font-medium truncate max-w-[180px]">
                  {cloudSyncing
                    ? 'Syncing Firestore...'
                    : firestoreConnState === 'connecting'
                      ? 'Connecting Firestore...'
                      : authUser.email || 'Firestore Connected'}
                </span>
                <button
                  type="button"
                  onClick={onSignOutGoogle}
                  className="text-slate-300 hover:text-white inline-flex items-center gap-1 ml-1 cursor-pointer"
                  title="Sign out"
                >
                  <LogOut className="w-3.5 h-3.5" />
                </button>
              </div>
            )
          ) : (
            <button
              type="button"
              onClick={onSignInGoogle}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#0A162E] hover:bg-[#13284F] border border-[#C8A046]/50 text-xs font-semibold text-white cursor-pointer whitespace-nowrap"
            >
              <LogIn className="w-4 h-4 text-[#E2C068]" />
              Connect Google Account (Save to Firestore)
            </button>
          )}

          <button
            type="button"
            onClick={() => onNavigate('verify')}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#121216] hover:bg-white/10 border border-white/15 text-xs font-semibold text-white cursor-pointer whitespace-nowrap"
          >
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
            Verify Certificate ID
          </button>
        </div>
      </div>

      {/* Recipient Name, Real Enrollment Date & Summary Metrics */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        <div className="lg:col-span-6 p-5 rounded-xl bg-[#121216] border border-white/10 flex flex-col justify-between gap-4">
          <div className="flex items-start gap-3">
            <UserCheck className="w-5 h-5 text-[#E2C068] shrink-0 mt-0.5" />
            <div className="space-y-1">
              <div className="text-sm font-bold text-white">Student Name &amp; Enrollment Record</div>
              <p className="text-xs text-slate-400">
                Course Start Date: <strong className="text-slate-200">{enrollmentDisplay}</strong> · Newly generated
                certificates print the exact name below.
              </p>
            </div>
          </div>
          <input
            type="text"
            value={progress.learnerName}
            onChange={(e) => onUpdateName(e.target.value)}
            placeholder="Enter student full name (e.g., Alok Kumar)"
            aria-label="Full name printed on certificates"
            className="w-full bg-[#08080A] border border-white/15 focus:border-[#E2C068] rounded-lg px-3.5 py-2 text-sm text-white placeholder-slate-500 focus:outline-none"
          />
        </div>

        <div className="lg:col-span-6 grid grid-cols-3 gap-4">
          <div className="p-5 rounded-xl bg-[#121216] border border-white/10 flex flex-col justify-between">
            <div className="text-xs text-slate-400">Overall Course</div>
            <div className="text-3xl font-mono tabular-nums font-bold text-sky-400">{overall.overallPct}%</div>
            <div className="text-xs text-slate-400 tabular-nums">
              {overall.completedTotal} / {overall.grandTotal} items
            </div>
          </div>
          <div className="p-5 rounded-xl bg-[#121216] border border-white/10 flex flex-col justify-between">
            <div className="text-xs text-slate-400">Official Certs</div>
            <div className="text-3xl font-mono tabular-nums font-bold text-[#E2C068]">
              {progress.issuedCertificates.length} / {CERTIFICATE_TRACKS.length}
            </div>
            <div className="text-xs text-slate-400">Earned (&gt;= 90%)</div>
          </div>
          <div className="p-5 rounded-xl bg-[#121216] border border-white/10 flex flex-col justify-between">
            <div className="text-xs text-slate-400">90%+ Exams</div>
            <div className="text-3xl font-mono tabular-nums font-bold text-emerald-400">
              {Object.values(progress.certificateExamResults).filter((r) => r.passed).length} / 8
            </div>
            <div className="text-xs text-slate-400">Verified passes</div>
          </div>
        </div>
      </div>

      {/* SECTION: 60% COMPLETION DEMO CERTIFICATE (STRICTLY SEPARATE FROM OFFICIAL CERTIFICATES) */}
      <section className="rounded-2xl bg-[#0B162C]/80 border border-[#C8A046]/45 p-5 sm:p-7 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="space-y-1.5 max-w-2xl">
            <div className="inline-flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-amber-300">
              <ShieldAlert className="w-4 h-4" />
              Sample – Demo Certificate · Unlocks at 60% Course Progress (No 90% Exam Required)
            </div>
            <h2 className="font-display text-xl sm:text-2xl font-bold text-white">
              ALS AI Demo Certificate — Complete Machine Learning Program
            </h2>
            <p className="text-xs sm:text-sm text-slate-300">
              For preview and design testing only, not an earned qualification. Automatically unlocks at{' '}
              <strong className="text-white">60% overall completion</strong> and displays{' '}
              <span className="font-mono text-amber-300">DEMO – NOT OFFICIALLY VERIFIED</span>.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            {demoCert ? (
              <>
                <button
                  type="button"
                  onClick={() => onPreviewCertificate(demoCert)}
                  className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] text-xs font-extrabold cursor-pointer whitespace-nowrap"
                >
                  <Eye className="w-4 h-4" />
                  View My Demo Certificate
                </button>
                <button
                  type="button"
                  onClick={() => setShowDemoInline((v) => !v)}
                  className="inline-flex items-center gap-2 px-3.5 py-2.5 rounded-lg border border-white/20 hover:bg-white/10 text-xs font-semibold text-white cursor-pointer whitespace-nowrap"
                >
                  {showDemoInline ? 'Hide Inline Preview' : 'Toggle Inline Preview'}
                </button>
              </>
            ) : (
              <div className="px-4 py-3 rounded-xl bg-[#08080A] border border-white/15 space-y-1.5 min-w-[260px]">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-300 font-semibold">Progress Toward 60% Demo</span>
                  <span className="font-mono font-bold text-amber-300 tabular-nums">{overall.overallPct}% / 60%</span>
                </div>
                <div className="h-2 rounded-full bg-white/10 overflow-hidden">
                  <div
                    className="h-full bg-[#C8A046] rounded-full"
                    style={{ width: `${Math.min(100, Math.round((overall.overallPct / 60) * 100))}%` }}
                  />
                </div>
                <div className="text-[11px] text-slate-400 font-mono tabular-nums">
                  Complete {Math.max(0, Math.ceil(overall.grandTotal * 0.6) - overall.completedTotal)} more study item(s)
                </div>
              </div>
            )}

            {isAdminVerified && (
              <button
                type="button"
                onClick={() => onPreviewCertificate(buildOwnerDemoPreviewCertificate(progress))}
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#0A162E] hover:bg-[#13284F] border border-[#E2C068]/60 text-[#E2C068] text-xs font-bold cursor-pointer whitespace-nowrap"
              >
                <Eye className="w-4 h-4" />
                Owner Preview ({overall.overallPct}% Demo)
              </button>
            )}
          </div>
        </div>

        {demoCert && showDemoInline && (
          <div className="space-y-4 pt-2 border-t border-white/10">
            <CertificateCardA4 certificate={demoCert} forPrint={!suppressPagePrint} />
            <div className="flex flex-wrap items-center justify-between gap-3 bg-[#08080A] border border-white/10 rounded-xl p-4">
              <div className="text-xs space-y-0.5">
                <div className="font-mono font-bold text-white">
                  {demoCert.certificateId} · <span className="text-amber-300">{demoCert.verificationStatus}</span>
                </div>
                <div className="text-slate-400">
                  Start: {demoCert.courseStartDate} · Demo Date: {demoCert.courseEndDate} · Completion:{' '}
                  {demoCert.completionPct}%
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleDownloadPdf(demoCert)}
                  disabled={downloadingId === demoCert.certificateId}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] text-xs font-bold cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  {downloadingId === demoCert.certificateId ? 'Generating PDF...' : 'Download Demo PDF'}
                </button>
                <button
                  type="button"
                  onClick={() => window.print()}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-white/10 hover:bg-white/15 border border-white/15 text-white text-xs font-semibold cursor-pointer"
                >
                  <Printer className="w-3.5 h-3.5" />
                  Print A4
                </button>
                <button
                  type="button"
                  onClick={() => handleCopyVerifyLink(demoCert)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-white/15 hover:bg-white/10 text-slate-200 text-xs font-medium cursor-pointer"
                >
                  <Copy className="w-3.5 h-3.5" />
                  {copiedId === demoCert.certificateId ? 'Copied' : 'Copy QR URL'}
                </button>
                <button
                  type="button"
                  onClick={() => onOpenVerify(demoCert.certificateId)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-400/40 text-amber-200 text-xs font-semibold cursor-pointer"
                >
                  <ExternalLink className="w-3.5 h-3.5" />
                  Verify Status
                </button>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* SECTION: 8 OFFICIAL FINAL ALS AI CERTIFICATES (STRICTLY REQUIRES 100% STUDY + >= 90% MANDATORY EXAMS) */}
      <div className="space-y-4">
        <div>
          <h2 className="font-display text-xl font-bold text-white">
            Official Earned ALS AI Certificates (100% Mandatory Work + &gt;= 90% Exams)
          </h2>
          <p className="text-xs text-slate-400">
            Separate from the Demo Certificate. Each earned certificate generates its own unique ALS ID, QR verification
            record, and official status.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Track Selector Column */}
          <aside className="lg:col-span-4 space-y-2.5" aria-label="Official certificate tracks">
            {CERTIFICATE_TRACKS.map((tr) => {
              const elig = eligibilities.get(tr.id)!;
              const issued = issuedMap.get(tr.id);
              const active = selectedTrack.id === tr.id;

              return (
                <button
                  key={tr.id}
                  type="button"
                  onClick={() => {
                    setSelectedTrackId(tr.id);
                    setTakingExamTrackId(null);
                  }}
                  className={`w-full text-left p-4 rounded-xl border transition-colors cursor-pointer space-y-2 ${
                    active
                      ? 'bg-[#13284F]/75 border-[#C8A046]'
                      : 'bg-[#121216] border-white/10 hover:border-white/25'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-mono font-bold text-slate-400 tabular-nums">
                      0{tr.order} · {tr.code}
                    </span>
                    {issued ? (
                      <span className="inline-flex items-center gap-1 text-emerald-400 font-semibold">
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        Verified ({issued.scorePct}%)
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-slate-400 font-medium">
                        <Lock className="w-3.5 h-3.5" />
                        Locked
                      </span>
                    )}
                  </div>

                  <div className="font-display text-sm font-bold text-white">{tr.name}</div>

                  <div className="flex items-center justify-between text-xs text-slate-400 font-mono tabular-nums">
                    <span>
                      Study: {elig.completedRequiredUnits}/{elig.totalRequiredUnits} ({elig.studyProgressPct}%)
                    </span>
                    <span>Exam: {elig.examResult ? `${elig.examResult.pct}%` : '—'}</span>
                  </div>

                  <div className="h-1.5 rounded-full bg-white/10 overflow-hidden">
                    <div
                      className={`h-full rounded-full ${issued ? 'bg-emerald-400' : 'bg-[#C8A046]'}`}
                      style={{ width: `${elig.studyProgressPct}%` }}
                    />
                  </div>
                </button>
              );
            })}
          </aside>

          {/* Active Official Track Details / Exam / Unlocked A4 Certificate */}
          <div className="lg:col-span-8 space-y-6">
            {activeExamTrack ? (
              <div className="rounded-xl bg-[#121216] border border-[#C8A046]/50 p-5 sm:p-7 space-y-6">
                <div className="flex flex-wrap items-start justify-between gap-4 border-b border-white/10 pb-4">
                  <div className="space-y-1">
                    <div className="text-xs font-semibold text-[#E2C068] uppercase tracking-wider">
                      Official Certification Exam · Minimum 90% (9 / 10) Required
                    </div>
                    <h3 className="font-display text-xl font-bold text-white">
                      {activeExamTrack.name} — Final Assessment
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => setTakingExamTrackId(null)}
                    className="px-3.5 py-1.5 rounded-lg border border-white/15 text-xs text-slate-300 hover:bg-white/10 cursor-pointer"
                  >
                    Back to Track Overview
                  </button>
                </div>

                <div className="space-y-5">
                  {activeExamTrack.examQuestions.map((q, qIdx) => {
                    const chosen = examAnswers[q.id];
                    return (
                      <div key={q.id} className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-3">
                        <div className="flex items-center justify-between text-xs text-slate-400">
                          <span>
                            Question {qIdx + 1} of {activeExamTrack.examQuestions.length} · {q.topicTag || 'Classical ML'}
                          </span>
                          <span className="capitalize text-slate-300">{q.kind || 'Conceptual'}</span>
                        </div>
                        <p className="text-sm font-semibold text-white">{q.question}</p>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          {q.options.map((opt, oIdx) => {
                            let cls = 'border-white/15 bg-[#121216] text-slate-200 hover:border-white/35';
                            if (examSubmitted) {
                              if (oIdx === q.correctIndex) {
                                cls = 'border-emerald-500 bg-emerald-950/45 text-emerald-200';
                              } else if (chosen === oIdx) {
                                cls = 'border-rose-500 bg-rose-950/45 text-rose-200';
                              }
                            } else if (chosen === oIdx) {
                              cls = 'border-[#E2C068] bg-[#C8A046]/20 text-white';
                            }
                            return (
                              <button
                                key={oIdx}
                                type="button"
                                disabled={examSubmitted}
                                onClick={() => setExamAnswers((a) => ({ ...a, [q.id]: oIdx }))}
                                className={`text-left px-3.5 py-2.5 rounded-lg border text-xs transition-colors cursor-pointer ${cls}`}
                              >
                                {opt}
                              </button>
                            );
                          })}
                        </div>
                        {examSubmitted && (
                          <div className="text-xs text-slate-200 p-3 rounded-lg bg-[#121216] border border-white/10">
                            <strong className={chosen === q.correctIndex ? 'text-emerald-400' : 'text-amber-400'}>
                              {chosen === q.correctIndex ? 'Correct: ' : 'Explanation: '}
                            </strong>
                            {q.explanation}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                <div className="pt-3 border-t border-white/10 flex flex-wrap items-center justify-between gap-4">
                  {!examSubmitted ? (
                    <>
                      <div className="text-xs text-slate-400 font-mono tabular-nums">
                        Answered: {Object.keys(examAnswers).length} / {activeExamTrack.examQuestions.length}
                      </div>
                      <button
                        type="button"
                        onClick={() => handleSubmitExam(activeExamTrack)}
                        className="px-5 py-2.5 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] text-xs font-bold cursor-pointer"
                      >
                        Submit Final Assessment
                      </button>
                    </>
                  ) : (
                    (() => {
                      const correct = activeExamTrack.examQuestions.filter(
                        (q) => examAnswers[q.id] === q.correctIndex,
                      ).length;
                      const total = activeExamTrack.examQuestions.length;
                      const pct = Math.round((correct / total) * 100);
                      const passed = pct >= 90;
                      const examElig = eligibilities.get(activeExamTrack.id)!;
                      return (
                        <div className="w-full flex flex-wrap items-center justify-between gap-4">
                          <div className="space-y-0.5">
                            <div
                              className={`text-sm font-bold font-mono ${passed ? 'text-emerald-400' : 'text-amber-300'}`}
                            >
                              Score: {correct}/{total} ({pct}%) — {passed ? 'PASSED (>= 90%)' : 'BELOW 90% THRESHOLD'}
                            </div>
                            <p className="text-xs text-slate-300">
                              {passed
                                ? examElig.allStudyComplete && examElig.allMandatoryExamsPassed90
                                  ? 'All mandatory criteria satisfied — your official ALS AI certificate is unlocked!'
                                  : 'Assessment passed! Complete any remaining mandatory track lessons or mandatory exams to unlock your official certificate.'
                                : 'At least 90% (9/10) is required for official ALS AI certification. Review explanations and retake.'}
                            </p>
                          </div>
                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              onClick={() => startExam(activeExamTrack.id)}
                              className="px-4 py-2 rounded-lg border border-white/15 hover:bg-white/10 text-xs font-semibold text-white cursor-pointer"
                            >
                              Retake Exam
                            </button>
                            <button
                              type="button"
                              onClick={() => setTakingExamTrackId(null)}
                              className="px-4 py-2 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-xs font-semibold text-white cursor-pointer"
                            >
                              Return to Certificate
                            </button>
                          </div>
                        </div>
                      );
                    })()
                  )}
                </div>
              </div>
            ) : (
              <div className="rounded-xl bg-[#121216] border border-white/10 p-5 sm:p-7 space-y-6">
                <div className="flex flex-wrap items-start justify-between gap-4 border-b border-white/10 pb-4">
                  <div className="space-y-1">
                    <div className="text-xs text-slate-400 font-mono">
                      Track {selectedTrack.order} of 8 · {selectedTrack.estimatedHours} · Official Requirement: 100% + &gt;= 90%
                    </div>
                    <h3 className="font-display text-2xl font-bold text-white">{selectedTrack.name}</h3>
                    <p className="text-sm text-slate-300 leading-relaxed">{selectedTrack.achievementDescription}</p>
                  </div>

                  {activeIssuedCert ? (
                    <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-lg bg-emerald-950/50 border border-emerald-500/40 text-emerald-300 text-xs font-semibold shrink-0">
                      <Award className="w-4 h-4" />
                      Officially Verified · {activeIssuedCert.scorePct}%
                    </div>
                  ) : (
                    <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-lg bg-[#08080A] border border-white/15 text-slate-300 text-xs font-semibold shrink-0">
                      <Lock className="w-4 h-4 text-slate-400" />
                      Official Credential Locked
                    </div>
                  )}
                </div>

                {activeIssuedCert ? (
                  <div className="space-y-5">
                    <CertificateCardA4 certificate={activeIssuedCert} forPrint={!suppressPagePrint && !showDemoInline} />

                    <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 flex flex-wrap items-center justify-between gap-4">
                      <div className="space-y-0.5 text-xs">
                        <div className="text-slate-400">
                          ALS Certificate ID:{' '}
                          <span className="font-mono font-bold text-white">{activeIssuedCert.certificateId}</span>
                        </div>
                        <div className="text-slate-400">
                          Issued to <strong className="text-white">{activeIssuedCert.studentName}</strong> ·{' '}
                          <span className="text-emerald-300 font-semibold">{activeIssuedCert.verificationStatus}</span>
                        </div>
                      </div>

                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          onClick={() => handleDownloadPdf(activeIssuedCert)}
                          disabled={downloadingId === activeIssuedCert.certificateId}
                          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] text-xs font-bold cursor-pointer disabled:opacity-60 whitespace-nowrap"
                        >
                          <Download className="w-3.5 h-3.5" />
                          {downloadingId === activeIssuedCert.certificateId ? 'Generating PDF...' : 'Download PDF'}
                        </button>

                        <button
                          type="button"
                          onClick={() => window.print()}
                          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-white/10 hover:bg-white/15 border border-white/15 text-white text-xs font-semibold cursor-pointer whitespace-nowrap"
                        >
                          <Printer className="w-3.5 h-3.5" />
                          Print A4
                        </button>

                        <button
                          type="button"
                          onClick={() => handleCopyVerifyLink(activeIssuedCert)}
                          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-white/15 hover:bg-white/10 text-slate-200 text-xs font-medium cursor-pointer whitespace-nowrap"
                        >
                          <Copy className="w-3.5 h-3.5" />
                          {copiedId === activeIssuedCert.certificateId ? 'Link Copied' : 'Copy Verify URL'}
                        </button>

                        <button
                          type="button"
                          onClick={() => onOpenVerify(activeIssuedCert.certificateId)}
                          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 text-emerald-200 text-xs font-semibold cursor-pointer whitespace-nowrap"
                        >
                          <ExternalLink className="w-3.5 h-3.5" />
                          Open Verification
                        </button>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="space-y-5">
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-2.5">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-semibold text-white">1. Complete Mandatory Lessons &amp; Topics</span>
                          <span
                            className={`font-mono font-bold tabular-nums ${
                              activeEligibility.allStudyComplete ? 'text-emerald-400' : 'text-amber-300'
                            }`}
                          >
                            {activeEligibility.completedRequiredUnits} / {activeEligibility.totalRequiredUnits}
                          </span>
                        </div>
                        <div className="h-2 rounded-full bg-white/10 overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              activeEligibility.allStudyComplete ? 'bg-emerald-400' : 'bg-[#F2542D]'
                            }`}
                            style={{ width: `${activeEligibility.studyProgressPct}%` }}
                          />
                        </div>
                        <p className="text-xs text-slate-400">
                          {activeEligibility.allStudyComplete
                            ? 'All required lessons, math topics, and algorithms are completed.'
                            : `${
                                activeEligibility.totalRequiredUnits - activeEligibility.completedRequiredUnits
                              } remaining mandatory item(s).`}
                        </p>
                      </div>

                      <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-2.5 flex flex-col justify-between">
                        <div className="space-y-1.5">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-semibold text-white">2. Pass Mandatory Final Exam (&gt;= 90%)</span>
                            <span
                              className={`font-mono font-bold tabular-nums ${
                                activeEligibility.allMandatoryExamsPassed90 ? 'text-emerald-400' : 'text-slate-300'
                              }`}
                            >
                              {activeEligibility.examResult
                                ? `${activeEligibility.examResult.pct}% (${activeEligibility.examResult.score}/${activeEligibility.examResult.total})`
                                : 'Not attempted'}
                            </span>
                          </div>
                          <p className="text-xs text-slate-400">
                            {selectedTrack.id === 'complete-ml-mastery'
                              ? `Requires >= 90% in all 8 mandatory final exams (currently ${
                                  8 - activeEligibility.missingMandatoryExams.length
                                }/8 passed at 90%+).`
                              : activeEligibility.examPassed90
                                ? 'Passed >= 90% verification threshold.'
                                : 'Score at least 9/10 (90%) on this track’s final verification exam.'}
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => startExam(selectedTrack.id)}
                          className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] text-xs font-bold cursor-pointer"
                        >
                          <ClipboardCheck className="w-4 h-4" />
                          {activeEligibility.examResult ? 'Retake 90% Final Exam' : 'Start 90% Final Exam'}
                        </button>
                      </div>
                    </div>

                    {selectedTrack.id === 'complete-ml-mastery' && activeEligibility.missingMandatoryExams.length > 0 && (
                      <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-2.5">
                        <div className="text-xs font-bold uppercase tracking-wider text-slate-300">
                          Mandatory Final Exams Required for Complete Program (&gt;= 90% Each)
                        </div>
                        <div className="flex flex-wrap gap-2">
                          {activeEligibility.missingMandatoryExams.map((mId) => {
                            const spec = CERTIFICATE_TRACKS.find((t) => t.id === mId)!;
                            return (
                              <button
                                key={mId}
                                type="button"
                                onClick={() => {
                                  setSelectedTrackId(mId);
                                  startExam(mId);
                                }}
                                className="px-3 py-1.5 rounded-lg bg-[#121216] hover:border-[#C8A046] border border-white/15 text-xs text-slate-200 cursor-pointer"
                              >
                                {spec.name}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {!activeEligibility.allStudyComplete && (
                      <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-3">
                        <div className="flex items-center justify-between">
                          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300">
                            Remaining Mandatory Study Items
                          </h4>
                          <span className="text-xs text-slate-400 font-mono">Click to open &amp; complete</span>
                        </div>

                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          {activeEligibility.missingLessonIds.slice(0, 4).map((id) => (
                            <button
                              key={id}
                              type="button"
                              onClick={() => onNavigate('curriculum', id)}
                              className="text-left px-3 py-2 rounded-lg bg-[#121216] hover:border-[#F2542D]/50 border border-white/10 text-xs flex items-center justify-between gap-2 cursor-pointer"
                            >
                              <span className="truncate text-slate-200">{allLessonsMap.get(id) || id}</span>
                              <ArrowRight className="w-3.5 h-3.5 text-[#F2542D] shrink-0" />
                            </button>
                          ))}
                          {activeEligibility.missingMathIds.slice(0, 4).map((id) => (
                            <button
                              key={id}
                              type="button"
                              onClick={() => onNavigate('math', id)}
                              className="text-left px-3 py-2 rounded-lg bg-[#121216] hover:border-sky-500/50 border border-white/10 text-xs flex items-center justify-between gap-2 cursor-pointer"
                            >
                              <span className="truncate text-slate-200">{allMathMap.get(id) || id}</span>
                              <ArrowRight className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                            </button>
                          ))}
                          {activeEligibility.missingAlgoIds.slice(0, 4).map((id) => (
                            <button
                              key={id}
                              type="button"
                              onClick={() => onNavigate('algorithms', id)}
                              className="text-left px-3 py-2 rounded-lg bg-[#121216] hover:border-emerald-500/50 border border-white/10 text-xs flex items-center justify-between gap-2 cursor-pointer"
                            >
                              <span className="truncate text-slate-200">{allAlgoMap.get(id) || id}</span>
                              <ArrowRight className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Milestone Badges Grid */}
      <section className="p-5 sm:p-6 rounded-xl bg-[#121216] border border-white/10 space-y-4">
        <div className="flex items-center justify-between gap-4">
          <h2 className="font-display text-lg font-bold text-white">Learning Milestone Badges</h2>
          <span className="text-xs text-slate-400 font-mono tabular-nums">
            {badges.filter((b) => b.earned).length} of {badges.length} unlocked
          </span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {badges.map((b) => (
            <div
              key={b.id}
              className={`p-4 rounded-xl border space-y-1 ${
                b.earned ? 'bg-emerald-950/25 border-emerald-500/40' : 'bg-[#08080A] border-white/10 opacity-70'
              }`}
            >
              <div className="flex items-center justify-between text-xs font-semibold">
                <span className={b.earned ? 'text-emerald-300' : 'text-slate-400'}>
                  {b.earned ? 'Unlocked' : 'Locked'}
                </span>
                <CheckCircle2 className={`w-4 h-4 ${b.earned ? 'text-emerald-400' : 'text-slate-600'}`} />
              </div>
              <div className="font-display text-sm font-bold text-white">{b.title}</div>
              <p className="text-xs text-slate-400">{b.criteria}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
