import { User } from 'firebase/auth';
import { Award, CheckCircle2, Cloud, Flame, LogIn, RotateCcw, Trophy } from 'lucide-react';
import { useState } from 'react';
import { ALL_ALGORITHMS } from '../data/algorithms';
import { DATA_SCIENCE_LESSONS, FOUNDATIONS_LESSONS } from '../data/curriculumFoundations';
import { PYTHON_LESSONS } from '../data/curriculumPython';
import { MATH_TOPICS } from '../data/mathUniversity';
import { PRACTICE_DECKS } from '../data/quizzes';
import { AppRoute, UserProgress } from '../types';
import { computeEarnedBadges, computeOverallProgress } from '../utils/progressStore';

interface PracticePageProps {
  progress: UserProgress;
  authUser: User | null;
  onSignInGoogle: () => void;
  onRecordDeckScore: (deckId: string, score: number, total: number) => void;
  onUpdateName: (name: string) => void;
  onResetProgress: () => void;
  onNavigate: (route: AppRoute, targetId?: string) => void;
}

export function PracticePage({
  progress,
  authUser,
  onSignInGoogle,
  onRecordDeckScore,
  onUpdateName,
  onResetProgress,
  onNavigate,
}: PracticePageProps) {
  const [activeTab, setActiveTab] = useState<'tests' | 'progress'>('tests');
  const [selectedDeckId, setSelectedDeckId] = useState(PRACTICE_DECKS[0].id);
  const [answers, setAnswers] = useState<Record<string, number>>({});
  const [submittedDecks, setSubmittedDecks] = useState<Record<string, boolean>>({});

  const deck = PRACTICE_DECKS.find((d) => d.id === selectedDeckId) ?? PRACTICE_DECKS[0];
  const isSubmitted = Boolean(submittedDecks[deck.id]);

  const overall = computeOverallProgress(progress);
  const { totalLessons, totalMath, totalAlgos, completedTotal, grandTotal, overallPct } = overall;

  const badges = computeEarnedBadges(progress);
  const earnedCount = badges.filter((b) => b.earned).length;
  const passedQuizzes = Object.values(progress.quizResults).filter((q) => q.passed).length;

  // Compute pending suggestions
  const pendingLesson = [...FOUNDATIONS_LESSONS, ...PYTHON_LESSONS, ...DATA_SCIENCE_LESSONS].find(
    (l) => !progress.completedLessonIds.includes(l.id),
  );
  const pendingMath = MATH_TOPICS.find((m) => !progress.completedMathIds.includes(m.id));
  const pendingAlgo = ALL_ALGORITHMS.find((a) => !progress.completedAlgoIds.includes(a.id));

  const handleSubmitDeck = () => {
    let score = 0;
    deck.questions.forEach((q) => {
      if (answers[q.id] === q.correctIndex) score++;
    });
    setSubmittedDecks((s) => ({ ...s, [deck.id]: true }));
    onRecordDeckScore(deck.id, score, deck.questions.length);
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="space-y-1">
          <div className="text-xs text-amber-400 font-medium">Practice, Assessments & Learning Dashboard</div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white">
            Chapter Tests, Numericals & Verified Progress
          </h1>
        </div>

        <div className="flex items-center gap-1 p-1 bg-[#11192C] rounded-lg border border-slate-800">
          <button
            type="button"
            onClick={() => setActiveTab('tests')}
            className={`px-4 py-1.5 text-xs font-medium rounded-md cursor-pointer ${
              activeTab === 'tests' ? 'bg-sky-500 text-slate-950 font-semibold' : 'text-slate-300 hover:text-white'
            }`}
          >
            Chapter Tests & Quizzes
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('progress')}
            className={`px-4 py-1.5 text-xs font-medium rounded-md cursor-pointer ${
              activeTab === 'progress' ? 'bg-indigo-500 text-white font-semibold' : 'text-slate-300 hover:text-white'
            }`}
          >
            My Progress & Certificate
          </button>
        </div>
      </div>

      {activeTab === 'tests' ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <aside className="lg:col-span-4 space-y-3">
            {PRACTICE_DECKS.map((d) => {
              const prev = progress.quizResults[d.id];
              return (
                <button
                  key={d.id}
                  type="button"
                  onClick={() => setSelectedDeckId(d.id)}
                  className={`w-full text-left p-4 rounded-xl border transition-colors cursor-pointer space-y-1.5 ${
                    selectedDeckId === d.id
                      ? 'bg-sky-500/15 border-sky-500/50'
                      : 'bg-[#11192C] border-slate-800 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-sky-400 font-semibold">{d.questions.length} Questions</span>
                    {prev && (
                      <span className={`font-mono ${prev.passed ? 'text-emerald-400' : 'text-amber-400'}`}>
                        Best: {prev.score}/{prev.total}
                      </span>
                    )}
                  </div>
                  <div className="font-display text-sm font-bold text-white">{d.title}</div>
                  <p className="text-xs text-slate-400">{d.description}</p>
                </button>
              );
            })}
          </aside>

          <div className="lg:col-span-8 bg-[#11192C] border border-slate-800 rounded-xl p-5 sm:p-7 space-y-5">
            <div className="border-b border-slate-800 pb-3">
              <h2 className="font-display text-xl font-bold text-white">{deck.title}</h2>
              <p className="text-xs text-slate-400">{deck.description}</p>
            </div>

            <div className="space-y-5">
              {deck.questions.map((q, qIdx) => {
                const chosen = answers[q.id];
                return (
                  <div key={q.id} className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 space-y-3">
                    <div className="flex items-center justify-between text-xs text-slate-400">
                      <span>
                        Question {qIdx + 1} · {q.topicTag || 'Classical ML'}
                      </span>
                      <span className="capitalize text-indigo-300">{q.kind || 'MCQ'}</span>
                    </div>
                    <p className="text-sm font-semibold text-white">{q.question}</p>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      {q.options.map((opt, oIdx) => {
                        let cls = 'border-slate-700 bg-[#11192C] text-slate-200 hover:border-slate-500';
                        if (isSubmitted) {
                          if (oIdx === q.correctIndex) cls = 'border-emerald-500 bg-emerald-950/40 text-emerald-200';
                          else if (chosen === oIdx) cls = 'border-rose-500 bg-rose-950/40 text-rose-200';
                        } else if (chosen === oIdx) {
                          cls = 'border-sky-400 bg-sky-500/15 text-white';
                        }
                        return (
                          <button
                            key={oIdx}
                            type="button"
                            disabled={isSubmitted}
                            onClick={() => setAnswers((a) => ({ ...a, [q.id]: oIdx }))}
                            className={`text-left px-3.5 py-2.5 rounded-lg border text-xs cursor-pointer ${cls}`}
                          >
                            {opt}
                          </button>
                        );
                      })}
                    </div>
                    {isSubmitted && (
                      <div className="text-xs text-slate-200 p-3 rounded-lg bg-[#11192C] border border-slate-800">
                        <strong className={chosen === q.correctIndex ? 'text-emerald-400' : 'text-amber-400'}>
                          {chosen === q.correctIndex ? 'Correct! ' : 'Explanation: '}
                        </strong>
                        {q.explanation}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-800">
              {!isSubmitted ? (
                <button
                  type="button"
                  onClick={handleSubmitDeck}
                  className="px-5 py-2.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 text-xs font-semibold cursor-pointer"
                >
                  Submit Chapter Test
                </button>
              ) : (
                <div className="flex items-center gap-4">
                  <span className="text-sm font-mono font-bold text-emerald-300">
                    Score: {deck.questions.filter((q) => answers[q.id] === q.correctIndex).length} / {deck.questions.length}
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setSubmittedDecks((s) => ({ ...s, [deck.id]: false }));
                    }}
                    className="px-3.5 py-1.5 rounded-lg border border-slate-700 text-xs text-slate-200 hover:bg-slate-800 cursor-pointer"
                  >
                    Retake Test
                  </button>
                </div>
              )}
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-6">
          {/* Progress KPI Cards */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="p-5 rounded-xl bg-[#11192C] border border-slate-800 space-y-1">
              <div className="text-xs text-slate-400">Overall Completion</div>
              <div className="text-3xl font-mono tabular-nums font-bold text-sky-400">{overallPct}%</div>
              <div className="text-xs text-slate-400">{completedTotal} / {grandTotal} items</div>
            </div>
            <div className="p-5 rounded-xl bg-[#11192C] border border-slate-800 space-y-1">
              <div className="text-xs text-slate-400">Verified Assessments</div>
              <div className="text-3xl font-mono tabular-nums font-bold text-emerald-400">{passedQuizzes}</div>
              <div className="text-xs text-slate-400">Quizzes & tests passed</div>
            </div>
            <div className="p-5 rounded-xl bg-[#11192C] border border-slate-800 space-y-1">
              <div className="text-xs text-slate-400 flex items-center gap-1.5">
                <Flame className="w-3.5 h-3.5 text-amber-400" />
                Learning Streak
              </div>
              <div className="text-3xl font-mono tabular-nums font-bold text-amber-300">{progress.streakDays}d</div>
              <div className="text-xs text-slate-400">Consecutive study days</div>
            </div>
            <div className="p-5 rounded-xl bg-[#11192C] border border-slate-800 space-y-1">
              <div className="text-xs text-slate-400 flex items-center gap-1.5">
                <Trophy className="w-3.5 h-3.5 text-indigo-400" />
                Verified Badges
              </div>
              <div className="text-3xl font-mono tabular-nums font-bold text-indigo-300">{earnedCount} / {badges.length}</div>
              <div className="text-xs text-slate-400">Earned via verified work</div>
            </div>
          </div>

          {/* Topic-wise Strengths & Revision Suggestions */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="p-5 rounded-xl bg-[#11192C] border border-slate-800 space-y-4">
              <h2 className="font-display text-lg font-bold text-white">Topic-Wise Completion Breakdown</h2>
              {[
                ['ML Foundations, Python & Data Science', progress.completedLessonIds.length, totalLessons],
                ['Mathematics University', progress.completedMathIds.length, totalMath],
                ['Classical ML Algorithms', progress.completedAlgoIds.length, totalAlgos],
              ].map(([lbl, done, tot]) => {
                const pct = Math.round(((done as number) / Math.max(1, tot as number)) * 100);
                return (
                  <div key={String(lbl)} className="space-y-1">
                    <div className="flex justify-between text-xs text-slate-300 font-mono tabular-nums">
                      <span className="font-sans">{lbl}</span>
                      <span>{done}/{tot} ({pct}%)</span>
                    </div>
                    <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
                      <div className="h-full bg-sky-400 rounded-full" style={{ width: `${pct}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="p-5 rounded-xl bg-[#11192C] border border-slate-800 space-y-3">
              <h2 className="font-display text-lg font-bold text-white">Recommended Next Lessons</h2>
              {pendingLesson && (
                <button
                  type="button"
                  onClick={() => onNavigate('curriculum', pendingLesson.id)}
                  className="w-full text-left p-3 rounded-lg bg-[#090F1D] border border-slate-800 hover:border-sky-500/40 text-xs cursor-pointer"
                >
                  <div className="text-sky-400 font-semibold">Next Curriculum Lesson</div>
                  <div className="text-white font-medium mt-0.5">{pendingLesson.title}</div>
                </button>
              )}
              {pendingMath && (
                <button
                  type="button"
                  onClick={() => onNavigate('math', pendingMath.id)}
                  className="w-full text-left p-3 rounded-lg bg-[#090F1D] border border-slate-800 hover:border-indigo-500/40 text-xs cursor-pointer"
                >
                  <div className="text-indigo-400 font-semibold">Next Mathematics Topic</div>
                  <div className="text-white font-medium mt-0.5">{pendingMath.title}</div>
                </button>
              )}
              {pendingAlgo && (
                <button
                  type="button"
                  onClick={() => onNavigate('algorithms', pendingAlgo.id)}
                  className="w-full text-left p-3 rounded-lg bg-[#090F1D] border border-slate-800 hover:border-emerald-500/40 text-xs cursor-pointer"
                >
                  <div className="text-emerald-400 font-semibold">Next Algorithm Page</div>
                  <div className="text-white font-medium mt-0.5">{pendingAlgo.name}</div>
                </button>
              )}
            </div>
          </div>

          {/* Badges */}
          <div className="p-5 rounded-xl bg-[#11192C] border border-slate-800 space-y-4">
            <h2 className="font-display text-lg font-bold text-white">Educational Badges (Verified Milestones Only)</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
              {badges.map((b) => (
                <div
                  key={b.id}
                  className={`p-4 rounded-xl border space-y-1 ${
                    b.earned
                      ? 'bg-emerald-950/25 border-emerald-500/40'
                      : 'bg-[#090F1D] border-slate-800 opacity-65'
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
          </div>

          {/* ALS AI Certificates Gateway */}
          <div className="p-6 rounded-xl bg-[#0D1528] border border-[#C8A046]/45 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-3">
                <Award
                  className={`w-7 h-7 ${
                    progress.issuedCertificates.length > 0 || progress.issuedDemoCertificate
                      ? 'text-[#E2C068]'
                      : 'text-slate-500'
                  }`}
                />
                <div>
                  <h2 className="font-display text-lg font-bold text-white">
                    ALS AI Certificates ({progress.issuedCertificates.length} / 8 Official ·{' '}
                    {progress.issuedDemoCertificate ? '60% Demo Unlocked' : `${overallPct}% / 60% Demo`})
                  </h2>
                  <p className="text-xs text-slate-300">
                    Reach 60% overall completion to unlock a Sample Demo Certificate (preview only), or complete
                    mandatory tracks and score &gt;= 90% in final exams for official ALS AI credentials.
                  </p>
                </div>
              </div>
              <label className="text-xs text-slate-300 flex items-center gap-2">
                <span>Student Name:</span>
                <input
                  type="text"
                  value={progress.learnerName}
                  onChange={(e) => onUpdateName(e.target.value)}
                  className="px-3 py-1.5 rounded bg-[#11192C] border border-slate-700 text-white text-xs"
                />
              </label>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
              <div className="flex flex-wrap items-center gap-2.5">
                {progress.issuedDemoCertificate && (
                  <button
                    type="button"
                    onClick={() => onNavigate('achievements')}
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-amber-400 hover:bg-amber-300 text-[#0A162E] text-xs font-extrabold cursor-pointer"
                  >
                    View My Demo Certificate
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onNavigate('achievements')}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] text-xs font-bold cursor-pointer"
                >
                  Open My Achievements &amp; 8 Certificate Exams
                </button>
                <button
                  type="button"
                  onClick={() => onNavigate('verify')}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-slate-600 hover:bg-white/10 text-xs font-semibold text-white cursor-pointer"
                >
                  Verify Certificate ID
                </button>
                {!authUser ? (
                  <button
                    type="button"
                    onClick={onSignInGoogle}
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#0A162E] hover:bg-[#13284F] border border-[#C8A046]/50 text-xs font-semibold text-[#E2C068] cursor-pointer"
                  >
                    <LogIn className="w-3.5 h-3.5" />
                    Student Login / Sync Cloud
                  </button>
                ) : (
                  <span className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-emerald-950/40 border border-emerald-500/40 text-xs text-emerald-200">
                    <Cloud className="w-3.5 h-3.5 text-emerald-400" />
                    Firestore Record Protected ({authUser.email})
                  </span>
                )}
              </div>

              {!authUser && (
                <button
                  type="button"
                  onClick={onResetProgress}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 text-xs text-slate-400 hover:text-rose-300 hover:border-rose-500/40 cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Reset Local Progress
                </button>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
