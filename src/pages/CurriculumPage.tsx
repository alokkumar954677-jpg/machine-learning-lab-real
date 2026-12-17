import { ArrowLeft, ArrowRight, CheckCircle2, Circle } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { MathFormula } from '../components/MathFormula';
import { DATA_SCIENCE_LESSONS, FOUNDATIONS_LESSONS } from '../data/curriculumFoundations';
import { PYTHON_LESSONS } from '../data/curriculumPython';
import { DifficultyLevel, Lesson } from '../types';

interface CurriculumPageProps {
  initialLessonId?: string;
  completedIds: string[];
  onToggleComplete: (id: string) => void;
  onRecordQuiz: (quizId: string, passed: boolean) => void;
}

export function CurriculumPage({
  initialLessonId,
  completedIds,
  onToggleComplete,
  onRecordQuiz,
}: CurriculumPageProps) {
  const allLessons: Lesson[] = useMemo(
    () => [...FOUNDATIONS_LESSONS, ...PYTHON_LESSONS, ...DATA_SCIENCE_LESSONS],
    [],
  );

  const [activeModule, setActiveModule] = useState<'foundations' | 'python' | 'data-science'>('foundations');
  const [activeId, setActiveId] = useState<string>(initialLessonId || FOUNDATIONS_LESSONS[0].id);
  const [level, setLevel] = useState<DifficultyLevel>('beginner');
  const [selectedOpt, setSelectedOpt] = useState<number | null>(null);
  const [submittedQuiz, setSubmittedQuiz] = useState(false);

  useEffect(() => {
    if (initialLessonId) {
      const found = allLessons.find((l) => l.id === initialLessonId);
      if (found) {
        setActiveId(found.id);
        setActiveModule(found.moduleId);
      }
    }
  }, [initialLessonId, allLessons]);

  useEffect(() => {
    setSelectedOpt(null);
    setSubmittedQuiz(false);
  }, [activeId]);

  const moduleLessons = useMemo(
    () => allLessons.filter((l) => l.moduleId === activeModule),
    [allLessons, activeModule],
  );

  const currentIdx = allLessons.findIndex((l) => l.id === activeId);
  const lesson = allLessons[currentIdx] ?? allLessons[0];
  const isCompleted = completedIds.includes(lesson.id);

  const handleModuleSwitch = (mod: 'foundations' | 'python' | 'data-science') => {
    setActiveModule(mod);
    const first = allLessons.find((l) => l.moduleId === mod);
    if (first) setActiveId(first.id);
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      {/* Breadcrumb & Module Tabs */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="space-y-1">
          <div className="text-xs text-slate-400">
            Curriculum / <span className="text-sky-400">{lesson.moduleTitle}</span> / {lesson.chapter}
          </div>
          <h1 className="font-display text-2xl font-bold text-white">Structured ML Curriculum</h1>
        </div>

        <div className="flex flex-wrap items-center gap-1 p-1 bg-[#11192C] rounded-lg border border-slate-800">
          {(
            [
              ['foundations', '1. ML Foundations'],
              ['python', '2. Python for ML'],
              ['data-science', '3. EDA, Cleaning & Features'],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => handleModuleSwitch(id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeModule === id ? 'bg-sky-500 text-slate-950 font-semibold' : 'text-slate-300 hover:text-white'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Main Split: Sidebar + Active Lesson */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Sidebar Lesson Index */}
        <aside className="lg:col-span-4 bg-[#11192C] border border-slate-800 rounded-xl p-3 max-h-[680px] overflow-y-auto space-y-1">
          <div className="px-2 py-1.5 text-xs font-semibold text-slate-400 flex justify-between">
            <span>{lesson.moduleTitle}</span>
            <span className="font-mono tabular-nums">
              {moduleLessons.filter((l) => completedIds.includes(l.id)).length}/{moduleLessons.length}
            </span>
          </div>
          {moduleLessons.map((item, idx) => {
            const done = completedIds.includes(item.id);
            const active = item.id === lesson.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveId(item.id)}
                className={`w-full text-left px-3 py-2.5 rounded-lg text-xs transition-colors flex items-center justify-between gap-2 cursor-pointer ${
                  active
                    ? 'bg-sky-500/15 border border-sky-500/40 text-white font-semibold'
                    : 'text-slate-300 hover:bg-slate-800/60 border border-transparent'
                }`}
              >
                <span className="truncate">
                  {idx + 1}. {item.title}
                </span>
                {done ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                ) : (
                  <Circle className="w-3.5 h-3.5 text-slate-600 shrink-0" />
                )}
              </button>
            );
          })}
        </aside>

        {/* Right Lesson Reader (Section 12 Simple Lesson Experience) */}
        <article className="lg:col-span-8 bg-[#11192C] border border-slate-800 rounded-xl p-5 sm:p-7 space-y-6">
          {/* Header + Level Switcher */}
          <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4 border-b border-slate-800 pb-5">
            <div className="space-y-1">
              <div className="text-xs text-sky-400 font-medium">
                {lesson.chapter} · Lesson {currentIdx + 1} of {allLessons.length}
              </div>
              <h2 className="font-display text-2xl font-bold text-white">{lesson.title}</h2>
            </div>

            <div className="flex items-center gap-1 p-1 bg-[#090F1D] rounded-lg border border-slate-800 shrink-0">
              {(['beginner', 'intermediate', 'advanced'] as DifficultyLevel[]).map((lvl) => (
                <button
                  key={lvl}
                  type="button"
                  onClick={() => setLevel(lvl)}
                  className={`px-3 py-1 text-xs font-medium rounded-md capitalize transition-colors cursor-pointer ${
                    level === lvl ? 'bg-indigo-500 text-white font-semibold' : 'text-slate-300 hover:text-white'
                  }`}
                >
                  {lvl}
                </button>
              ))}
            </div>
          </div>

          {/* 1. Short Definition in Easy English */}
          <div className="space-y-1.5">
            <h3 className="text-xs font-semibold text-sky-400">1. Short Definition (Easy English)</h3>
            <p className="text-base text-slate-100 leading-relaxed">{lesson.shortDef}</p>
          </div>

          {/* 2. Plain-English Intuition */}
          <div className="p-4 rounded-xl bg-[#F2542D]/10 border border-[#F2542D]/30 space-y-1">
            <h3 className="text-xs font-semibold text-[#F2542D]">2. Plain-English Intuition</h3>
            <p className="text-sm text-slate-200 leading-relaxed">{lesson.plainEnglish}</p>
          </div>

          {/* 3. Everyday Example & Depth Level View */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 space-y-1.5">
              <h3 className="text-xs font-semibold text-emerald-400">3. Everyday Example</h3>
              <p className="text-sm text-slate-200 leading-relaxed">{lesson.everydayExample}</p>
            </div>
            <div className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 space-y-1.5">
              <h3 className="text-xs font-semibold text-amber-400 capitalize">
                Depth Level: {level}
              </h3>
              <p className="text-sm text-slate-200 leading-relaxed">{lesson.levels[level]}</p>
            </div>
          </div>

          {/* 4. Visual Flow Diagram (clean inline SVG when relevant) */}
          {lesson.diagramType && (
            <div className="p-4 rounded-xl bg-[#080E1B] border border-slate-800 space-y-2">
              <div className="text-xs font-semibold text-slate-400">Visual Concept Diagram</div>
              <svg viewBox="0 0 640 96" className="w-full h-auto">
                {lesson.diagramType === 'ml-loop' && (
                  <>
                    {[
                      { x: 10, t: '1. Data (X, y)' },
                      { x: 170, t: '2. Predict (ŷ)' },
                      { x: 330, t: '3. Loss (y − ŷ)' },
                      { x: 490, t: '4. Update θ' },
                    ].map((b, i) => (
                      <g key={b.t}>
                        <rect x={b.x} y="24" width="136" height="44" rx="8" fill="#11192C" stroke="#38bdf8" strokeWidth="1.5" />
                        <text x={b.x + 68} y="50" fill="#e2e8f0" fontSize="12" fontWeight="600" textAnchor="middle">
                          {b.t}
                        </text>
                        {i < 3 && <line x1={b.x + 136} y1="46" x2={b.x + 170} y2="46" stroke="#818cf8" strokeWidth="2" />}
                      </g>
                    ))}
                  </>
                )}
                {lesson.diagramType === 'leakage' && (
                  <>
                    {[
                      { x: 10, t: 'Raw Dataset' },
                      { x: 170, t: 'Split First!' },
                      { x: 330, t: 'Fit on Train' },
                      { x: 490, t: 'Transform Test' },
                    ].map((b, i) => (
                      <g key={b.t}>
                        <rect x={b.x} y="24" width="136" height="44" rx="8" fill="#11192C" stroke="#10b981" strokeWidth="1.5" />
                        <text x={b.x + 68} y="50" fill="#e2e8f0" fontSize="12" fontWeight="600" textAnchor="middle">
                          {b.t}
                        </text>
                        {i < 3 && <line x1={b.x + 136} y1="46" x2={b.x + 170} y2="46" stroke="#10b981" strokeWidth="2" />}
                      </g>
                    ))}
                  </>
                )}
                {lesson.diagramType !== 'ml-loop' && lesson.diagramType !== 'leakage' && (
                  <>
                    {[
                      { x: 20, t: 'Input Features' },
                      { x: 245, t: 'Pattern / Math' },
                      { x: 470, t: 'Verified Output' },
                    ].map((b, i) => (
                      <g key={b.t}>
                        <rect x={b.x} y="24" width="150" height="44" rx="8" fill="#11192C" stroke="#6366f1" strokeWidth="1.5" />
                        <text x={b.x + 75} y="50" fill="#e2e8f0" fontSize="12" fontWeight="600" textAnchor="middle">
                          {b.t}
                        </text>
                        {i < 2 && <line x1={b.x + 150} y1="46" x2={b.x + 245} y2="46" stroke="#38bdf8" strokeWidth="2" />}
                      </g>
                    ))}
                  </>
                )}
              </svg>
            </div>
          )}

          {/* 5. Step-by-Step Working */}
          <div className="space-y-2">
            <h3 className="text-xs font-semibold text-sky-400">4. Step-by-Step Working</h3>
            <ol className="space-y-2 text-sm text-slate-200 list-decimal list-inside">
              {lesson.workingSteps.map((st, idx) => (
                <li key={idx} className="leading-relaxed">
                  {st}
                </li>
              ))}
            </ol>
          </div>

          {/* 6. Formula & 7. Numerical Calculation */}
          {lesson.formulaLatex && (
            <div className="space-y-2">
              <h3 className="text-xs font-semibold text-sky-400">5. Formula</h3>
              <MathFormula latex={lesson.formulaLatex} display />
            </div>
          )}

          {lesson.numericalExample && (
            <div className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 space-y-2">
              <h3 className="text-xs font-semibold text-emerald-400">6. Worked Numerical Example</h3>
              <p className="text-sm text-slate-200">{lesson.numericalExample.setup}</p>
              <ul className="space-y-1 text-xs font-mono text-indigo-200">
                {lesson.numericalExample.steps.map((s, i) => (
                  <li key={i}>• {s}</li>
                ))}
              </ul>
              <div className="text-xs font-mono font-semibold text-emerald-300 pt-1">
                Result: {lesson.numericalExample.result}
              </div>
            </div>
          )}

          {/* 8. Python Example & 9. Actual Output */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="p-4 rounded-xl bg-[#070B16] border border-slate-800 overflow-x-auto">
              <div className="text-xs font-semibold text-amber-400 mb-2">7. Python Example</div>
              <pre className="text-xs font-mono text-slate-200 leading-relaxed whitespace-pre-wrap">{lesson.pythonCode}</pre>
            </div>
            <div className="p-4 rounded-xl bg-[#070B16] border border-slate-800 overflow-x-auto">
              <div className="text-xs font-semibold text-emerald-400 mb-2">8. Actual Output</div>
              <pre className="text-xs font-mono text-emerald-200 leading-relaxed whitespace-pre-wrap">{lesson.pythonOutput}</pre>
            </div>
          </div>

          {/* 10. Quick Quiz */}
          <div className="p-5 rounded-xl bg-[#090F1D] border border-slate-700/80 space-y-3">
            <div className="text-xs font-semibold text-sky-400">9. Quick Check Quiz</div>
            <p className="text-sm font-semibold text-white">{lesson.quiz.question}</p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {lesson.quiz.options.map((opt, idx) => {
                const isSelected = selectedOpt === idx;
                const isCorrect = idx === lesson.quiz.correctIndex;
                let cls = 'border-slate-700 bg-[#11192C] text-slate-200 hover:border-slate-500';
                if (submittedQuiz) {
                  if (isCorrect) cls = 'border-emerald-500 bg-emerald-950/40 text-emerald-200';
                  else if (isSelected) cls = 'border-rose-500 bg-rose-950/40 text-rose-200';
                } else if (isSelected) {
                  cls = 'border-sky-400 bg-sky-500/15 text-white';
                }
                return (
                  <button
                    key={idx}
                    type="button"
                    disabled={submittedQuiz}
                    onClick={() => setSelectedOpt(idx)}
                    className={`text-left px-3.5 py-2.5 rounded-lg border text-xs transition-colors cursor-pointer ${cls}`}
                  >
                    {opt}
                  </button>
                );
              })}
            </div>
            {!submittedQuiz ? (
              <button
                type="button"
                disabled={selectedOpt === null}
                onClick={() => {
                  setSubmittedQuiz(true);
                  if (selectedOpt !== null) {
                    const ok = selectedOpt === lesson.quiz.correctIndex;
                    onRecordQuiz(lesson.quiz.id, ok);
                    if (ok && !isCompleted) onToggleComplete(lesson.id);
                  }
                }}
                className="px-4 py-2 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-40 text-slate-950 text-xs font-semibold cursor-pointer"
              >
                Check Answer
              </button>
            ) : (
              <div className="text-xs text-slate-200 p-3 rounded-lg bg-[#11192C] border border-slate-800">
                <strong className={selectedOpt === lesson.quiz.correctIndex ? 'text-emerald-400' : 'text-amber-400'}>
                  {selectedOpt === lesson.quiz.correctIndex ? 'Correct! ' : 'Review: '}
                </strong>
                {lesson.quiz.explanation}
              </div>
            )}
          </div>

          {/* 11. Complete & Previous / Next Lesson Footer */}
          <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-slate-800">
            <button
              type="button"
              disabled={currentIdx <= 0}
              onClick={() => {
                const prev = allLessons[currentIdx - 1];
                if (prev) {
                  setActiveId(prev.id);
                  setActiveModule(prev.moduleId);
                }
              }}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-slate-700 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-40 cursor-pointer"
            >
              <ArrowLeft className="w-4 h-4" />
              Previous Lesson
            </button>

            <button
              type="button"
              onClick={() => onToggleComplete(lesson.id)}
              className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold transition-colors cursor-pointer ${
                isCompleted
                  ? 'bg-emerald-500/20 border border-emerald-500/50 text-emerald-300'
                  : 'bg-[#090F1D] border border-slate-700 text-slate-200 hover:border-sky-400'
              }`}
            >
              <CheckCircle2 className="w-4 h-4" />
              {isCompleted ? 'Completed' : 'Mark Lesson Complete'}
            </button>

            <button
              type="button"
              disabled={currentIdx >= allLessons.length - 1}
              onClick={() => {
                const nxt = allLessons[currentIdx + 1];
                if (nxt) {
                  setActiveId(nxt.id);
                  setActiveModule(nxt.moduleId);
                }
              }}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 text-xs font-semibold disabled:opacity-40 cursor-pointer"
            >
              Next Lesson
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </article>
      </div>
    </div>
  );
}
