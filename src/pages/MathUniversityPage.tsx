import { Calculator, CheckCircle2, Circle } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { MathFormula } from '../components/MathFormula';
import { StepByStepMathLab } from '../components/StepByStepMathLab';
import { MATH_TOPICS } from '../data/mathUniversity';
import { MathBranch } from '../types';

interface MathUniversityPageProps {
  initialTopicId?: string;
  completedMathIds: string[];
  onToggleComplete: (id: string) => void;
  onRecordQuiz: (quizId: string, passed: boolean) => void;
}

const BRANCHES: { id: MathBranch | 'all'; label: string }[] = [
  { id: 'all', label: 'All Branches' },
  { id: 'algebra', label: 'Algebra' },
  { id: 'linear-algebra', label: 'Linear Algebra' },
  { id: 'calculus', label: 'Calculus' },
  { id: 'probability', label: 'Probability' },
  { id: 'statistics', label: 'Statistics' },
  { id: 'information-theory', label: 'Information Theory' },
];

export function MathUniversityPage({
  initialTopicId,
  completedMathIds,
  onToggleComplete,
  onRecordQuiz,
}: MathUniversityPageProps) {
  const [branch, setBranch] = useState<MathBranch | 'all'>('all');
  const [activeId, setActiveId] = useState<string>(initialTopicId || MATH_TOPICS[0].id);
  const [viewMode, setViewMode] = useState<'topics' | 'engine'>('topics');
  const [selectedOpt, setSelectedOpt] = useState<number | null>(null);
  const [checked, setChecked] = useState(false);

  useEffect(() => {
    if (initialTopicId) {
      const found = MATH_TOPICS.find((m) => m.id === initialTopicId);
      if (found) {
        setActiveId(found.id);
        setViewMode('topics');
      }
    }
  }, [initialTopicId]);

  useEffect(() => {
    setSelectedOpt(null);
    setChecked(false);
  }, [activeId]);

  const filtered = useMemo(
    () => MATH_TOPICS.filter((m) => branch === 'all' || m.branch === branch),
    [branch],
  );

  const topic = MATH_TOPICS.find((m) => m.id === activeId) ?? MATH_TOPICS[0];
  const isDone = completedMathIds.includes(topic.id);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="space-y-1">
          <div className="text-xs text-slate-400">
            Mathematics Learning Center / <span className="text-indigo-400">{topic.branchLabel}</span>
          </div>
          <h1 className="font-display text-2xl font-bold text-white">Mathematics University for ML</h1>
        </div>

        <div className="flex items-center gap-1 p-1 bg-[#11192C] rounded-lg border border-slate-800">
          <button
            type="button"
            onClick={() => setViewMode('topics')}
            className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
              viewMode === 'topics' ? 'bg-indigo-500 text-white font-semibold' : 'text-slate-300 hover:text-white'
            }`}
          >
            6 Math Branches
          </button>
          <button
            type="button"
            onClick={() => setViewMode('engine')}
            className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
              viewMode === 'engine' ? 'bg-sky-500 text-slate-950 font-semibold' : 'text-slate-300 hover:text-white'
            }`}
          >
            <Calculator className="w-3.5 h-3.5" />
            Step-by-Step Math Engine
          </button>
        </div>
      </div>

      {viewMode === 'engine' ? (
        <StepByStepMathLab initialEngineId={topic.interactiveEngineId || 'linear-regression'} />
      ) : (
        <>
          {/* Branch Filter Strip */}
          <div className="flex flex-wrap gap-1.5">
            {BRANCHES.map((b) => (
              <button
                key={b.id}
                type="button"
                onClick={() => {
                  setBranch(b.id);
                  const first = MATH_TOPICS.find((m) => b.id === 'all' || m.branch === b.id);
                  if (first) setActiveId(first.id);
                }}
                className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors cursor-pointer ${
                  branch === b.id
                    ? 'bg-indigo-500 text-white border-indigo-400 font-semibold'
                    : 'bg-[#11192C] text-slate-300 border-slate-800 hover:text-white'
                }`}
              >
                {b.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <aside className="lg:col-span-4 bg-[#11192C] border border-slate-800 rounded-xl p-3 space-y-1">
              <div className="px-2 py-1 text-xs font-semibold text-slate-400">
                Topics ({filtered.length})
              </div>
              {filtered.map((item) => {
                const done = completedMathIds.includes(item.id);
                const active = item.id === topic.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setActiveId(item.id)}
                    className={`w-full text-left px-3 py-2.5 rounded-lg text-xs transition-colors flex items-center justify-between gap-2 cursor-pointer ${
                      active
                        ? 'bg-indigo-500/15 border border-indigo-500/40 text-white font-semibold'
                        : 'text-slate-300 hover:bg-slate-800/60 border border-transparent'
                    }`}
                  >
                    <div>
                      <div className="text-[11px] text-indigo-300">{item.branchLabel}</div>
                      <div>{item.title}</div>
                    </div>
                    {done ? (
                      <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                    ) : (
                      <Circle className="w-3.5 h-3.5 text-slate-600 shrink-0" />
                    )}
                  </button>
                );
              })}
            </aside>

            <article className="lg:col-span-8 bg-[#11192C] border border-slate-800 rounded-xl p-5 sm:p-7 space-y-6">
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800 pb-4">
                <div>
                  <div className="text-xs text-indigo-400 font-medium">{topic.branchLabel}</div>
                  <h2 className="font-display text-2xl font-bold text-white">{topic.title}</h2>
                </div>
                {topic.interactiveEngineId && (
                  <button
                    type="button"
                    onClick={() => setViewMode('engine')}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 text-xs font-semibold cursor-pointer"
                  >
                    <Calculator className="w-3.5 h-3.5" />
                    Try Live Calculator
                  </button>
                )}
              </div>

              <div className="space-y-1.5">
                <h3 className="text-xs font-semibold text-sky-400">1. Why This Formula is Required in ML</h3>
                <p className="text-sm text-slate-200 leading-relaxed">{topic.whyNeeded}</p>
              </div>

              <div className="p-4 rounded-xl bg-[#F2542D]/10 border border-[#F2542D]/30 space-y-1">
                <h3 className="text-xs font-semibold text-[#F2542D]">2. Plain-English Intuition</h3>
                <p className="text-sm text-slate-200 leading-relaxed">{topic.plainEnglish}</p>
              </div>

              <div className="space-y-2">
                <h3 className="text-xs font-semibold text-sky-400">3. Formula & Symbol Guide</h3>
                <MathFormula latex={topic.formulaLatex} display />
                <div className="flex flex-wrap gap-4 pt-1 text-xs text-slate-300">
                  {topic.symbols.map((s) => (
                    <span key={s.symbol} className="inline-flex items-center gap-1.5">
                      <MathFormula latex={s.symbol} className="text-sky-300" />
                      <span>= {s.meaning}</span>
                    </span>
                  ))}
                </div>
              </div>

              <div className="space-y-2">
                <h3 className="text-xs font-semibold text-sky-400">4. Where It Comes From (Derivation)</h3>
                <ol className="space-y-1.5 text-sm text-slate-200 list-decimal list-inside">
                  {topic.derivationSteps.map((d, i) => (
                    <li key={i}>{d}</li>
                  ))}
                </ol>
              </div>

              <div className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 space-y-3">
                <h3 className="text-xs font-semibold text-emerald-400">5. Line-by-Line Numerical Calculation</h3>
                <p className="text-sm font-medium text-white">{topic.numericalExample.problem}</p>
                <div className="space-y-2">
                  {topic.numericalExample.steps.map((st, idx) => (
                    <div key={idx} className="p-3 rounded-lg bg-[#11192C] border border-slate-800 space-y-1">
                      <div className="text-xs font-semibold text-sky-300">{st.label}</div>
                      <div className="text-xs font-mono tabular-nums text-indigo-200">{st.calculation}</div>
                      <div className="text-xs text-slate-300">{st.meaning}</div>
                    </div>
                  ))}
                </div>
                <div className="text-xs font-mono font-semibold text-emerald-300 pt-1">
                  Final Answer: {topic.numericalExample.finalAnswer}
                </div>
              </div>

              <div className="p-3.5 rounded-lg bg-[#090F1D] border border-slate-800 text-xs text-slate-300">
                <strong className="text-sky-400">ML Algorithm Connection: </strong>
                {topic.mlConnection}
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="p-4 rounded-xl bg-[#070B16] border border-slate-800 overflow-x-auto">
                  <div className="text-xs font-semibold text-amber-400 mb-2">Python Equivalent</div>
                  <pre className="text-xs font-mono text-slate-200 whitespace-pre-wrap">{topic.pythonCode}</pre>
                </div>
                <div className="p-4 rounded-xl bg-[#070B16] border border-slate-800 overflow-x-auto">
                  <div className="text-xs font-semibold text-emerald-400 mb-2">Actual Output</div>
                  <pre className="text-xs font-mono text-emerald-200 whitespace-pre-wrap">{topic.pythonOutput}</pre>
                </div>
              </div>

              {/* Quick Quiz */}
              <div className="p-4 rounded-xl bg-[#090F1D] border border-slate-700/80 space-y-3">
                <div className="text-xs font-semibold text-sky-400">Quick Math Check</div>
                <p className="text-sm font-semibold text-white">{topic.quiz.question}</p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {topic.quiz.options.map((opt, idx) => (
                    <button
                      key={idx}
                      type="button"
                      disabled={checked}
                      onClick={() => setSelectedOpt(idx)}
                      className={`text-left px-3 py-2 rounded-lg border text-xs cursor-pointer ${
                        checked
                          ? idx === topic.quiz.correctIndex
                            ? 'border-emerald-500 bg-emerald-950/40 text-emerald-200'
                            : selectedOpt === idx
                            ? 'border-rose-500 bg-rose-950/40 text-rose-200'
                            : 'border-slate-800 bg-[#11192C] text-slate-400'
                          : selectedOpt === idx
                          ? 'border-sky-400 bg-sky-500/15 text-white'
                          : 'border-slate-700 bg-[#11192C] text-slate-200'
                      }`}
                    >
                      {opt}
                    </button>
                  ))}
                </div>
                {!checked ? (
                  <button
                    type="button"
                    disabled={selectedOpt === null}
                    onClick={() => {
                      setChecked(true);
                      if (selectedOpt !== null) {
                        const ok = selectedOpt === topic.quiz.correctIndex;
                        onRecordQuiz(topic.quiz.id, ok);
                        if (ok && !isDone) onToggleComplete(topic.id);
                      }
                    }}
                    className="px-4 py-2 rounded-lg bg-indigo-500 hover:bg-indigo-400 disabled:opacity-40 text-white text-xs font-semibold cursor-pointer"
                  >
                    Verify Answer
                  </button>
                ) : (
                  <div className="text-xs text-slate-200">{topic.quiz.explanation}</div>
                )}
              </div>

              <div className="flex justify-end pt-2 border-t border-slate-800">
                <button
                  type="button"
                  onClick={() => onToggleComplete(topic.id)}
                  className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold cursor-pointer ${
                    isDone
                      ? 'bg-emerald-500/20 border border-emerald-500/50 text-emerald-300'
                      : 'bg-[#090F1D] border border-slate-700 text-slate-200 hover:border-indigo-400'
                  }`}
                >
                  <CheckCircle2 className="w-4 h-4" />
                  {isDone ? 'Completed' : 'Mark Math Topic Complete'}
                </button>
              </div>
            </article>
          </div>
        </>
      )}
    </div>
  );
}
