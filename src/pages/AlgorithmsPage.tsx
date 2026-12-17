import { ArrowLeft, CheckCircle2, Circle, Database, PlayCircle, Search } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { InteractiveVisualLab } from '../components/InteractiveVisualLab';
import { MathFormula } from '../components/MathFormula';
import { MathWorkingLab } from '../components/MathWorkingLab';
import { StepByStepMathLab } from '../components/StepByStepMathLab';
import { ALGORITHM_CATEGORIES, ALL_ALGORITHMS } from '../data/algorithms';
import { DatasetSession } from '../hooks/useDatasetSession';
import { AlgorithmCategory, AlgorithmEntry, AppRoute } from '../types';
import { computeAlgorithmMathWorking, DEFAULT_MATH_PARAMS } from '../utils/mathWorkingEngine';

interface AlgorithmsPageProps {
  session: DatasetSession;
  initialTarget?: string;
  completedAlgoIds: string[];
  onToggleComplete: (id: string) => void;
  onRecordQuiz: (quizId: string, passed: boolean) => void;
  onNavigate: (route: AppRoute, targetId?: string) => void;
}

const ALGO_TABS = [
  'Overview',
  'Simple Explanation',
  'How It Works',
  'Mathematical Working',
  'Step-by-Step Math',
  'Interactive Visual',
  'Python Code',
  'Dataset Experiment',
  'Advantages',
  'Disadvantages',
  'Applications',
  'Limitations',
  'Practice Questions',
  'Interview Questions',
] as const;

type AlgoTab = (typeof ALGO_TABS)[number];

export function AlgorithmsPage({
  session,
  initialTarget,
  completedAlgoIds,
  onToggleComplete,
  onRecordQuiz,
  onNavigate,
}: AlgorithmsPageProps) {
  const [category, setCategory] = useState<AlgorithmCategory | 'all'>('all');
  const [search, setSearch] = useState('');
  const [selectedAlgoId, setSelectedAlgoId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<AlgoTab>('Overview');
  const [quizChoice, setQuizChoice] = useState<number | null>(null);
  const [quizChecked, setQuizChecked] = useState(false);

  useEffect(() => {
    if (!initialTarget) return;
    if (ALGORITHM_CATEGORIES.some((c) => c.id === initialTarget)) {
      setCategory(initialTarget as AlgorithmCategory | 'all');
      setSelectedAlgoId(null);
    } else {
      const found = ALL_ALGORITHMS.find((a) => a.id === initialTarget);
      if (found) {
        setSelectedAlgoId(found.id);
        setActiveTab('Overview');
      }
    }
  }, [initialTarget]);

  useEffect(() => {
    setQuizChoice(null);
    setQuizChecked(false);
  }, [selectedAlgoId]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return ALL_ALGORITHMS.filter((a) => category === 'all' || a.category === category).filter((a) => {
      if (!q) return true;
      return (
        a.name.toLowerCase().includes(q) ||
        a.shortDef.toLowerCase().includes(q) ||
        a.categoryLabel.toLowerCase().includes(q)
      );
    });
  }, [category, search]);

  const algo: AlgorithmEntry | undefined = selectedAlgoId
    ? ALL_ALGORITHMS.find((a) => a.id === selectedAlgoId)
    : undefined;

  // Live One-Dataset Experiment result powered by shared DatasetSession
  const liveExperiment = useMemo(() => {
    if (!algo) return null;
    return computeAlgorithmMathWorking(algo.id, algo.name, algo.category, session, DEFAULT_MATH_PARAMS);
  }, [algo, session]);

  if (!algo) {
    return (
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-slate-800 pb-4">
          <div className="space-y-1">
            <div className="text-xs text-sky-400 font-medium">Classical Machine Learning Catalog</div>
            <h1 className="font-display text-2xl sm:text-3xl font-bold text-white">
              All {ALL_ALGORITHMS.length} Dedicated Algorithm Pages
            </h1>
            <p className="text-sm text-slate-300">
              Pick any algorithm to open its 13-tab learning workspace (Overview, Plain-English Intuition, Math, Visual, Code, Practice & Interviews).
            </p>
          </div>

          <div className="relative w-full md:w-72">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter algorithms..."
              className="w-full pl-9 pr-3 py-2 rounded-lg bg-[#11192C] border border-slate-700 text-xs text-white placeholder-slate-400 focus:outline-none focus:border-sky-400"
            />
          </div>
        </div>

        {/* Category Filter Tabs */}
        <div className="flex flex-wrap gap-1.5">
          {ALGORITHM_CATEGORIES.map((c) => (
            <button
              key={c.id}
              type="button"
              onClick={() => setCategory(c.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                category === c.id
                  ? 'bg-sky-500 text-slate-950 border-sky-400 font-semibold'
                  : 'bg-[#11192C] text-slate-300 border-slate-800 hover:text-white'
              }`}
            >
              {c.label}
            </button>
          ))}
        </div>

        {/* Algorithm Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {filtered.map((item) => {
            const done = completedAlgoIds.includes(item.id);
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setSelectedAlgoId(item.id);
                  setActiveTab('Overview');
                }}
                className="text-left p-5 rounded-xl bg-[#11192C] border border-slate-800 hover:border-sky-500/50 transition-colors flex flex-col justify-between gap-4 cursor-pointer"
              >
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2 text-xs text-sky-400">
                    <span>{item.categoryLabel}</span>
                    {done ? (
                      <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                    ) : (
                      <Circle className="w-3.5 h-3.5 text-slate-600 shrink-0" />
                    )}
                  </div>
                  <h2 className="font-display text-lg font-bold text-white">{item.name}</h2>
                  <p className="text-xs text-slate-300 leading-relaxed line-clamp-3">{item.shortDef}</p>
                </div>
                <div className="text-xs text-slate-400 pt-2 border-t border-slate-800/80 flex items-center justify-between">
                  <span>13 interactive tabs</span>
                  <span className="text-sky-400 font-medium">Open Page →</span>
                </div>
              </button>
            );
          })}
        </div>
      </div>
    );
  }

  const isDone = completedAlgoIds.includes(algo.id);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      {/* Top Breadcrumb + Back */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="space-y-1">
          <button
            type="button"
            onClick={() => setSelectedAlgoId(null)}
            className="inline-flex items-center gap-1.5 text-xs text-sky-400 hover:text-sky-300 cursor-pointer"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to All Algorithms
          </button>
          <div className="text-xs text-slate-400">
            Algorithms / <span className="text-indigo-400">{algo.categoryLabel}</span> / {algo.name}
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white">{algo.name}</h1>
        </div>

        <button
          type="button"
          onClick={() => onToggleComplete(algo.id)}
          className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold cursor-pointer ${
            isDone
              ? 'bg-emerald-500/20 border border-emerald-500/50 text-emerald-300'
              : 'bg-[#11192C] border border-slate-700 text-slate-200 hover:border-sky-400'
          }`}
        >
          <CheckCircle2 className="w-4 h-4" />
          {isDone ? 'Completed' : 'Mark Algorithm Complete'}
        </button>
      </div>

      {/* 13 Consistent Tabs (Section 10) */}
      <div className="flex flex-wrap gap-1.5 p-1.5 bg-[#11192C] border border-slate-800 rounded-xl">
        {ALGO_TABS.map((tab) => (
          <button
            key={tab}
            type="button"
            onClick={() => setActiveTab(tab)}
            className={`px-3 py-1.5 text-xs font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeTab === tab
                ? 'bg-sky-500 text-slate-950 font-semibold'
                : 'text-slate-300 hover:text-white hover:bg-slate-800/70'
            }`}
          >
            {tab}
          </button>
        ))}
      </div>

      {/* Tab Content Panel */}
      <div className="bg-[#11192C] border border-slate-800 rounded-xl p-5 sm:p-7 space-y-6">
        {activeTab === 'Overview' && (
          <div className="space-y-5">
            <div>
              <h2 className="text-xs font-semibold text-sky-400 mb-1">Short Definition</h2>
              <p className="text-base text-slate-100 leading-relaxed">{algo.shortDef}</p>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 space-y-1">
                <div className="text-xs font-semibold text-emerald-400">Real-Life Example</div>
                <p className="text-sm text-slate-200">{algo.realLifeExample}</p>
              </div>
              <div className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 space-y-1">
                <div className="text-xs font-semibold text-amber-400">Data Requirements</div>
                <p className="text-sm text-slate-200">{algo.dataRequirements}</p>
              </div>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 space-y-1">
                <div className="text-xs font-semibold text-sky-400">When to Use</div>
                <p className="text-sm text-slate-200">{algo.whenToUse}</p>
              </div>
              <div className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 space-y-1">
                <div className="text-xs font-semibold text-rose-400">When NOT to Use</div>
                <p className="text-sm text-slate-200">{algo.whenNotToUse}</p>
              </div>
            </div>
            {algo.comparison.length > 0 && (
              <div className="space-y-2">
                <h3 className="text-xs font-semibold text-indigo-400">Comparison with Related Algorithms</h3>
                <div className="space-y-2">
                  {algo.comparison.map((c) => (
                    <div key={c.algorithm} className="p-3 rounded-lg bg-[#090F1D] border border-slate-800 text-xs text-slate-200">
                      <strong className="text-white">{c.algorithm}: </strong>
                      {c.difference}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {activeTab === 'Simple Explanation' && (
          <div className="space-y-4">
            <div className="p-5 rounded-xl bg-[#F2542D]/10 border border-[#F2542D]/30 space-y-2">
              <div className="text-xs font-semibold text-[#F2542D]">Plain-English Intuition</div>
              <p className="text-base text-slate-100 leading-relaxed">{algo.plainEnglish}</p>
            </div>
            <div className="p-5 rounded-xl bg-[#090F1D] border border-slate-800 space-y-2">
              <div className="text-xs font-semibold text-emerald-400">Everyday Real-Life Analogy</div>
              <p className="text-sm text-slate-200 leading-relaxed">{algo.realLifeExample}</p>
            </div>
          </div>
        )}

        {activeTab === 'How It Works' && (
          <div className="space-y-4">
            <h2 className="font-display text-lg font-bold text-white">Step-by-Step Working Mechanism</h2>
            <ol className="space-y-3">
              {algo.howItWorks.map((step, i) => (
                <li key={i} className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 text-sm text-slate-200 flex gap-3">
                  <span className="font-mono font-bold text-sky-400 shrink-0">0{i + 1}.</span>
                  <span>{step}</span>
                </li>
              ))}
            </ol>
          </div>
        )}

        {activeTab === 'Mathematical Working' && (
          <MathWorkingLab
            session={session}
            algorithmId={algo.id}
            algorithmName={algo.name}
            category={algo.category}
            onNavigate={onNavigate}
            onGoToFeatureSelection={() => {
              session.setStepIdx(5);
              onNavigate('dataset-lab');
            }}
          />
        )}

        {activeTab === 'Step-by-Step Math' && (
          <div className="space-y-6">
            <div className="space-y-2">
              <h2 className="font-display text-lg font-bold text-white">Objective Function, Derivation & Line-by-Line Calculation</h2>
              <p className="text-sm text-slate-300">{algo.math.whyNeeded}</p>
            </div>

            <div className="p-4 rounded-xl bg-[#F2542D]/10 border border-[#F2542D]/35 space-y-1">
              <div className="text-xs font-semibold text-[#F2542D] uppercase tracking-wide">Objective Function</div>
              <div className="text-sm font-mono font-semibold text-white">{algo.math.objectiveFunction}</div>
            </div>

            <MathFormula latex={algo.math.formulaLatex} display />

            <div className="flex flex-wrap gap-4 text-xs text-slate-300">
              {algo.math.symbols.map((s) => (
                <span key={s.symbol} className="inline-flex items-center gap-1.5">
                  <MathFormula latex={s.symbol} className="text-sky-300" />
                  <span>= {s.meaning}</span>
                </span>
              ))}
            </div>

            <div className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 space-y-2">
              <div className="text-xs font-semibold text-indigo-400">Derivation Outline</div>
              <ul className="space-y-1 text-sm text-slate-200 list-disc list-inside">
                {algo.math.derivation.map((d, i) => (
                  <li key={i}>{d}</li>
                ))}
              </ul>
            </div>

            <div className="space-y-3">
              <div className="text-xs font-semibold text-emerald-400">Worked Numerical Steps (Zero Skipped Calculations)</div>
              {algo.math.numericalSteps.map((ns, i) => (
                <div key={i} className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 space-y-2">
                  <div className="text-sm font-semibold text-white">{ns.step}</div>
                  <div className="text-xs font-mono text-indigo-200">Substitution: {ns.substitution}</div>
                  <div className="text-xs font-mono text-emerald-300 font-semibold">Result: {ns.intermediate}</div>
                  <div className="text-xs text-slate-300">{ns.meaning}</div>
                </div>
              ))}
              <div className="p-3.5 rounded-lg bg-emerald-950/30 border border-emerald-500/30 text-sm font-mono font-semibold text-emerald-200">
                Final Result: {algo.math.finalResult}
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="p-4 rounded-xl bg-[#070B16] border border-slate-800 overflow-x-auto">
                <div className="text-xs font-semibold text-amber-400 mb-2">Python Verification Code</div>
                <pre className="text-xs font-mono text-slate-200 leading-relaxed whitespace-pre-wrap">{algo.pythonCode}</pre>
              </div>
              <div className="p-4 rounded-xl bg-[#070B16] border border-slate-800 overflow-x-auto">
                <div className="text-xs font-semibold text-emerald-400 mb-2">Verified Python Output</div>
                <pre className="text-xs font-mono text-emerald-200 leading-relaxed whitespace-pre-wrap">{algo.pythonOutput}</pre>
              </div>
            </div>

            {algo.mathEngineId && (
              <div className="pt-4 border-t border-slate-800 space-y-3">
                <div className="text-xs font-semibold text-sky-400">Interactive Editable Math Engine</div>
                <StepByStepMathLab initialEngineId={algo.mathEngineId} compact />
              </div>
            )}
          </div>
        )}

        {activeTab === 'Interactive Visual' && (
          <div className="space-y-4">
            {algo.visualLabId ? (
              <InteractiveVisualLab initialLabId={algo.visualLabId} hideSelector />
            ) : (
              <div className="p-6 rounded-xl bg-[#090F1D] border border-slate-800 space-y-4">
                <h3 className="font-display text-lg font-bold text-white">Interactive Visual Lab</h3>
                <p className="text-sm text-slate-300">
                  Explore related live interactive simulators in the Visual Lab (Linear Regression, Cost Function Lab,
                  Gradient Descent, KNN, Decision Tree Splits, K-Means, Hierarchical Dendrogram, PCA, Confusion Matrix/ROC,
                  DBSCAN, and Q-Learning).
                </p>
                <button
                  type="button"
                  onClick={() => onNavigate('visual-lab')}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#F2542D] hover:bg-[#ff6640] text-white text-xs font-semibold cursor-pointer"
                >
                  <PlayCircle className="w-4 h-4" />
                  Open Full Visual Lab
                </button>
              </div>
            )}
          </div>
        )}

        {activeTab === 'Python Code' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="p-4 rounded-xl bg-[#070B16] border border-slate-800 overflow-x-auto">
              <div className="text-xs font-semibold text-amber-400 mb-2">Scikit-learn / Python Code</div>
              <pre className="text-xs font-mono text-slate-200 leading-relaxed whitespace-pre-wrap">{algo.pythonCode}</pre>
            </div>
            <div className="p-4 rounded-xl bg-[#070B16] border border-slate-800 overflow-x-auto">
              <div className="text-xs font-semibold text-emerald-400 mb-2">Actual Output</div>
              <pre className="text-xs font-mono text-emerald-200 leading-relaxed whitespace-pre-wrap">{algo.pythonOutput}</pre>
            </div>
          </div>
        )}

        {activeTab === 'Dataset Experiment' && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="font-display text-lg font-bold text-white">
                  Active One-Dataset Experiment ({session.dataset.fileName})
                </h2>
                <p className="text-xs text-slate-300">
                  Executed strictly on your uploaded/selected dataset using X = [{session.selectedFeatureCols.join(', ') || 'None'}] and Target y = {session.targetCol ?? 'None'}.
                </p>
              </div>
              <button
                type="button"
                onClick={() => {
                  session.setStepIdx(5);
                  onNavigate('dataset-lab');
                }}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white text-xs font-semibold cursor-pointer"
              >
                <Database className="w-4 h-4" />
                Change Dataset / Select X &amp; y
              </button>
            </div>

            {liveExperiment && liveExperiment.compatible ? (
              <div className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 space-y-4">
                <div className="text-xs font-mono font-semibold text-emerald-300">{liveExperiment.finalOutputSummary}</div>

                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs font-mono tabular-nums">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        {liveExperiment.finalRowsHeaders.map((h) => (
                          <th key={h} className="py-2 pr-4">{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {liveExperiment.finalRows.map((row, i) => (
                        <tr key={i} className="text-slate-200">
                          {row.map((cell, ci) => (
                            <td key={ci} className="py-2 pr-4">{cell}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : (
              <div className="p-4 rounded-xl bg-amber-950/20 border border-amber-500/40 text-sm text-amber-200 space-y-2">
                <div className="font-semibold text-amber-300">Compatibility Notice</div>
                <p className="text-xs">
                  {liveExperiment?.incompatibilityReason ?? `Data Requirements: ${algo.dataRequirements}`}
                </p>
              </div>
            )}
          </div>
        )}

        {activeTab === 'Advantages' && (
          <ul className="space-y-2.5 text-sm text-slate-200">
            {algo.advantages.map((a, i) => (
              <li key={i} className="p-3.5 rounded-lg bg-emerald-950/20 border border-emerald-500/30">
                + {a}
              </li>
            ))}
          </ul>
        )}

        {activeTab === 'Disadvantages' && (
          <ul className="space-y-2.5 text-sm text-slate-200">
            {algo.disadvantages.map((d, i) => (
              <li key={i} className="p-3.5 rounded-lg bg-rose-950/20 border border-rose-500/30">
                − {d}
              </li>
            ))}
          </ul>
        )}

        {activeTab === 'Applications' && (
          <ul className="space-y-2.5 text-sm text-slate-200">
            {algo.applications.map((app, i) => (
              <li key={i} className="p-3.5 rounded-lg bg-[#090F1D] border border-slate-800">
                • {app}
              </li>
            ))}
          </ul>
        )}

        {activeTab === 'Limitations' && (
          <ul className="space-y-2.5 text-sm text-slate-200">
            {algo.limitations.map((lim, i) => (
              <li key={i} className="p-3.5 rounded-lg bg-amber-950/20 border border-amber-500/30">
                ▲ {lim}
              </li>
            ))}
          </ul>
        )}

        {activeTab === 'Practice Questions' && (
          <div className="space-y-4">
            {algo.practiceQuestions.map((pq) => (
              <div key={pq.id} className="p-5 rounded-xl bg-[#090F1D] border border-slate-800 space-y-3">
                <p className="text-sm font-semibold text-white">{pq.question}</p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {pq.options.map((opt, idx) => (
                    <button
                      key={idx}
                      type="button"
                      disabled={quizChecked}
                      onClick={() => setQuizChoice(idx)}
                      className={`text-left px-3.5 py-2.5 rounded-lg border text-xs cursor-pointer ${
                        quizChecked
                          ? idx === pq.correctIndex
                            ? 'border-emerald-500 bg-emerald-950/40 text-emerald-200'
                            : quizChoice === idx
                            ? 'border-rose-500 bg-rose-950/40 text-rose-200'
                            : 'border-slate-800 bg-[#11192C] text-slate-400'
                          : quizChoice === idx
                          ? 'border-sky-400 bg-sky-500/15 text-white'
                          : 'border-slate-700 bg-[#11192C] text-slate-200'
                      }`}
                    >
                      {opt}
                    </button>
                  ))}
                </div>
                {!quizChecked ? (
                  <button
                    type="button"
                    disabled={quizChoice === null}
                    onClick={() => {
                      setQuizChecked(true);
                      if (quizChoice !== null) {
                        const ok = quizChoice === pq.correctIndex;
                        onRecordQuiz(pq.id, ok);
                        if (ok && !isDone) onToggleComplete(algo.id);
                      }
                    }}
                    className="px-4 py-2 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-40 text-slate-950 text-xs font-semibold cursor-pointer"
                  >
                    Submit Answer
                  </button>
                ) : (
                  <div className="text-xs text-slate-200 pt-1">{pq.explanation}</div>
                )}
              </div>
            ))}
          </div>
        )}

        {activeTab === 'Interview Questions' && (
          <div className="space-y-3">
            {algo.interviewQuestions.map((iq, i) => (
              <div key={i} className="p-4 rounded-xl bg-[#090F1D] border border-slate-800 space-y-1.5">
                <div className="text-sm font-semibold text-sky-300">Q{i + 1}: {iq.question}</div>
                <p className="text-sm text-slate-200 leading-relaxed">{iq.answer}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
