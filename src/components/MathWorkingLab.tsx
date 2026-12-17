import {
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Database,
  Eye,
  EyeOff,
  Pause,
  Play,
  RotateCcw,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { DatasetSession } from '../hooks/useDatasetSession';
import { AppRoute } from '../types';
import {
  computeAlgorithmMathWorking,
  DEFAULT_MATH_PARAMS,
  MathLabParams,
} from '../utils/mathWorkingEngine';
import { InteractiveChartFrame } from './InteractiveChartFrame';
import { MathFormula } from './MathFormula';

interface MathWorkingLabProps {
  session: DatasetSession;
  algorithmId: string;
  algorithmName: string;
  category: string;
  onNavigate?: (route: AppRoute, targetId?: string) => void;
  onGoToFeatureSelection?: () => void;
}

const COLORS = ['#38bdf8', '#F2542D', '#10b981', '#f59e0b', '#a855f7'];

export function MathWorkingLab({
  session,
  algorithmId,
  algorithmName,
  category,
  onNavigate,
  onGoToFeatureSelection,
}: MathWorkingLabProps) {
  const [params, setParams] = useState<MathLabParams>(DEFAULT_MATH_PARAMS);
  const [currentStepIdx, setCurrentStepIdx] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [speedMs, setSpeedMs] = useState(1400);

  const [showFormula, setShowFormula] = useState(true);
  const [showCalc, setShowCalc] = useState(true);
  const [showCode, setShowCode] = useState(true);
  const [showOutput, setShowOutput] = useState(true);

  const [quizChoice, setQuizChoice] = useState<number | null>(null);
  const [quizChecked, setQuizChecked] = useState(false);

  const trace = useMemo(
    () => computeAlgorithmMathWorking(algorithmId, algorithmName, category, session, params),
    [algorithmId, algorithmName, category, session, params],
  );

  useEffect(() => {
    setCurrentStepIdx(0);
    setIsPlaying(false);
    setQuizChoice(null);
    setQuizChecked(false);
  }, [algorithmId, session.dataset.fileName, session.targetCol, session.selectedFeatureCols.join(',')]);

  useEffect(() => {
    if (!isPlaying || trace.steps.length <= 1) return;
    const timer = window.setInterval(() => {
      setCurrentStepIdx((prev) => {
        if (prev >= trace.steps.length - 1) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, speedMs);
    return () => window.clearInterval(timer);
  }, [isPlaying, speedMs, trace.steps.length]);

  const activeStep = trace.steps[Math.min(currentStepIdx, Math.max(0, trace.steps.length - 1))];

  if (!trace.compatible) {
    return (
      <div className="p-5 sm:p-6 rounded-xl bg-[#08080A] border border-amber-500/40 space-y-4">
        <div className="flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h3 className="font-display text-base font-bold text-white">
              {algorithmName} is Not Compatible with Current Dataset / Selection
            </h3>
            <p className="text-sm text-slate-300 leading-relaxed">{trace.incompatibilityReason}</p>
            <div className="text-xs text-slate-400 pt-1">
              Active Dataset: <span className="font-mono text-white">{session.dataset.fileName}</span> · Input X:{' '}
              <span className="font-mono text-sky-300">
                {session.selectedFeatureCols.length > 0 ? session.selectedFeatureCols.join(', ') : 'None selected'}
              </span>{' '}
              · Target y: <span className="font-mono text-emerald-300">{session.targetCol ?? 'None (Unsupervised)'}</span>
            </div>
          </div>
        </div>

        {(trace.formulaLatex || trace.objectiveLatex) && (
          <div className="p-4 rounded-lg bg-[#121216] border border-white/10 space-y-2">
            <div className="text-xs font-semibold text-sky-400">Reference Formula</div>
            <div className="overflow-x-auto text-white">
              <MathFormula latex={trace.formulaLatex || trace.objectiveLatex} />
            </div>
          </div>
        )}

        <div className="flex flex-wrap gap-2">
          {onGoToFeatureSelection && (
            <button
              type="button"
              onClick={onGoToFeatureSelection}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white text-xs font-semibold cursor-pointer"
            >
              <Database className="w-3.5 h-3.5" />
              Adjust Features (X) &amp; Target (y)
            </button>
          )}
          {onNavigate && (
            <button
              type="button"
              onClick={() => onNavigate('dataset-lab')}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-white/10 hover:bg-white/15 text-white text-xs font-semibold cursor-pointer"
            >
              Open One-Dataset Lab
            </button>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Parts 1-4: Header, Dataset Binding & X/y Summary */}
      <div className="p-5 rounded-xl bg-[#08080A] border border-white/10 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1">
            <div className="text-xs font-semibold text-[#F2542D]">
              UNDERSTAND HOW {trace.algorithmName.toUpperCase()} WORKS · REAL DATASET WORKING
            </div>
            <h3 className="font-display text-xl font-bold text-white">{trace.algorithmName}</h3>
            <p className="text-sm text-slate-300">{trace.definition}</p>
          </div>

          <div className="flex flex-wrap gap-2">
            {(
              [
                ['Formula', showFormula, setShowFormula],
                ['Calculation', showCalc, setShowCalc],
                ['Python Code', showCode, setShowCode],
                ['Output', showOutput, setShowOutput],
              ] as [string, boolean, React.Dispatch<React.SetStateAction<boolean>>][]
            ).map(([label, state, setter]) => (
              <button
                key={label}
                type="button"
                onClick={() => setter((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium cursor-pointer ${
                  state
                    ? 'bg-white/10 border-white/25 text-white'
                    : 'bg-[#121216] border-white/10 text-slate-500'
                }`}
              >
                {state ? <Eye className="w-3.5 h-3.5 text-[#F2542D]" /> : <EyeOff className="w-3.5 h-3.5" />}
                <span>Show {label}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
          <div className="p-3 rounded-lg bg-[#121216] border border-white/10">
            <div className="text-slate-400">Active Dataset (One Dataset)</div>
            <div className="font-mono text-white font-semibold mt-0.5 truncate">{trace.datasetSummary}</div>
          </div>
          <div className="p-3 rounded-lg bg-[#121216] border border-white/10">
            <div className="text-slate-400">Input Features (X)</div>
            <div className="font-mono text-sky-300 mt-0.5 truncate">{trace.inputFeatures.join(', ')}</div>
          </div>
          <div className="p-3 rounded-lg bg-[#121216] border border-white/10">
            <div className="text-slate-400">Target Column (y) &amp; Purpose</div>
            <div className="font-mono text-emerald-300 mt-0.5 truncate">
              {trace.targetColumn ?? 'None (Unsupervised)'} — {trace.purpose}
            </div>
          </div>
        </div>
      </div>

      {/* Parts 5-7: Concept, Formula & Symbol Definitions */}
      {showFormula && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-7 p-5 rounded-xl bg-[#08080A] border border-white/10 space-y-3">
            <div className="text-xs font-semibold text-sky-400">Core Mathematical Concept &amp; Objective</div>
            <p className="text-sm text-slate-200 leading-relaxed">{trace.conceptSummary}</p>
            <div className="p-3.5 rounded-lg bg-[#121216] border border-white/10 overflow-x-auto text-white">
              <MathFormula latex={trace.formulaLatex} />
            </div>
            {trace.objectiveLatex !== trace.formulaLatex && (
              <div className="p-3 rounded-lg bg-[#121216] border border-white/10 overflow-x-auto text-slate-300">
                <div className="text-[11px] text-slate-400 mb-1">Objective Function:</div>
                <MathFormula latex={trace.objectiveLatex} />
              </div>
            )}
            {trace.derivationSteps.length > 0 && (
              <div className="p-3 rounded-lg bg-[#121216] border border-emerald-500/25 space-y-1.5">
                <div className="text-[11px] font-semibold text-emerald-400">Mathematical Derivation</div>
                <div className="space-y-1 text-xs text-slate-200 leading-relaxed">
                  {trace.derivationSteps.map((step, i) => (
                    <div key={i}>{step}</div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="lg:col-span-5 p-5 rounded-xl bg-[#08080A] border border-white/10 space-y-2.5">
            <div className="text-xs font-semibold text-amber-400">Symbol Definitions</div>
            <div className="space-y-2">
              {trace.symbols.map((s) => (
                <div key={s.symbol} className="flex items-start gap-2.5 text-xs">
                  <span className="px-2 py-0.5 rounded bg-white/10 font-mono text-white shrink-0">{s.symbol}</span>
                  <span className="text-slate-300 leading-relaxed">{s.meaning}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Interactive Hyperparameter Controls + Step Player Controls */}
      <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setIsPlaying((p) => !p)}
            disabled={trace.steps.length <= 1}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#F2542D] hover:bg-[#e04722] disabled:opacity-40 text-white text-xs font-semibold cursor-pointer"
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            <span>{isPlaying ? 'Pause' : 'Play Steps'}</span>
          </button>

          <button
            type="button"
            onClick={() => {
              setIsPlaying(false);
              setCurrentStepIdx((s) => Math.max(0, s - 1));
            }}
            disabled={currentStepIdx === 0}
            className="inline-flex items-center gap-1 px-3 py-2 rounded-lg bg-[#121216] border border-white/15 hover:bg-white/10 disabled:opacity-40 text-xs text-white cursor-pointer"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
            Prev
          </button>

          <button
            type="button"
            onClick={() => {
              setIsPlaying(false);
              setCurrentStepIdx((s) => Math.min(trace.steps.length - 1, s + 1));
            }}
            disabled={currentStepIdx >= trace.steps.length - 1}
            className="inline-flex items-center gap-1 px-3 py-2 rounded-lg bg-[#121216] border border-white/15 hover:bg-white/10 disabled:opacity-40 text-xs text-white cursor-pointer"
          >
            Next
            <ChevronRight className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            onClick={() => {
              setIsPlaying(false);
              setCurrentStepIdx(0);
            }}
            className="inline-flex items-center gap-1 px-3 py-2 rounded-lg bg-[#121216] border border-white/15 hover:bg-white/10 text-xs text-slate-200 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>

          <select
            value={speedMs}
            onChange={(e) => setSpeedMs(Number(e.target.value))}
            className="px-2.5 py-2 rounded-lg bg-[#121216] border border-white/15 text-xs text-white"
            aria-label="Playback speed"
          >
            <option value={2200}>Speed: 0.5x</option>
            <option value={1400}>Speed: 1x</option>
            <option value={700}>Speed: 2x</option>
          </select>
        </div>

        {/* Relevant Live Hyperparameters */}
        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
          {(algorithmId.includes('knn') || category === 'clustering' || category === 'anomaly-detection') && (
            <label className="flex items-center gap-2">
              <span>K = {params.k}</span>
              <input
                type="range"
                min="2"
                max="6"
                step="1"
                value={params.k}
                onChange={(e) => setParams((p) => ({ ...p, k: Number(e.target.value) }))}
                className="w-24 accent-[#F2542D]"
              />
            </label>
          )}

          {['ridge-regression', 'lasso-regression', 'elastic-net', 'svr'].includes(algorithmId) && (
            <label className="flex items-center gap-2">
              <span>λ = {params.lambda.toFixed(1)}</span>
              <input
                type="range"
                min="0.1"
                max="5"
                step="0.2"
                value={params.lambda}
                onChange={(e) => setParams((p) => ({ ...p, lambda: Number(e.target.value) }))}
                className="w-24 accent-[#F2542D]"
              />
            </label>
          )}

          {algorithmId === 'polynomial-regression' && (
            <label className="flex items-center gap-2">
              <span>Degree = {params.degree}</span>
              <input
                type="range"
                min="2"
                max="3"
                step="1"
                value={params.degree}
                onChange={(e) => setParams((p) => ({ ...p, degree: Number(e.target.value) }))}
                className="w-20 accent-[#F2542D]"
              />
            </label>
          )}

          {algorithmId === 'logistic-regression' && (
            <label className="flex items-center gap-2">
              <span>Threshold τ = {params.threshold.toFixed(2)}</span>
              <input
                type="range"
                min="0.2"
                max="0.8"
                step="0.05"
                value={params.threshold}
                onChange={(e) => setParams((p) => ({ ...p, threshold: Number(e.target.value) }))}
                className="w-24 accent-[#F2542D]"
              />
            </label>
          )}
        </div>
      </div>

      {/* Parts 8-10: Step-by-Step Numerical Calculation & Intermediate Quantities */}
      {showCalc && activeStep && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-8 p-5 rounded-xl bg-[#08080A] border border-white/10 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="text-xs font-mono text-[#F2542D]">
                  Step {activeStep.stepNumber} of {trace.steps.length}
                </div>
                <h4 className="font-display text-lg font-bold text-white">{activeStep.title}</h4>
                <p className="text-xs text-slate-400">{activeStep.subtitle}</p>
              </div>
              <div className="flex gap-1">
                {trace.steps.map((st, idx) => (
                  <button
                    key={st.stepNumber}
                    type="button"
                    onClick={() => {
                      setIsPlaying(false);
                      setCurrentStepIdx(idx);
                    }}
                    className={`w-7 h-7 rounded text-xs font-mono cursor-pointer ${
                      idx === currentStepIdx
                        ? 'bg-[#F2542D] text-white font-bold'
                        : 'bg-[#121216] border border-white/10 text-slate-400 hover:text-white'
                    }`}
                  >
                    {st.stepNumber}
                  </button>
                ))}
              </div>
            </div>

            <div className="p-4 rounded-lg bg-[#121216] border border-white/10 space-y-2">
              <div className="text-xs font-mono text-emerald-300 leading-relaxed">{activeStep.calculationText}</div>
              <div className="text-xs font-mono text-sky-300">{activeStep.formulaNote}</div>
            </div>

            {activeStep.tableHeaders && activeStep.tableRows && (
              <div className="overflow-x-auto rounded-lg border border-white/10 bg-[#121216]">
                <table className="w-full text-left text-xs font-mono tabular-nums">
                  <thead>
                    <tr className="border-b border-white/10 text-sky-300">
                      {activeStep.tableHeaders.map((h) => (
                        <th key={h} className="px-3 py-2 whitespace-nowrap">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5 text-slate-200">
                    {activeStep.tableRows.map((row, ri) => (
                      <tr key={ri}>
                        {row.map((cell, ci) => (
                          <td key={ci} className="px-3 py-2 whitespace-nowrap">{cell}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Intermediate Computed Values + Live Visualization */}
          <div className="lg:col-span-4 space-y-4">
            <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-2.5">
              <div className="text-xs font-semibold text-amber-400">Intermediate &amp; Final Quantities</div>
              <div className="grid grid-cols-2 gap-2">
                {trace.intermediateSummary.map((item) => (
                  <div key={item.label} className="p-2.5 rounded-lg bg-[#121216] border border-white/10">
                    <div className="text-[11px] text-slate-400 truncate">{item.label}</div>
                    <div className="text-sm font-mono tabular-nums font-bold text-white mt-0.5">{item.value}</div>
                  </div>
                ))}
              </div>
            </div>

            {/* Part 13: Real Visualization */}
            {trace.visual && (
              <InteractiveChartFrame
                title={trace.visual.title}
                subtitle={`${trace.visual.xLabel} vs ${trace.visual.yLabel}`}
                fileNameSlug={`math_lab_${trace.algorithmId}`}
              >
                <svg viewBox="0 0 320 200" className="w-full h-auto bg-[#121216] rounded-lg border border-white/10">
                  <line x1="34" y1="170" x2="295" y2="170" stroke="#334155" />
                  <line x1="34" y1="18" x2="34" y2="170" stroke="#334155" />

                  {trace.visual.kind === 'cost-curve' && trace.visual.curve && trace.visual.curve.length > 0 && (() => {
                    const pts = trace.visual.curve!;
                    const minX = Math.min(...pts.map((p) => p.x));
                    const maxX = Math.max(...pts.map((p) => p.x));
                    const minY = Math.min(...pts.map((p) => p.y));
                    const maxY = Math.max(...pts.map((p) => p.y));
                    const mx = (x: number) => 34 + ((x - minX) / (maxX - minX || 1)) * 255;
                    const my = (y: number) => 170 - ((y - minY) / (maxY - minY || 1)) * 145;
                    return (
                      <>
                        <polyline
                          fill="none"
                          stroke="#F2542D"
                          strokeWidth="2.4"
                          points={pts.map((p) => `${mx(p.x)},${my(p.y)}`).join(' ')}
                        />
                        {pts.map((p, idx) => (
                          <circle key={idx} cx={mx(p.x)} cy={my(p.y)} r="3" fill="#38bdf8" />
                        ))}
                      </>
                    );
                  })()}

                  {(trace.visual.kind === 'regression-fit' || trace.visual.kind === 'clusters' || trace.visual.kind === 'pca-2d') &&
                    trace.visual.scatter && (() => {
                      const pts = trace.visual.scatter!;
                      const extraX = trace.visual.line ? [trace.visual.line.x1, trace.visual.line.x2] : [];
                      const extraY = trace.visual.line ? [trace.visual.line.y1, trace.visual.line.y2] : [];
                      const allX = [...pts.map((p) => p.x), ...extraX];
                      const allY = [...pts.map((p) => p.y), ...extraY];
                      const minX = Math.min(...allX);
                      const maxX = Math.max(...allX);
                      const minY = Math.min(...allY);
                      const maxY = Math.max(...allY);
                      const mx = (x: number) => 34 + ((x - minX) / (maxX - minX || 1)) * 255;
                      const my = (y: number) => 170 - ((y - minY) / (maxY - minY || 1)) * 145;
                      return (
                        <>
                          {trace.visual.line && (
                            <line
                              x1={mx(trace.visual.line.x1)}
                              y1={my(trace.visual.line.y1)}
                              x2={mx(trace.visual.line.x2)}
                              y2={my(trace.visual.line.y2)}
                              stroke="#10b981"
                              strokeWidth="2"
                            />
                          )}
                          {pts.map((p, idx) => (
                            <circle
                              key={idx}
                              cx={mx(p.x)}
                              cy={my(p.y)}
                              r="4.2"
                              fill={COLORS[(p.group ?? 0) % COLORS.length]}
                              stroke="#08080A"
                              strokeWidth="1"
                            />
                          ))}
                          {trace.visual.centroids?.map((c, idx) => (
                            <circle
                              key={`c-${idx}`}
                              cx={mx(c.x)}
                              cy={my(c.y)}
                              r="7"
                              fill="none"
                              stroke="#fff"
                              strokeWidth="2"
                            />
                          ))}
                        </>
                      );
                    })()}

                  {trace.visual.kind === 'bars' && trace.visual.bars && (() => {
                    const bars = trace.visual.bars!;
                    const maxV = Math.max(1e-3, ...bars.map((b) => b.value));
                    const bw = Math.min(34, 240 / Math.max(1, bars.length));
                    return bars.map((b, i) => {
                      const h = (b.value / maxV) * 140;
                      const x = 42 + i * (bw + 10);
                      return (
                        <g key={b.label}>
                          <rect x={x} y={170 - h} width={bw} height={h} fill={COLORS[i % COLORS.length]} rx="2" />
                          <text x={x + bw / 2} y="184" fill="#94a3b8" fontSize="8.5" textAnchor="middle">
                            {b.label.slice(0, 6)}
                          </text>
                        </g>
                      );
                    });
                  })()}

                  <text x="165" y="196" fill="#94a3b8" fontSize="8.5" textAnchor="middle">
                    {trace.visual.xLabel} vs {trace.visual.yLabel}
                  </text>
                </svg>
              </InteractiveChartFrame>
            )}
          </div>
        </div>
      )}

      {/* Parts 11-12: Predictions & Output Table */}
      {showOutput && trace.finalRows.length > 0 && (
        <div className="p-5 rounded-xl bg-[#08080A] border border-white/10 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="font-display text-base font-bold text-white">Predictions &amp; Error Summary</h4>
            <span className="text-xs font-mono text-emerald-300">{trace.finalOutputSummary}</span>
          </div>
          <div className="overflow-x-auto rounded-lg border border-white/10 bg-[#121216]">
            <table className="w-full text-left text-xs font-mono tabular-nums">
              <thead>
                <tr className="border-b border-white/10 text-sky-300">
                  {trace.finalRowsHeaders.map((h) => (
                    <th key={h} className="px-3 py-2 whitespace-nowrap">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5 text-slate-200">
                {trace.finalRows.map((row, ri) => (
                  <tr key={ri}>
                    {row.map((cell, ci) => (
                      <td key={ci} className="px-3 py-2 whitespace-nowrap">{cell}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Parts 14-15: Dynamic Python Code + Verified Output */}
      {(showCode || showOutput) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {showCode && (
            <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 overflow-x-auto">
              <div className="text-xs font-semibold text-amber-400 mb-2">
                Dynamic Python Verification (Using Your Uploaded Dataset &amp; Columns)
              </div>
              <pre className="text-xs font-mono text-slate-200 leading-relaxed whitespace-pre-wrap">{trace.pythonCode}</pre>
            </div>
          )}
          {showOutput && (
            <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 overflow-x-auto">
              <div className="text-xs font-semibold text-emerald-400 mb-2">Verified Output Summary</div>
              <pre className="text-xs font-mono text-emerald-200 leading-relaxed whitespace-pre-wrap">{trace.pythonOutput}</pre>
            </div>
          )}
        </div>
      )}

      {/* Part 16: Live Numerical Learning Check */}
      {trace.learningCheck.question && (
        <div className="p-5 rounded-xl bg-[#08080A] border border-sky-500/30 space-y-3">
          <div className="text-xs font-semibold text-sky-400">
            Learning Check (Computed Live from Your Current Dataset)
          </div>
          <p className="text-sm font-medium text-white">{trace.learningCheck.question}</p>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
            {trace.learningCheck.options.map((opt, idx) => (
              <button
                key={idx}
                type="button"
                disabled={quizChecked}
                onClick={() => setQuizChoice(idx)}
                className={`px-3.5 py-2.5 rounded-lg border text-left text-xs font-mono cursor-pointer ${
                  quizChecked
                    ? idx === trace.learningCheck.correctIndex
                      ? 'border-emerald-500 bg-emerald-950/40 text-emerald-200'
                      : quizChoice === idx
                      ? 'border-rose-500 bg-rose-950/40 text-rose-200'
                      : 'border-white/10 bg-[#121216] text-slate-400'
                    : quizChoice === idx
                    ? 'border-[#F2542D] bg-[#F2542D]/15 text-white'
                    : 'border-white/15 bg-[#121216] text-slate-200 hover:border-white/30'
                }`}
              >
                {opt}
              </button>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-3">
            {!quizChecked ? (
              <button
                type="button"
                disabled={quizChoice === null}
                onClick={() => setQuizChoice((c) => { setQuizChecked(true); return c; })}
                className="px-4 py-2 rounded-lg bg-[#F2542D] hover:bg-[#e04722] disabled:opacity-40 text-white text-xs font-semibold cursor-pointer"
              >
                Check Answer
              </button>
            ) : (
              <div className="inline-flex items-center gap-2 text-xs text-emerald-300">
                <CheckCircle2 className="w-4 h-4 shrink-0" />
                <span>{trace.learningCheck.explanation}</span>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
