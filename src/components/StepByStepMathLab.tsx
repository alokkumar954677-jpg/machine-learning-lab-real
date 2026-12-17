import { ChevronLeft, ChevronRight, Code2, Eye, RotateCcw } from 'lucide-react';
import { useMemo, useState } from 'react';
import { MathEngineId } from '../types';
import {
  computeDecisionTreeGiniSteps,
  computeGradientDescentSteps,
  computeKMeansSteps,
  computeKNNSteps,
  computeLinearRegressionSteps,
  computeLogisticRegressionSteps,
  computePCASteps,
  MathEngineOutput,
} from '../utils/mathEngine';
import { MathFormula } from './MathFormula';

interface StepByStepMathLabProps {
  initialEngineId?: MathEngineId;
  compact?: boolean;
}

const ENGINE_OPTIONS: { id: MathEngineId; label: string }[] = [
  { id: 'linear-regression', label: 'Linear Regression (14 Steps)' },
  { id: 'gradient-descent', label: 'Gradient Descent' },
  { id: 'logistic-regression', label: 'Logistic Regression' },
  { id: 'knn', label: 'KNN Distance & Vote' },
  { id: 'decision-tree-gini', label: 'Decision Tree Gini / Entropy' },
  { id: 'kmeans', label: 'K-Means Iteration' },
  { id: 'pca', label: 'PCA Eigen & Projection' },
];

export function StepByStepMathLab({ initialEngineId = 'linear-regression', compact = false }: StepByStepMathLabProps) {
  const safeInitial = ENGINE_OPTIONS.some((e) => e.id === initialEngineId) ? initialEngineId : 'linear-regression';
  const [engineId, setEngineId] = useState<MathEngineId>(safeInitial);
  const [activeStepIdx, setActiveStepIdx] = useState(0);
  const [showFormula, setShowFormula] = useState(true);
  const [showSubstitution, setShowSubstitution] = useState(true);
  const [showIntermediate, setShowIntermediate] = useState(true);
  const [showPython, setShowPython] = useState(false);

  // Editable Input States for each interactive calculator
  const [lrXStr, setLrXStr] = useState('1, 2, 3, 4, 5');
  const [lrYStr, setLrYStr] = useState('3, 5, 6, 8, 11');
  const [lrPredictX, setLrPredictX] = useState(6);

  const [gdStartW, setGdStartW] = useState(7);
  const [gdTarget, setGdTarget] = useState(2);
  const [gdAlpha, setGdAlpha] = useState(0.25);

  const [logW, setLogW] = useState(0.8);
  const [logB, setLogB] = useState(-1.2);
  const [logX, setLogX] = useState(3.0);
  const [logY, setLogY] = useState<0 | 1>(1);
  const [logAlpha, setLogAlpha] = useState(0.5);

  const [knnQx1, setKnnQx1] = useState(3);
  const [knnQx2, setKnnQx2] = useState(3);
  const [knnK, setKnnK] = useState(3);

  const [dtLP, setDtLP] = useState(4);
  const [dtLN, setDtLN] = useState(0);
  const [dtRP, setDtRP] = useState(1);
  const [dtRN, setDtRN] = useState(3);

  const [kmC1x, setKmC1x] = useState(1.5);
  const [kmC1y, setKmC1y] = useState(1.5);
  const [kmC2x, setKmC2x] = useState(7.5);
  const [kmC2y, setKmC2y] = useState(7.5);

  const [pcaScale, setPcaScale] = useState(1);

  const parseNums = (s: string, fallback: number[]) => {
    const arr = s
      .split(',')
      .map((v) => Number(v.trim()))
      .filter((n) => Number.isFinite(n));
    return arr.length >= 2 ? arr.slice(0, 10) : fallback;
  };

  const output: MathEngineOutput = useMemo(() => {
    switch (engineId) {
      case 'linear-regression':
        return computeLinearRegressionSteps({
          x: parseNums(lrXStr, [1, 2, 3, 4, 5]),
          y: parseNums(lrYStr, [3, 5, 6, 8, 11]),
          predictX: Number.isFinite(lrPredictX) ? lrPredictX : 6,
        });
      case 'gradient-descent':
        return computeGradientDescentSteps({
          startW: gdStartW,
          targetMin: gdTarget,
          learningRate: gdAlpha,
          iterations: 6,
        });
      case 'logistic-regression':
        return computeLogisticRegressionSteps({
          w: logW,
          b: logB,
          x: logX,
          yTrue: logY,
          alpha: logAlpha,
        });
      case 'knn':
        return computeKNNSteps({
          points: [
            { x1: 1, x2: 2, label: 'A' },
            { x1: 2, x2: 1, label: 'A' },
            { x1: 3, x2: 4, label: 'B' },
            { x1: 5, x2: 4, label: 'B' },
            { x1: 4, x2: 2, label: 'B' },
          ],
          queryX1: knnQx1,
          queryX2: knnQx2,
          k: knnK,
        });
      case 'decision-tree-gini':
        return computeDecisionTreeGiniSteps({
          leftPos: Math.max(0, dtLP),
          leftNeg: Math.max(0, dtLN),
          rightPos: Math.max(0, dtRP),
          rightNeg: Math.max(0, dtRN),
        });
      case 'kmeans':
        return computeKMeansSteps({
          points: [
            { x: 1, y: 2 },
            { x: 2, y: 1 },
            { x: 2, y: 3 },
            { x: 7, y: 8 },
            { x: 8, y: 7 },
            { x: 9, y: 8 },
          ],
          c1: { x: kmC1x, y: kmC1y },
          c2: { x: kmC2x, y: kmC2y },
        });
      case 'pca':
        return computePCASteps({
          points: [
            { x: 1 * pcaScale, y: 2 * pcaScale },
            { x: 2 * pcaScale, y: 3 * pcaScale },
            { x: 3 * pcaScale, y: 5 * pcaScale },
            { x: 4 * pcaScale, y: 6 * pcaScale },
          ],
        });
      default:
        return computeLinearRegressionSteps({ x: [1, 2, 3, 4, 5], y: [3, 5, 6, 8, 11], predictX: 6 });
    }
  }, [
    engineId,
    lrXStr,
    lrYStr,
    lrPredictX,
    gdStartW,
    gdTarget,
    gdAlpha,
    logW,
    logB,
    logX,
    logY,
    logAlpha,
    knnQx1,
    knnQx2,
    knnK,
    dtLP,
    dtLN,
    dtRP,
    dtRN,
    kmC1x,
    kmC1y,
    kmC2x,
    kmC2y,
    pcaScale,
  ]);

  const currentIdx = Math.min(activeStepIdx, output.steps.length - 1);
  const currentStep = output.steps[currentIdx];

  const handleReset = () => {
    setActiveStepIdx(0);
    setLrXStr('1, 2, 3, 4, 5');
    setLrYStr('3, 5, 6, 8, 11');
    setLrPredictX(6);
    setGdStartW(7);
    setGdTarget(2);
    setGdAlpha(0.25);
    setLogW(0.8);
    setLogB(-1.2);
    setLogX(3.0);
    setLogY(1);
    setLogAlpha(0.5);
    setKnnQx1(3);
    setKnnQx2(3);
    setKnnK(3);
    setDtLP(4);
    setDtLN(0);
    setDtRP(1);
    setDtRN(3);
    setKmC1x(1.5);
    setKmC1y(1.5);
    setKmC2x(7.5);
    setKmC2y(7.5);
    setPcaScale(1);
  };

  return (
    <div className="bg-[#11192C] border border-slate-800 rounded-xl p-4 sm:p-6 space-y-5">
      {/* Engine Selector */}
      {!compact && (
        <div className="flex flex-wrap items-center gap-1.5 p-1 bg-[#090F1D] rounded-lg border border-slate-800">
          {ENGINE_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => {
                setEngineId(opt.id);
                setActiveStepIdx(0);
              }}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                engineId === opt.id
                  ? 'bg-sky-500 text-slate-950 font-semibold'
                  : 'text-slate-300 hover:text-white hover:bg-slate-800/70'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      )}

      {/* Title & Why Required */}
      <div className="flex flex-col lg:flex-row lg:items-start lg:justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="space-y-1.5 max-w-2xl">
          <h3 className="font-display text-xl font-bold text-white">{output.title}</h3>
          <p className="text-sm text-slate-300">{output.whyFormulaRequired}</p>
        </div>

        {/* Toggle Controls */}
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => setShowFormula((v) => !v)}
            className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap cursor-pointer ${
              showFormula ? 'bg-sky-500/15 border-sky-500/40 text-sky-300' : 'border-slate-700 text-slate-400'
            }`}
          >
            Formula: {showFormula ? 'Shown' : 'Hidden'}
          </button>
          <button
            type="button"
            onClick={() => setShowSubstitution((v) => !v)}
            className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap cursor-pointer ${
              showSubstitution ? 'bg-indigo-500/15 border-indigo-500/40 text-indigo-300' : 'border-slate-700 text-slate-400'
            }`}
          >
            Substitution: {showSubstitution ? 'Shown' : 'Hidden'}
          </button>
          <button
            type="button"
            onClick={() => setShowIntermediate((v) => !v)}
            className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap cursor-pointer ${
              showIntermediate ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300' : 'border-slate-700 text-slate-400'
            }`}
          >
            Result: {showIntermediate ? 'Shown' : 'Hidden'}
          </button>
          <button
            type="button"
            onClick={() => setShowPython((v) => !v)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap cursor-pointer ${
              showPython ? 'bg-amber-500/15 border-amber-500/40 text-amber-300' : 'border-slate-700 text-slate-300 hover:text-white'
            }`}
          >
            <Code2 className="w-3.5 h-3.5" />
            Python Equivalent
          </button>
        </div>
      </div>

      {/* Change Input Values Panel */}
      <div className="bg-[#090F1D] border border-slate-800 rounded-lg p-4 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-semibold text-sky-400">Live Input Values (Edit to recalculate every step)</span>
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-300 hover:text-white rounded border border-slate-700 hover:bg-slate-800 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>
        </div>

        {engineId === 'linear-regression' && (
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <label className="text-xs text-slate-300 space-y-1">
              <span>X Values (comma-separated)</span>
              <input
                type="text"
                value={lrXStr}
                onChange={(e) => setLrXStr(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-[#11192C] border border-slate-700 text-sm font-mono text-white focus:outline-none focus:border-sky-400"
              />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>Y Values (comma-separated)</span>
              <input
                type="text"
                value={lrYStr}
                onChange={(e) => setLrYStr(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-[#11192C] border border-slate-700 text-sm font-mono text-white focus:outline-none focus:border-sky-400"
              />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>New X to Predict</span>
              <input
                type="number"
                step="0.5"
                value={lrPredictX}
                onChange={(e) => setLrPredictX(Number(e.target.value))}
                className="w-full px-3 py-2 rounded-lg bg-[#11192C] border border-slate-700 text-sm font-mono text-white focus:outline-none focus:border-sky-400"
              />
            </label>
          </div>
        )}

        {engineId === 'gradient-descent' && (
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <label className="text-xs text-slate-300 space-y-1">
              <span>Start Weight (w₀ = {gdStartW})</span>
              <input type="range" min="-5" max="10" step="0.5" value={gdStartW} onChange={(e) => setGdStartW(Number(e.target.value))} className="w-full accent-sky-400" />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>True Minimum (w* = {gdTarget})</span>
              <input type="range" min="-2" max="6" step="0.5" value={gdTarget} onChange={(e) => setGdTarget(Number(e.target.value))} className="w-full accent-sky-400" />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>Learning Rate (α = {gdAlpha})</span>
              <input type="range" min="0.05" max="1.1" step="0.05" value={gdAlpha} onChange={(e) => setGdAlpha(Number(e.target.value))} className="w-full accent-sky-400" />
            </label>
          </div>
        )}

        {engineId === 'logistic-regression' && (
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
            <label className="text-xs text-slate-300 space-y-1">
              <span>Weight w ({logW})</span>
              <input type="number" step="0.1" value={logW} onChange={(e) => setLogW(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-[#11192C] border border-slate-700 font-mono text-white" />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>Bias b ({logB})</span>
              <input type="number" step="0.1" value={logB} onChange={(e) => setLogB(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-[#11192C] border border-slate-700 font-mono text-white" />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>Input x ({logX})</span>
              <input type="number" step="0.5" value={logX} onChange={(e) => setLogX(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-[#11192C] border border-slate-700 font-mono text-white" />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>True Label y</span>
              <select value={logY} onChange={(e) => setLogY(Number(e.target.value) as 0 | 1)} className="w-full px-2.5 py-1.5 rounded bg-[#11192C] border border-slate-700 font-mono text-white">
                <option value={1}>1 (Positive)</option>
                <option value={0}>0 (Negative)</option>
              </select>
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>Step α ({logAlpha})</span>
              <input type="number" step="0.1" value={logAlpha} onChange={(e) => setLogAlpha(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-[#11192C] border border-slate-700 font-mono text-white" />
            </label>
          </div>
        )}

        {engineId === 'knn' && (
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <label className="text-xs text-slate-300 space-y-1">
              <span>Query q₁ = {knnQx1}</span>
              <input type="range" min="0" max="6" step="0.5" value={knnQx1} onChange={(e) => setKnnQx1(Number(e.target.value))} className="w-full accent-sky-400" />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>Query q₂ = {knnQx2}</span>
              <input type="range" min="0" max="6" step="0.5" value={knnQx2} onChange={(e) => setKnnQx2(Number(e.target.value))} className="w-full accent-sky-400" />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>Neighbors K = {knnK}</span>
              <input type="range" min="1" max="5" step="1" value={knnK} onChange={(e) => setKnnK(Number(e.target.value))} className="w-full accent-sky-400" />
            </label>
          </div>
        )}

        {engineId === 'decision-tree-gini' && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <label className="text-xs text-slate-300 space-y-1">
              <span>Left Yes ({dtLP})</span>
              <input type="number" min="0" max="20" value={dtLP} onChange={(e) => setDtLP(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-[#11192C] border border-slate-700 font-mono text-white" />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>Left No ({dtLN})</span>
              <input type="number" min="0" max="20" value={dtLN} onChange={(e) => setDtLN(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-[#11192C] border border-slate-700 font-mono text-white" />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>Right Yes ({dtRP})</span>
              <input type="number" min="0" max="20" value={dtRP} onChange={(e) => setDtRP(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-[#11192C] border border-slate-700 font-mono text-white" />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>Right No ({dtRN})</span>
              <input type="number" min="0" max="20" value={dtRN} onChange={(e) => setDtRN(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-[#11192C] border border-slate-700 font-mono text-white" />
            </label>
          </div>
        )}

        {engineId === 'kmeans' && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <label className="text-xs text-slate-300 space-y-1">
              <span>Centroid 1 X ({kmC1x})</span>
              <input type="number" step="0.5" value={kmC1x} onChange={(e) => setKmC1x(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-[#11192C] border border-slate-700 font-mono text-white" />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>Centroid 1 Y ({kmC1y})</span>
              <input type="number" step="0.5" value={kmC1y} onChange={(e) => setKmC1y(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-[#11192C] border border-slate-700 font-mono text-white" />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>Centroid 2 X ({kmC2x})</span>
              <input type="number" step="0.5" value={kmC2x} onChange={(e) => setKmC2x(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-[#11192C] border border-slate-700 font-mono text-white" />
            </label>
            <label className="text-xs text-slate-300 space-y-1">
              <span>Centroid 2 Y ({kmC2y})</span>
              <input type="number" step="0.5" value={kmC2y} onChange={(e) => setKmC2y(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-[#11192C] border border-slate-700 font-mono text-white" />
            </label>
          </div>
        )}

        {engineId === 'pca' && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="text-xs text-slate-300 space-y-1">
              <span>Data Scale Factor ({pcaScale}×)</span>
              <input type="range" min="1" max="5" step="0.5" value={pcaScale} onChange={(e) => setPcaScale(Number(e.target.value))} className="w-full accent-sky-400" />
            </label>
            <div className="text-xs text-slate-400 flex items-center">
              Notice how scaling changes eigenvalues λ₁, λ₂ proportionally while unit direction eigenvector v₁ remains invariant!
            </div>
          </div>
        )}
      </div>

      {/* Symbol Legend */}
      <div className="flex flex-wrap gap-x-6 gap-y-2 text-xs text-slate-300 px-1">
        {output.symbols.map((s) => (
          <span key={s.symbol} className="inline-flex items-center gap-1.5">
            <MathFormula latex={s.symbol} className="text-sky-300" />
            <span className="text-slate-400">= {s.meaning}</span>
          </span>
        ))}
      </div>

      {/* Step Navigation Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-[#090F1D] border border-slate-800 rounded-lg px-4 py-3">
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={currentIdx === 0}
            onClick={() => setActiveStepIdx((i) => Math.max(0, i - 1))}
            className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-700 text-slate-200 hover:bg-slate-800 disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
          >
            <ChevronLeft className="w-4 h-4" />
            Previous Step
          </button>
          <button
            type="button"
            disabled={currentIdx >= output.steps.length - 1}
            onClick={() => setActiveStepIdx((i) => Math.min(output.steps.length - 1, i + 1))}
            className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-semibold rounded-lg bg-sky-500 text-slate-950 hover:bg-sky-400 disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
          >
            Next Calculation
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>

        <div className="text-xs font-mono tabular-nums text-slate-300">
          Step {currentIdx + 1} of {output.steps.length}
        </div>
      </div>

      {/* Step Jump Pills (Functional segmented buttons) */}
      <div className="flex flex-wrap gap-1.5">
        {output.steps.map((st, idx) => (
          <button
            key={st.stepNumber}
            type="button"
            onClick={() => setActiveStepIdx(idx)}
            className={`px-2.5 py-1 text-xs font-mono tabular-nums rounded-md border transition-colors cursor-pointer ${
              idx === currentIdx
                ? 'bg-sky-500 text-slate-950 border-sky-400 font-semibold'
                : idx < currentIdx
                ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
                : 'bg-[#090F1D] text-slate-400 border-slate-800 hover:text-white'
            }`}
          >
            {st.stepNumber}
          </button>
        ))}
      </div>

      {/* Active Step Deep-Dive Card */}
      {currentStep && (
        <div className="bg-[#090F1D] border border-slate-700/80 rounded-xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="font-display text-lg font-bold text-white">
              Step {currentStep.stepNumber}: {currentStep.title}
            </h4>
            <span className="text-xs text-sky-400 font-medium">Line-by-Line Calculation</span>
          </div>

          <p className="text-sm text-slate-300">
            <strong className="text-slate-100">Why this step is needed: </strong>
            {currentStep.whyRequired}
          </p>

          {showFormula && (
            <div className="space-y-1">
              <div className="text-xs text-slate-400">Formula</div>
              <MathFormula latex={currentStep.formulaLatex} display />
            </div>
          )}

          {showSubstitution && (
            <div className="space-y-1">
              <div className="text-xs text-slate-400">Numerical Substitution</div>
              <div className="p-3 rounded-lg bg-[#11192C] border border-slate-800 text-sm font-mono tabular-nums text-indigo-200 overflow-x-auto">
                {currentStep.substitution}
              </div>
            </div>
          )}

          {showIntermediate && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <div className="p-3 rounded-lg bg-emerald-950/30 border border-emerald-500/30">
                <div className="text-xs text-emerald-400 font-medium mb-1">Intermediate Result</div>
                <div className="text-sm font-mono tabular-nums font-semibold text-emerald-200">
                  {currentStep.intermediateResult}
                </div>
              </div>
              <div className="p-3 rounded-lg bg-[#11192C] border border-slate-800">
                <div className="text-xs text-sky-400 font-medium mb-1">What This Number Means</div>
                <div className="text-sm text-slate-200">{currentStep.meaning}</div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Final Answer + Algorithm Connection */}
      <div className="p-4 rounded-xl bg-sky-950/25 border border-sky-500/30 space-y-2">
        <div className="flex items-center gap-2 text-xs font-semibold text-sky-400">
          <Eye className="w-4 h-4" />
          Final Result & Algorithm Connection
        </div>
        <div className="text-sm font-mono tabular-nums font-semibold text-white">{output.finalAnswer}</div>
        <p className="text-xs text-slate-300">{output.algorithmConnection}</p>
      </div>

      {/* Python Equivalent Drawer */}
      {showPython && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 pt-2">
          <div className="rounded-lg bg-[#070B16] border border-slate-800 p-4 overflow-x-auto">
            <div className="text-xs font-semibold text-amber-400 mb-2">Python Equivalent Code</div>
            <pre className="text-xs font-mono text-slate-200 leading-relaxed whitespace-pre-wrap">{output.pythonCode}</pre>
          </div>
          <div className="rounded-lg bg-[#070B16] border border-slate-800 p-4 overflow-x-auto">
            <div className="text-xs font-semibold text-emerald-400 mb-2">Actual Output</div>
            <pre className="text-xs font-mono text-emerald-200 leading-relaxed whitespace-pre-wrap">{output.pythonOutput}</pre>
          </div>
        </div>
      )}
    </div>
  );
}
