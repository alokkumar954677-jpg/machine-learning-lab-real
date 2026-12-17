import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Database,
  Gauge,
  Layers,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  TrendingDown,
} from 'lucide-react';
import React, { useEffect, useMemo, useState } from 'react';
import { DatasetSession } from '../hooks/useDatasetSession';
import {
  computeCostCurveAlongPrimaryWeight,
  GDAlgorithmId,
  getGDAlgorithmLabel,
  predictLinearVector,
  runGradientDescentOptimizer,
  runLearningRateComparison,
  runOptimizerComparisonSuite,
  validateGradientDescentInputs,
} from '../utils/gradientDescentEngine';
import { InteractiveChartFrame } from './InteractiveChartFrame';
import { MathFormula } from './MathFormula';

interface GradientDescentVisualLabProps {
  session: DatasetSession;
  onGoToFeatureSelection?: () => void;
  onGoToPreprocessing?: () => void;
}

type SpeedMode = 'slow' | 'normal' | 'fast';
type PlaybackState = 'idle' | 'playing' | 'paused';

const SPEED_MS: Record<SpeedMode, number> = {
  slow: 650,
  normal: 220,
  fast: 65,
};

const PARAM_COLORS = ['#38bdf8', '#F2542D', '#10b981', '#f59e0b', '#a855f7', '#E2C068'];

function fmtNum(v: number, decimals = 4): string {
  if (!Number.isFinite(v)) return 'Non-finite';
  if (Math.abs(v) >= 10000 || (Math.abs(v) > 0 && Math.abs(v) < 0.0001)) {
    return v.toExponential(2);
  }
  return v.toFixed(decimals);
}

export function GradientDescentVisualLab({
  session,
  onGoToFeatureSelection,
  onGoToPreprocessing,
}: GradientDescentVisualLabProps) {
  const {
    dataset,
    targetCol,
    selectedFeatureCols,
    splitResult,
    matrices,
    effectiveTask,
    scalingMethod,
    randomState,
    activeProfiles,
  } = session;

  const [algorithm, setAlgorithm] = useState<GDAlgorithmId>('bgd');
  const [learningRate, setLearningRate] = useState<number>(0.08);
  const [epochs, setEpochs] = useState<number>(60);
  const [batchSize, setBatchSize] = useState<number>(8);
  const [primaryFeatureIdx, setPrimaryFeatureIdx] = useState<number>(0);

  const [currentEpoch, setCurrentEpoch] = useState<number>(0);
  const [playbackState, setPlaybackState] = useState<PlaybackState>('idle');
  const [speedMode, setSpeedMode] = useState<SpeedMode>('normal');
  const [showTestOnLine, setShowTestOnLine] = useState<boolean>(true);
  const [showCalcTable, setShowCalcTable] = useState<boolean>(true);

  // Hover states for all 7 charts
  const [hoverLossEpoch, setHoverLossEpoch] = useState<number | null>(null);
  const [hoverCostIdx, setHoverCostIdx] = useState<number | null>(null);
  const [hoverPredPoint, setHoverPredPoint] = useState<{
    split: 'Train' | 'Test';
    idx: number;
    actual: number;
    pred: number;
    err: number;
  } | null>(null);
  const [hoverRegPoint, setHoverRegPoint] = useState<{
    split: 'Train' | 'Test';
    idx: number;
    x: number;
    actualY: number;
    lineY: number;
  } | null>(null);
  const [hoverWeightEpoch, setHoverWeightEpoch] = useState<number | null>(null);
  const [hoverLrEpoch, setHoverLrEpoch] = useState<number | null>(null);
  const [hoverOptEpoch, setHoverOptEpoch] = useState<number | null>(null);

  const safePrimaryIdx = Math.max(
    0,
    Math.min(primaryFeatureIdx, Math.max(0, matrices.featureNames.length - 1)),
  );
  const primaryFeatureName = matrices.featureNames[safePrimaryIdx] ?? 'x₁';

  // Raw target vectors strictly aligned to Train & Test splits (never leaked)
  const yTrainRaw = useMemo(
    () => (targetCol ? splitResult.trainRows.map((r) => r[targetCol]) : []),
    [splitResult.trainRows, targetCol],
  );
  const yTestRaw = useMemo(
    () => (targetCol ? splitResult.testRows.map((r) => r[targetCol]) : []),
    [splitResult.testRows, targetCol],
  );

  const nonNumericRawFeatures = useMemo(
    () =>
      selectedFeatureCols.filter((col) => {
        const p = activeProfiles.find((prof) => prof.name === col);
        return p && p.type !== 'numeric';
      }),
    [selectedFeatureCols, activeProfiles],
  );

  const validation = useMemo(
    () =>
      validateGradientDescentInputs({
        task: effectiveTask,
        targetCol,
        selectedFeatureCols,
        featureNames: matrices.featureNames,
        XTrain: matrices.XTrain,
        XTest: matrices.XTest,
        yTrainRaw,
        yTestRaw,
        scalingMethod,
        nonNumericRawFeatures,
      }),
    [
      effectiveTask,
      targetCol,
      selectedFeatureCols,
      matrices.featureNames,
      matrices.XTrain,
      matrices.XTest,
      yTrainRaw,
      yTestRaw,
      scalingMethod,
      nonNumericRawFeatures,
    ],
  );

  const yTrain = useMemo(() => yTrainRaw.map((v) => Number(v)), [yTrainRaw]);
  const yTest = useMemo(() => yTestRaw.map((v) => Number(v)), [yTestRaw]);

  const clampedBatchSize = useMemo(
    () => Math.max(2, Math.min(Math.max(2, matrices.XTrain.length), batchSize)),
    [batchSize, matrices.XTrain.length],
  );

  const runConfig = useMemo(
    () => ({
      algorithm,
      learningRate,
      epochs,
      batchSize: clampedBatchSize,
      primaryFeatureIdx: safePrimaryIdx,
      seed: randomState,
    }),
    [algorithm, learningRate, epochs, clampedBatchSize, safePrimaryIdx, randomState],
  );

  // Main GD Run (strictly on XTrain/yTrain; XTest/yTest only evaluated)
  const gdResult = useMemo(() => {
    if (!validation.valid) return null;
    return runGradientDescentOptimizer(
      matrices.XTrain,
      yTrain,
      matrices.XTest,
      yTest,
      matrices.featureNames,
      runConfig,
    );
  }, [validation.valid, matrices.XTrain, matrices.XTest, matrices.featureNames, yTrain, yTest, runConfig]);

  // Graph 6: Learning Rate Comparison runs
  const lrComparison = useMemo(() => {
    if (!validation.valid) return [];
    return runLearningRateComparison(
      matrices.XTrain,
      yTrain,
      matrices.XTest,
      yTest,
      matrices.featureNames,
      runConfig,
    );
  }, [validation.valid, matrices.XTrain, matrices.XTest, matrices.featureNames, yTrain, yTest, runConfig]);

  // Graph 7 & Comparison Table: BGD vs SGD vs MBGD Suite
  const optimizerSuite = useMemo(() => {
    if (!validation.valid) return [];
    return runOptimizerComparisonSuite(
      matrices.XTrain,
      yTrain,
      matrices.XTest,
      yTest,
      matrices.featureNames,
      runConfig,
    );
  }, [validation.valid, matrices.XTrain, matrices.XTest, matrices.featureNames, yTrain, yTest, runConfig]);

  const maxEpochIdx = Math.max(0, (gdResult?.history.length ?? 1) - 1);

  // Reset animation cleanly whenever dataset, split, features, target, or optimizer params change
  useEffect(() => {
    setCurrentEpoch(maxEpochIdx);
    setPlaybackState('idle');
  }, [
    dataset.fileName,
    targetCol,
    selectedFeatureCols.join(','),
    scalingMethod,
    randomState,
    algorithm,
    learningRate,
    epochs,
    clampedBatchSize,
    maxEpochIdx,
  ]);

  // Playback Timer
  useEffect(() => {
    if (playbackState !== 'playing' || maxEpochIdx <= 0) return;
    const timer = window.setInterval(() => {
      setCurrentEpoch((prev) => {
        if (prev >= maxEpochIdx) {
          setPlaybackState('idle');
          return prev;
        }
        return prev + 1;
      });
    }, SPEED_MS[speedMode]);
    return () => window.clearInterval(timer);
  }, [playbackState, speedMode, maxEpochIdx]);

  const handlePlay = () => {
    if (maxEpochIdx <= 0) return;
    if (currentEpoch >= maxEpochIdx) {
      setCurrentEpoch(0);
    }
    setPlaybackState('playing');
  };

  const handlePause = () => {
    if (playbackState === 'playing') {
      setPlaybackState('paused');
    }
  };

  const handleResume = () => {
    if (currentEpoch >= maxEpochIdx) {
      setCurrentEpoch(0);
    }
    setPlaybackState('playing');
  };

  const handleReset = () => {
    setPlaybackState('idle');
    setCurrentEpoch(0);
  };

  // Compact playback controls injected into EVERY InteractiveChartFrame
  const renderChartPlaybackControls = () => (
    <div className="flex flex-wrap items-center gap-1">
      {playbackState === 'playing' ? (
        <button
          type="button"
          onClick={handlePause}
          className="inline-flex items-center gap-1 px-2 py-1 rounded bg-amber-500/20 border border-amber-400/50 text-amber-200 hover:bg-amber-500/30 text-[11px] font-semibold cursor-pointer"
          title="Pause animation"
        >
          <Pause className="w-3 h-3" />
          <span>Pause</span>
        </button>
      ) : playbackState === 'paused' ? (
        <button
          type="button"
          onClick={handleResume}
          className="inline-flex items-center gap-1 px-2 py-1 rounded bg-emerald-500/20 border border-emerald-400/50 text-emerald-200 hover:bg-emerald-500/30 text-[11px] font-semibold cursor-pointer"
          title="Resume animation"
        >
          <Play className="w-3 h-3" />
          <span>Resume</span>
        </button>
      ) : (
        <button
          type="button"
          onClick={handlePlay}
          className="inline-flex items-center gap-1 px-2 py-1 rounded bg-[#F2542D] hover:bg-[#e04722] text-white text-[11px] font-semibold cursor-pointer"
          title="Play epoch animation"
        >
          <Play className="w-3 h-3" />
          <span>Play</span>
        </button>
      )}
      <button
        type="button"
        onClick={handleReset}
        className="inline-flex items-center gap-1 px-2 py-1 rounded bg-[#121216] border border-white/10 text-slate-300 hover:text-white text-[11px] cursor-pointer"
        title="Reset to Epoch 0"
      >
        <RotateCcw className="w-3 h-3" />
        <span>Reset</span>
      </button>
      <div className="inline-flex rounded overflow-hidden border border-white/10 bg-[#121216]">
        {(['slow', 'normal', 'fast'] as const).map((sp) => (
          <button
            key={sp}
            type="button"
            onClick={() => setSpeedMode(sp)}
            className={`px-1.5 py-1 text-[10px] font-medium capitalize cursor-pointer ${
              speedMode === sp
                ? 'bg-[#C8A046] text-[#08080A] font-bold'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            {sp}
          </button>
        ))}
      </div>
    </div>
  );

  const activeEpochIdx = gdResult ? Math.min(currentEpoch, gdResult.history.length - 1) : 0;
  const activeSnap = gdResult ? gdResult.history[activeEpochIdx] : null;
  const visibleHistory = gdResult ? gdResult.history.slice(0, activeEpochIdx + 1) : [];

  // Graph 2: Real 1D Cost Curve J(w_k) along selected primary weight
  const costCurveData = useMemo(() => {
    if (!gdResult || !activeSnap || !validation.valid) {
      return { curve: [], exactWOptOnSlice: 0 };
    }
    const trailW = gdResult.history.map((h) => h.weights[safePrimaryIdx] ?? 0);
    return computeCostCurveAlongPrimaryWeight(
      matrices.XTrain,
      yTrain,
      activeSnap.weights,
      activeSnap.bias,
      safePrimaryIdx,
      trailW,
      56,
    );
  }, [gdResult, activeSnap, validation.valid, matrices.XTrain, yTrain, safePrimaryIdx]);

  // Graph 3: Live Actual vs Predicted points at activeEpochIdx
  const livePredictions = useMemo(() => {
    if (!activeSnap || !validation.valid) {
      return { trainPreds: [] as number[], testPreds: [] as number[] };
    }
    const trainPreds = predictLinearVector(matrices.XTrain, activeSnap.weights, activeSnap.bias);
    const testPreds = predictLinearVector(matrices.XTest, activeSnap.weights, activeSnap.bias);
    return { trainPreds, testPreds };
  }, [activeSnap, validation.valid, matrices.XTrain, matrices.XTest]);

  // Graph 4: Projected 1D Regression Line on active primary feature
  const regressionProjection = useMemo(() => {
    if (!activeSnap || !validation.valid) {
      return {
        slope: 0,
        interceptEff: 0,
        trainPoints: [] as { x: number; y: number }[],
        testPoints: [] as { x: number; y: number }[],
      };
    }
    const nTr = matrices.XTrain.length;
    const d = matrices.featureNames.length;
    const meanOtherOffset = (() => {
      let off = activeSnap.bias;
      for (let j = 0; j < d; j++) {
        if (j === safePrimaryIdx) continue;
        let meanJ = 0;
        for (let i = 0; i < nTr; i++) meanJ += matrices.XTrain[i]?.[j] ?? 0;
        meanJ /= Math.max(1, nTr);
        off += activeSnap.weights[j] * meanJ;
      }
      return off;
    })();
    const slope = activeSnap.weights[safePrimaryIdx] ?? 0;
    const trainPoints = matrices.XTrain.map((r, i) => ({
      x: r[safePrimaryIdx] ?? 0,
      y: yTrain[i],
    }));
    const testPoints = matrices.XTest.map((r, i) => ({
      x: r[safePrimaryIdx] ?? 0,
      y: yTest[i],
    }));
    return { slope, interceptEff: meanOtherOffset, trainPoints, testPoints };
  }, [activeSnap, validation.valid, matrices.XTrain, matrices.XTest, matrices.featureNames.length, yTrain, yTest, safePrimaryIdx]);

  // Validation Blocker Screen when dataset/task is incompatible
  if (!validation.valid || !gdResult || !activeSnap) {
    return (
      <div className="space-y-5">
        <div className="p-5 sm:p-6 rounded-xl bg-[#08080A] border border-amber-500/40 space-y-4">
          <div className="flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
            <div className="space-y-2">
              <h2 className="font-display text-lg font-bold text-white">
                Gradient Descent Visual Lab — Dataset Validation Check
              </h2>
              <p className="text-xs text-slate-300">
                Active Dataset: <span className="font-mono text-white">{dataset.fileName}</span> · Task:{' '}
                <span className="font-mono text-sky-300 uppercase">{effectiveTask}</span> · Target:{' '}
                <span className="font-mono text-emerald-300">{targetCol ?? 'None'}</span>
              </p>
              <ul className="space-y-1.5 text-xs text-amber-200 list-disc list-inside">
                {validation.errors.map((err, i) => (
                  <li key={i}>{err}</li>
                ))}
              </ul>
            </div>
          </div>

          <div className="flex flex-wrap gap-2 pt-1">
            {onGoToFeatureSelection && (
              <button
                type="button"
                onClick={onGoToFeatureSelection}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white text-xs font-semibold cursor-pointer"
              >
                <Database className="w-3.5 h-3.5" />
                Select Features (X) &amp; Numeric Target (y) →
              </button>
            )}
            {onGoToPreprocessing && (
              <button
                type="button"
                onClick={onGoToPreprocessing}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-white/10 hover:bg-white/15 text-white text-xs font-semibold cursor-pointer"
              >
                Review Stage 4 Cleaning / Imputation
              </button>
            )}
          </div>
        </div>
      </div>
    );
  }

  // Helper to evaluate J(w_k) on the exact same 1D parabola for trajectory trail points
  const evalCurveCostAtW = (wVal: number): number => {
    let sumSq = 0;
    const n = matrices.XTrain.length;
    for (let i = 0; i < n; i++) {
      const row = matrices.XTrain[i];
      let pred = activeSnap.bias;
      for (let j = 0; j < activeSnap.weights.length; j++) {
        pred += (row[j] ?? 0) * (j === safePrimaryIdx ? wVal : activeSnap.weights[j]);
      }
      const err = pred - yTrain[i];
      sumSq += err * err;
    }
    return sumSq / Math.max(1, 2 * n);
  };

  // Quick LR Presets adapted to active dataset scale
  const lrPresets = [
    { label: 'Slow', val: Number(Math.max(1e-5, validation.recommendedMaxLr * 0.03).toPrecision(2)) },
    { label: 'Balanced', val: Number(Math.max(1e-4, validation.recommendedMaxLr * 0.18).toPrecision(2)) },
    { label: 'Fast Safe', val: Number(Math.max(1e-4, validation.recommendedMaxLr * 0.55).toPrecision(2)) },
    { label: 'Diverge Test', val: Number((validation.recommendedMaxLr * 1.35).toPrecision(2)) },
  ];

  const algoFormulaMeta =
    algorithm === 'bgd'
      ? {
          batchDesc: `Full training batch (m = N_train = ${validation.nTrain} samples per update, 1 update/epoch)`,
          gradWLatex: `\\frac{\\partial J}{\\partial w_j} = \\frac{1}{N_{\\text{train}}}\\sum_{i=1}^{N_{\\text{train}}}(\\hat{y}^{(i)} - y^{(i)})\\,x_j^{(i)}`,
          gradBLatex: `\\frac{\\partial J}{\\partial b} = \\frac{1}{N_{\\text{train}}}\\sum_{i=1}^{N_{\\text{train}}}(\\hat{y}^{(i)} - y^{(i)})`,
          costLatex: `J(w,b) = \\frac{1}{2N_{\\text{train}}}\\sum_{i=1}^{N_{\\text{train}}}(\\hat{y}^{(i)} - y^{(i)})^2`,
        }
      : algorithm === 'sgd'
      ? {
          batchDesc: `1 shuffled training sample at a time (m = 1, ${validation.nTrain} updates/epoch)`,
          gradWLatex: `\\frac{\\partial J^{(i)}}{\\partial w_j} = (\\hat{y}^{(i)} - y^{(i)})\\,x_j^{(i)}`,
          gradBLatex: `\\frac{\\partial J^{(i)}}{\\partial b} = (\\hat{y}^{(i)} - y^{(i)})`,
          costLatex: `J^{(i)}(w,b) = \\frac{1}{2}(\\hat{y}^{(i)} - y^{(i)})^2`,
        }
      : {
          batchDesc: `Shuffled mini-batches of B = ${clampedBatchSize} samples (${gdResult.updatesPerEpoch} updates/epoch)`,
          gradWLatex: `\\frac{\\partial J_{\\mathcal{B}}}{\\partial w_j} = \\frac{1}{|\\mathcal{B}|}\\sum_{i\\in\\mathcal{B}}(\\hat{y}^{(i)} - y^{(i)})\\,x_j^{(i)}`,
          gradBLatex: `\\frac{\\partial J_{\\mathcal{B}}}{\\partial b} = \\frac{1}{|\\mathcal{B}|}\\sum_{i\\in\\mathcal{B}}(\\hat{y}^{(i)} - y^{(i)})`,
          costLatex: `J_{\\mathcal{B}}(w,b) = \\frac{1}{2|\\mathcal{B}|}\\sum_{i\\in\\mathcal{B}}(\\hat{y}^{(i)} - y^{(i)})^2`,
        };

  return (
    <div className="space-y-6">
      {/* HEADER & DATASET SCOPE BANNER */}
      <div className="p-5 rounded-xl bg-gradient-to-br from-[#0A162E] via-[#08080A] to-[#121216] border border-[#C8A046]/35 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1">
            <div className="inline-flex items-center gap-2 text-xs font-semibold text-[#E2C068]">
              <TrendingDown className="w-4 h-4" />
              <span>INTERACTIVE GRADIENT DESCENT VISUAL LAB · ACTIVE DATASET</span>
            </div>
            <h2 className="font-display text-xl sm:text-2xl font-bold text-white">
              {getGDAlgorithmLabel(algorithm)}
            </h2>
            <p className="text-xs text-slate-300 max-w-3xl">
              Optimizing strictly on the <span className="font-mono text-sky-300">{validation.nTrain} Training rows</span> of{' '}
              <span className="font-mono text-white">{dataset.fileName}</span> and evaluating generalization on{' '}
              <span className="font-mono text-emerald-300">{validation.nTest} Held-Out Test rows</span> (zero test-set gradient leakage).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <div className="px-3 py-2 rounded-lg bg-[#08080A]/90 border border-white/10">
              <div className="text-[10px] text-slate-400">Target (y)</div>
              <div className="font-mono text-emerald-300 font-semibold">{targetCol}</div>
            </div>
            <div className="px-3 py-2 rounded-lg bg-[#08080A]/90 border border-white/10">
              <div className="text-[10px] text-slate-400">Encoded Features (X)</div>
              <div className="font-mono text-sky-300 font-semibold">{matrices.featureNames.length} cols</div>
            </div>
            <div className="px-3 py-2 rounded-lg bg-[#08080A]/90 border border-white/10">
              <div className="text-[10px] text-slate-400">Scaling (Train Fit)</div>
              <div className="font-mono text-white font-semibold capitalize">{scalingMethod}</div>
            </div>
          </div>
        </div>

        {/* Validation / Scaling Warnings */}
        {validation.warnings.length > 0 && (
          <div className="p-3 rounded-lg bg-amber-950/35 border border-amber-500/40 text-xs text-amber-200 space-y-1">
            {validation.warnings.map((w, i) => (
              <div key={i} className="flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                <span>{w}</span>
              </div>
            ))}
          </div>
        )}

        {/* ALGORITHM SELECTOR + HYPERPARAMETERS */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* Optimizer Selector */}
          <div className="lg:col-span-5 grid grid-cols-3 gap-2">
            {(
              [
                { id: 'bgd', short: 'Batch GD', sub: '1 update/epoch' },
                { id: 'sgd', short: 'Stochastic GD', sub: `${validation.nTrain} updates/epoch` },
                { id: 'mbgd', short: 'Mini-Batch GD', sub: `${Math.ceil(validation.nTrain / clampedBatchSize)} updates/epoch` },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setAlgorithm(opt.id)}
                className={`p-3 rounded-xl border text-left transition-colors cursor-pointer ${
                  algorithm === opt.id
                    ? 'bg-[#F2542D]/20 border-[#F2542D] text-white'
                    : 'bg-[#08080A] border-white/10 text-slate-300 hover:border-white/30'
                }`}
              >
                <div className="font-display text-xs font-bold">{opt.short}</div>
                <div className="text-[11px] text-slate-400 font-mono mt-0.5">{opt.sub}</div>
              </button>
            ))}
          </div>

          {/* Sliders & Primary Feature */}
          <div className="lg:col-span-7 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="p-3 rounded-xl bg-[#08080A] border border-white/10 space-y-1.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-slate-400">Learning Rate η</span>
                <span className="font-mono text-[#E2C068] font-semibold">{learningRate}</span>
              </div>
              <input
                type="range"
                min={Math.max(0.0001, Number((validation.recommendedMaxLr * 0.005).toPrecision(2)))}
                max={Number((validation.recommendedMaxLr * 1.6).toPrecision(2))}
                step={Math.max(0.0001, Number((validation.recommendedMaxLr * 0.01).toPrecision(2)))}
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="w-full accent-[#F2542D]"
              />
              <div className="flex flex-wrap gap-1 pt-0.5">
                {lrPresets.map((p) => (
                  <button
                    key={p.label}
                    type="button"
                    onClick={() => setLearningRate(p.val)}
                    className={`px-1.5 py-0.5 rounded text-[10px] border cursor-pointer ${
                      Math.abs(learningRate - p.val) < 1e-6
                        ? 'bg-[#C8A046] text-[#08080A] border-[#C8A046] font-bold'
                        : 'bg-[#121216] border-white/10 text-slate-300 hover:border-white/30'
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="p-3 rounded-xl bg-[#08080A] border border-white/10 space-y-1.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-slate-400">Epochs</span>
                <span className="font-mono text-white font-semibold">{epochs}</span>
              </div>
              <input
                type="range"
                min="10"
                max="180"
                step="5"
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full accent-[#F2542D]"
              />
              <div className="text-[10px] text-slate-400 font-mono">
                Max Safe η ≈ {validation.recommendedMaxLr.toFixed(4)}
              </div>
            </div>

            <div className="p-3 rounded-xl bg-[#08080A] border border-white/10 space-y-1.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-slate-400">Batch Size B</span>
                <span className="font-mono text-emerald-300 font-semibold">
                  {algorithm === 'bgd' ? validation.nTrain : algorithm === 'sgd' ? 1 : clampedBatchSize}
                </span>
              </div>
              <input
                type="range"
                min="2"
                max={Math.max(4, Math.min(32, validation.nTrain))}
                step="1"
                disabled={algorithm !== 'mbgd'}
                value={clampedBatchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full accent-[#10b981] disabled:opacity-40"
              />
              <div className="text-[10px] text-slate-400">
                {algorithm === 'mbgd' ? 'Active for Mini-Batch' : 'Switch to MBGD to tune'}
              </div>
            </div>

            <label className="p-3 rounded-xl bg-[#08080A] border border-white/10 space-y-1.5 block">
              <span className="text-[11px] text-slate-400 block">1D Plot Feature (xₖ)</span>
              <select
                value={safePrimaryIdx}
                onChange={(e) => setPrimaryFeatureIdx(Number(e.target.value))}
                className="w-full px-2 py-1.5 rounded bg-[#121216] border border-white/15 text-xs text-white font-mono"
              >
                {matrices.featureNames.map((f, idx) => (
                  <option key={f} value={idx}>
                    {f}
                  </option>
                ))}
              </select>
              <div className="text-[10px] text-slate-400">Used for Cost Curve &amp; Line</div>
            </label>
          </div>
        </div>

        {/* GLOBAL TRANSPORT BAR + LIVE STABILITY STATUS */}
        <div className="flex flex-wrap items-center justify-between gap-3 p-3.5 rounded-xl bg-[#08080A] border border-white/10">
          <div className="flex flex-wrap items-center gap-2">
            {playbackState === 'playing' ? (
              <button
                type="button"
                onClick={handlePause}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-amber-500 text-[#08080A] text-xs font-bold cursor-pointer"
              >
                <Pause className="w-3.5 h-3.5" />
                <span>Pause</span>
              </button>
            ) : playbackState === 'paused' ? (
              <button
                type="button"
                onClick={handleResume}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-500 text-[#08080A] text-xs font-bold cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" />
                <span>Resume</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={handlePlay}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white text-xs font-bold cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" />
                <span>Play Epochs</span>
              </button>
            )}

            <button
              type="button"
              onClick={() => {
                setPlaybackState('idle');
                setCurrentEpoch((e) => Math.max(0, e - 1));
              }}
              disabled={activeEpochIdx === 0}
              className="p-2 rounded-lg bg-[#121216] border border-white/10 text-slate-200 hover:bg-white/5 disabled:opacity-40 cursor-pointer"
              title="Previous Epoch"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setPlaybackState('idle');
                setCurrentEpoch((e) => Math.min(maxEpochIdx, e + 1));
              }}
              disabled={activeEpochIdx >= maxEpochIdx}
              className="p-2 rounded-lg bg-[#121216] border border-white/10 text-slate-200 hover:bg-white/5 disabled:opacity-40 cursor-pointer"
              title="Next Epoch"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#121216] border border-white/10 text-slate-200 hover:bg-white/5 text-xs font-medium cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset</span>
            </button>

            <div className="inline-flex items-center rounded-lg overflow-hidden border border-white/10 bg-[#121216]">
              {(['slow', 'normal', 'fast'] as const).map((sp) => (
                <button
                  key={sp}
                  type="button"
                  onClick={() => setSpeedMode(sp)}
                  className={`px-2.5 py-1.5 text-xs capitalize cursor-pointer ${
                    speedMode === sp
                      ? 'bg-[#C8A046] text-[#08080A] font-bold'
                      : 'text-slate-300 hover:text-white'
                  }`}
                >
                  {sp}
                </button>
              ))}
            </div>
          </div>

          {/* Epoch Scrubber */}
          <div className="flex items-center gap-3 flex-1 min-w-[220px] max-w-md">
            <span className="text-xs font-mono tabular-nums text-slate-300 whitespace-nowrap">
              Epoch <strong className="text-white">{activeSnap.epoch}</strong> / {maxEpochIdx}
            </span>
            <input
              type="range"
              min={0}
              max={maxEpochIdx}
              step={1}
              value={activeEpochIdx}
              onChange={(e) => {
                setPlaybackState('paused');
                setCurrentEpoch(Number(e.target.value));
              }}
              className="w-full accent-[#F2542D]"
            />
          </div>

          <div
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium ${
              gdResult.stabilityStatus === 'diverged' || gdResult.stabilityStatus === 'oscillating'
                ? 'bg-rose-950/50 border-rose-500/40 text-rose-200'
                : gdResult.stabilityStatus === 'slow'
                ? 'bg-amber-950/40 border-amber-500/40 text-amber-200'
                : 'bg-emerald-950/40 border-emerald-500/40 text-emerald-200'
            }`}
          >
            {gdResult.stabilityStatus === 'diverged' ? (
              <AlertTriangle className="w-3.5 h-3.5 text-rose-400" />
            ) : (
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
            )}
            <span className="capitalize">{gdResult.stabilityStatus}</span>
          </div>
        </div>

        {/* Divergence Alert if triggered */}
        {gdResult.diverged && (
          <div className="p-3.5 rounded-xl bg-rose-950/40 border border-rose-500/50 flex flex-wrap items-center justify-between gap-3 text-xs text-rose-200">
            <div className="flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
              <div>
                <strong className="text-white">Gradient Divergence Detected:</strong> {gdResult.stabilityMessage}
              </div>
            </div>
            <button
              type="button"
              onClick={() => setLearningRate(Number(Math.max(1e-4, validation.recommendedMaxLr * 0.2).toPrecision(2)))}
              className="px-3 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-[#08080A] font-bold cursor-pointer shrink-0"
            >
              Apply Safe η = {Number(Math.max(1e-4, validation.recommendedMaxLr * 0.2).toPrecision(2))}
            </button>
          </div>
        )}

        {/* LIVE KPI STRIP (Train vs Held-Out Test) */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          <div className="p-3 rounded-lg bg-[#08080A] border border-white/10">
            <div className="text-[11px] text-slate-400">Train Cost J(w,b)</div>
            <div className="font-mono text-base font-bold text-sky-300 tabular-nums mt-0.5">
              {fmtNum(activeSnap.trainCost, 3)}
            </div>
          </div>
          <div className="p-3 rounded-lg bg-[#08080A] border border-white/10">
            <div className="text-[11px] text-slate-400">Test Cost (Held-Out)</div>
            <div className="font-mono text-base font-bold text-[#F2542D] tabular-nums mt-0.5">
              {fmtNum(activeSnap.testCost, 3)}
            </div>
          </div>
          <div className="p-3 rounded-lg bg-[#08080A] border border-white/10">
            <div className="text-[11px] text-slate-400">Test RMSE</div>
            <div className="font-mono text-base font-bold text-white tabular-nums mt-0.5">
              {fmtNum(activeSnap.testRmse, 3)}
            </div>
          </div>
          <div className="p-3 rounded-lg bg-[#08080A] border border-white/10">
            <div className="text-[11px] text-slate-400">Test R² Score</div>
            <div className="font-mono text-base font-bold text-emerald-300 tabular-nums mt-0.5">
              {fmtNum(activeSnap.testR2, 4)}
            </div>
          </div>
          <div className="p-3 rounded-lg bg-[#08080A] border border-white/10">
            <div className="text-[11px] text-slate-400">Updates Applied</div>
            <div className="font-mono text-base font-bold text-[#E2C068] tabular-nums mt-0.5">
              {activeSnap.updatesCumulative.toLocaleString()}
            </div>
          </div>
          <div className="p-3 rounded-lg bg-[#08080A] border border-white/10">
            <div className="text-[11px] text-slate-400">Gradient Norm ||∇J||</div>
            <div className="font-mono text-base font-bold text-purple-300 tabular-nums mt-0.5">
              {fmtNum(activeSnap.gradNorm, 3)}
            </div>
          </div>
        </div>
      </div>

      {/* SECTION 1: 7 INTERACTIVE ANIMATED GRAPHS */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* GRAPH 1: LOSS VS EPOCHS */}
        <InteractiveChartFrame
          title="1. Loss vs Epochs (Train vs Held-Out Test)"
          subtitle={`Cost J(w,b) across epochs 0 → ${maxEpochIdx} · Active cursor at Epoch ${activeSnap.epoch}`}
          fileNameSlug={`gd_loss_vs_epochs_${algorithm}`}
          controls={renderChartPlaybackControls()}
          legend={[
            { label: 'Train Cost J', color: '#38bdf8' },
            { label: 'Test Cost J (Held-Out)', color: '#F2542D' },
          ]}
        >
          {(() => {
            const full = gdResult.history;
            const maxCost = Math.max(
              1e-3,
              ...full.map((h) => Math.max(h.trainCost, h.testCost)),
            );
            const minCost = Math.min(0, ...full.map((h) => Math.min(h.trainCost, h.testCost)));
            const mx = (ep: number) => 52 + (ep / Math.max(1, maxEpochIdx)) * 395;
            const my = (c: number) => 185 - ((c - minCost) / (maxCost - minCost || 1)) * 155;
            const inspEpoch = hoverLossEpoch ?? activeEpochIdx;
            const inspSnap = full[Math.min(inspEpoch, full.length - 1)];

            return (
              <div className="space-y-2">
                <svg viewBox="0 0 470 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                  <line x1="52" y1="185" x2="452" y2="185" stroke="#334155" />
                  <line x1="52" y1="22" x2="52" y2="185" stroke="#334155" />
                  <text x="45" y="30" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">
                    {fmtNum(maxCost, 1)}
                  </text>
                  <text x="45" y="185" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">
                    {fmtNum(minCost, 1)}
                  </text>

                  {/* Ghost full trajectories */}
                  {full.length > 1 && (
                    <>
                      <polyline
                        fill="none"
                        stroke="#38bdf8"
                        strokeOpacity="0.2"
                        strokeWidth="1.4"
                        strokeDasharray="3 3"
                        points={full.map((h) => `${mx(h.epoch)},${my(h.trainCost)}`).join(' ')}
                      />
                      <polyline
                        fill="none"
                        stroke="#F2542D"
                        strokeOpacity="0.2"
                        strokeWidth="1.4"
                        strokeDasharray="3 3"
                        points={full.map((h) => `${mx(h.epoch)},${my(h.testCost)}`).join(' ')}
                      />
                    </>
                  )}

                  {/* Active animated trajectories */}
                  {visibleHistory.length > 1 && (
                    <>
                      <polyline
                        fill="none"
                        stroke="#38bdf8"
                        strokeWidth="2.4"
                        points={visibleHistory.map((h) => `${mx(h.epoch)},${my(h.trainCost)}`).join(' ')}
                      />
                      <polyline
                        fill="none"
                        stroke="#F2542D"
                        strokeWidth="2.2"
                        points={visibleHistory.map((h) => `${mx(h.epoch)},${my(h.testCost)}`).join(' ')}
                      />
                    </>
                  )}

                  {/* Current epoch vertical cursor */}
                  <line
                    x1={mx(activeSnap.epoch)}
                    y1="22"
                    x2={mx(activeSnap.epoch)}
                    y2="185"
                    stroke="#E2C068"
                    strokeDasharray="4 3"
                    strokeWidth="1.2"
                  />
                  <circle cx={mx(activeSnap.epoch)} cy={my(activeSnap.trainCost)} r="4.5" fill="#38bdf8" stroke="#08080A" strokeWidth="1.5" />
                  <circle cx={mx(activeSnap.epoch)} cy={my(activeSnap.testCost)} r="4.5" fill="#F2542D" stroke="#08080A" strokeWidth="1.5" />

                  {/* Hover hit targets */}
                  {full.map((h, idx) => (
                    <rect
                      key={h.epoch}
                      x={mx(h.epoch) - 200 / Math.max(1, full.length)}
                      y="20"
                      width={Math.max(5, 400 / Math.max(1, full.length))}
                      height="168"
                      fill="transparent"
                      className="cursor-crosshair"
                      onMouseEnter={() => setHoverLossEpoch(idx)}
                      onMouseLeave={() => setHoverLossEpoch(null)}
                    />
                  ))}

                  <text x="252" y="208" fill="#94a3b8" fontSize="9" textAnchor="middle">
                    Epochs (0 → {maxEpochIdx})
                  </text>
                </svg>

                {inspSnap && (
                  <div className="text-[11px] font-mono text-slate-200 bg-[#121216] border border-white/10 rounded px-3 py-1.5 flex flex-wrap justify-between gap-2">
                    <span>Epoch {inspSnap.epoch}</span>
                    <span className="text-sky-300">Train J: {fmtNum(inspSnap.trainCost, 3)}</span>
                    <span className="text-[#F2542D]">Test J: {fmtNum(inspSnap.testCost, 3)}</span>
                    <span className="text-emerald-300">Test R²: {fmtNum(inspSnap.testR2, 3)}</span>
                  </div>
                )}
              </div>
            );
          })()}
        </InteractiveChartFrame>

        {/* GRAPH 2: COST FUNCTION / OPTIMIZATION CURVE */}
        <InteractiveChartFrame
          title={`2. Cost Function Optimization Curve J(${primaryFeatureName})`}
          subtitle={`1D convex slice of J along weight w[${primaryFeatureName}] showing descent ball & trajectory`}
          fileNameSlug={`gd_cost_surface_${algorithm}`}
          controls={renderChartPlaybackControls()}
          legend={[
            { label: 'Cost Parabola J(w)', color: '#E2C068' },
            { label: 'Descent Path', color: '#38bdf8' },
            { label: 'Active Step Ball', color: '#F2542D' },
          ]}
        >
          {(() => {
            const pts = costCurveData.curve;
            if (pts.length < 2) {
              return <div className="text-xs text-slate-400 p-4">Insufficient data to plot cost curve.</div>;
            }
            const trailPts = visibleHistory.map((h) => ({
              epoch: h.epoch,
              w: h.weights[safePrimaryIdx] ?? 0,
              cost: evalCurveCostAtW(h.weights[safePrimaryIdx] ?? 0),
            }));
            const minW = pts[0].w;
            const maxW = pts[pts.length - 1].w;
            const allCosts = [...pts.map((p) => p.cost), ...trailPts.map((p) => p.cost)];
            const minC = Math.min(...allCosts);
            const maxC = Math.max(minC + 1e-3, ...allCosts);
            const mx = (w: number) => 52 + ((w - minW) / (maxW - minW || 1)) * 395;
            const my = (c: number) => 185 - ((c - minC) / (maxC - minC || 1)) * 155;
            const activeBall = trailPts[trailPts.length - 1] ?? {
              epoch: 0,
              w: 0,
              cost: pts[0].cost,
            };
            const hoveredPt = hoverCostIdx !== null ? pts[hoverCostIdx] : null;

            return (
              <div className="space-y-2">
                <svg viewBox="0 0 470 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                  <line x1="52" y1="185" x2="452" y2="185" stroke="#334155" />
                  <line x1="52" y1="22" x2="52" y2="185" stroke="#334155" />
                  <text x="45" y="30" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">
                    {fmtNum(maxC, 1)}
                  </text>
                  <text x="45" y="185" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">
                    {fmtNum(minC, 1)}
                  </text>

                  {/* Analytical slice minimum marker */}
                  <line
                    x1={mx(costCurveData.exactWOptOnSlice)}
                    y1="26"
                    x2={mx(costCurveData.exactWOptOnSlice)}
                    y2="185"
                    stroke="#10b981"
                    strokeDasharray="3 3"
                    strokeOpacity="0.6"
                  />
                  <text
                    x={mx(costCurveData.exactWOptOnSlice)}
                    y="19"
                    fill="#34d399"
                    fontSize="8"
                    fontFamily="monospace"
                    textAnchor="middle"
                  >
                    w* = {fmtNum(costCurveData.exactWOptOnSlice, 2)}
                  </text>

                  {/* Convex J(w) parabola */}
                  <polyline
                    fill="none"
                    stroke="#E2C068"
                    strokeWidth="2.4"
                    points={pts.map((p) => `${mx(p.w)},${my(p.cost)}`).join(' ')}
                  />

                  {/* Optimizer path trail */}
                  {trailPts.length > 1 && (
                    <polyline
                      fill="none"
                      stroke="#38bdf8"
                      strokeWidth="1.8"
                      points={trailPts.map((p) => `${mx(p.w)},${my(p.cost)}`).join(' ')}
                    />
                  )}
                  {trailPts.slice(0, -1).map((p) => (
                    <circle key={p.epoch} cx={mx(p.w)} cy={my(p.cost)} r="2.2" fill="#38bdf8" opacity="0.65" />
                  ))}

                  {/* Current Epoch Descent Ball */}
                  <circle
                    cx={mx(activeBall.w)}
                    cy={my(activeBall.cost)}
                    r="6"
                    fill="#F2542D"
                    stroke="#ffffff"
                    strokeWidth="1.8"
                  />

                  {/* Hover targets along parabola */}
                  {pts.map((p, idx) => (
                    <circle
                      key={idx}
                      cx={mx(p.w)}
                      cy={my(p.cost)}
                      r="6"
                      fill="transparent"
                      className="cursor-crosshair"
                      onMouseEnter={() => setHoverCostIdx(idx)}
                      onMouseLeave={() => setHoverCostIdx(null)}
                    />
                  ))}

                  <text x="252" y="208" fill="#94a3b8" fontSize="9" textAnchor="middle">
                    Weight w[{primaryFeatureName}]
                  </text>
                </svg>

                <div className="text-[11px] font-mono text-slate-200 bg-[#121216] border border-white/10 rounded px-3 py-1.5 flex flex-wrap justify-between gap-2">
                  {hoveredPt ? (
                    <>
                      <span className="text-[#E2C068]">Hovered Curve Point</span>
                      <span>w = {fmtNum(hoveredPt.w, 3)}</span>
                      <span>J(w) = {fmtNum(hoveredPt.cost, 3)}</span>
                    </>
                  ) : (
                    <>
                      <span className="text-[#F2542D]">Epoch {activeBall.epoch} Position</span>
                      <span>w = {fmtNum(activeBall.w, 3)}</span>
                      <span>J(w) = {fmtNum(activeBall.cost, 3)}</span>
                      <span className="text-emerald-300">Slice w* = {fmtNum(costCurveData.exactWOptOnSlice, 3)}</span>
                    </>
                  )}
                </div>
              </div>
            );
          })()}
        </InteractiveChartFrame>

        {/* GRAPH 3: ACTUAL VS PREDICTED */}
        <InteractiveChartFrame
          title={`3. Actual vs Predicted (${targetCol})`}
          subtitle={`Train & Held-Out Test predictions evolving live at Epoch ${activeSnap.epoch}`}
          fileNameSlug={`gd_actual_vs_predicted_${algorithm}`}
          controls={renderChartPlaybackControls()}
          legend={[
            { label: 'Train Split', color: '#38bdf8' },
            { label: 'Held-Out Test Split', color: '#F2542D' },
            { label: 'Ideal y = ŷ', color: '#10b981' },
          ]}
        >
          {(() => {
            const allVals = [
              ...yTrain,
              ...yTest,
              ...livePredictions.trainPreds.filter(Number.isFinite),
              ...livePredictions.testPreds.filter(Number.isFinite),
            ];
            const minV = Math.min(...allVals);
            const maxV = Math.max(minV + 1e-3, ...allVals);
            const mx = (v: number) => 52 + ((v - minV) / (maxV - minV || 1)) * 395;
            const my = (v: number) => 185 - ((v - minV) / (maxV - minV || 1)) * 155;

            return (
              <div className="space-y-2">
                <svg viewBox="0 0 470 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                  <line x1="52" y1="185" x2="452" y2="185" stroke="#334155" />
                  <line x1="52" y1="22" x2="52" y2="185" stroke="#334155" />
                  <text x="45" y="30" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">
                    {fmtNum(maxV, 1)}
                  </text>
                  <text x="45" y="185" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">
                    {fmtNum(minV, 1)}
                  </text>

                  {/* Ideal diagonal y = yHat */}
                  <line
                    x1={mx(minV)}
                    y1={my(minV)}
                    x2={mx(maxV)}
                    y2={my(maxV)}
                    stroke="#10b981"
                    strokeDasharray="4 4"
                    strokeWidth="1.6"
                  />

                  {/* Train points */}
                  {yTrain.slice(0, 350).map((actual, i) => {
                    const pred = livePredictions.trainPreds[i];
                    if (!Number.isFinite(pred)) return null;
                    return (
                      <circle
                        key={`tr-${i}`}
                        cx={mx(actual)}
                        cy={my(pred)}
                        r="3.3"
                        fill="#38bdf8"
                        fillOpacity="0.65"
                        className="cursor-pointer"
                        onMouseEnter={() =>
                          setHoverPredPoint({
                            split: 'Train',
                            idx: i + 1,
                            actual,
                            pred,
                            err: pred - actual,
                          })
                        }
                        onMouseLeave={() => setHoverPredPoint(null)}
                      />
                    );
                  })}

                  {/* Held-out Test points */}
                  {yTest.slice(0, 200).map((actual, i) => {
                    const pred = livePredictions.testPreds[i];
                    if (!Number.isFinite(pred)) return null;
                    return (
                      <circle
                        key={`te-${i}`}
                        cx={mx(actual)}
                        cy={my(pred)}
                        r="4.5"
                        fill="#F2542D"
                        stroke="#ffffff"
                        strokeWidth="1"
                        className="cursor-pointer"
                        onMouseEnter={() =>
                          setHoverPredPoint({
                            split: 'Test',
                            idx: i + 1,
                            actual,
                            pred,
                            err: pred - actual,
                          })
                        }
                        onMouseLeave={() => setHoverPredPoint(null)}
                      />
                    );
                  })}

                  <text x="252" y="208" fill="#94a3b8" fontSize="9" textAnchor="middle">
                    Actual {targetCol} (y) vs Predicted ŷ
                  </text>
                </svg>

                <div className="text-[11px] font-mono text-slate-200 bg-[#121216] border border-white/10 rounded px-3 py-1.5 flex flex-wrap justify-between gap-2">
                  {hoverPredPoint ? (
                    <>
                      <span className={hoverPredPoint.split === 'Test' ? 'text-[#F2542D]' : 'text-sky-300'}>
                        {hoverPredPoint.split} Row #{hoverPredPoint.idx}
                      </span>
                      <span>Actual: {fmtNum(hoverPredPoint.actual, 2)}</span>
                      <span>Predicted: {fmtNum(hoverPredPoint.pred, 2)}</span>
                      <span>Error: {fmtNum(hoverPredPoint.err, 2)}</span>
                    </>
                  ) : (
                    <>
                      <span>Epoch {activeSnap.epoch} Fit</span>
                      <span className="text-sky-300">Train RMSE: {fmtNum(activeSnap.trainRmse, 3)}</span>
                      <span className="text-[#F2542D]">Test RMSE: {fmtNum(activeSnap.testRmse, 3)}</span>
                      <span className="text-emerald-300">Test R²: {fmtNum(activeSnap.testR2, 3)}</span>
                    </>
                  )}
                </div>
              </div>
            );
          })()}
        </InteractiveChartFrame>

        {/* GRAPH 4: ANIMATED REGRESSION LINE */}
        <InteractiveChartFrame
          title={`4. Animated Regression Line (${primaryFeatureName} → ${targetCol})`}
          subtitle={`ŷ = ${fmtNum(regressionProjection.slope, 3)}·x + ${fmtNum(regressionProjection.interceptEff, 3)} at Epoch ${activeSnap.epoch}`}
          fileNameSlug={`gd_regression_line_${algorithm}`}
          controls={
            <div className="flex flex-wrap items-center gap-2">
              <label className="inline-flex items-center gap-1 text-[11px] text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showTestOnLine}
                  onChange={(e) => setShowTestOnLine(e.target.checked)}
                  className="accent-[#F2542D]"
                />
                <span>Show Test</span>
              </label>
              {renderChartPlaybackControls()}
            </div>
          }
          legend={[
            { label: 'Train Samples', color: '#38bdf8' },
            ...(showTestOnLine ? [{ label: 'Test Samples (Never Trained)', color: '#10b981' }] : []),
            { label: 'GD Line ŷ(x)', color: '#F2542D' },
          ]}
        >
          {(() => {
            const { slope, interceptEff, trainPoints, testPoints } = regressionProjection;
            const visiblePts = showTestOnLine ? [...trainPoints, ...testPoints] : trainPoints;
            const allX = visiblePts.map((p) => p.x);
            const minX = Math.min(...allX);
            const maxX = Math.max(minX + 1e-3, ...allX);
            const lineYStart = slope * minX + interceptEff;
            const lineYEnd = slope * maxX + interceptEff;
            const allY = [
              ...visiblePts.map((p) => p.y),
              ...(Number.isFinite(lineYStart) ? [lineYStart] : []),
              ...(Number.isFinite(lineYEnd) ? [lineYEnd] : []),
            ];
            const minY = Math.min(...allY);
            const maxY = Math.max(minY + 1e-3, ...allY);

            const mx = (x: number) => 52 + ((x - minX) / (maxX - minX || 1)) * 395;
            const my = (y: number) => 185 - ((y - minY) / (maxY - minY || 1)) * 155;

            return (
              <div className="space-y-2">
                <svg viewBox="0 0 470 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                  <line x1="52" y1="185" x2="452" y2="185" stroke="#334155" />
                  <line x1="52" y1="22" x2="52" y2="185" stroke="#334155" />
                  <text x="45" y="30" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">
                    {fmtNum(maxY, 1)}
                  </text>
                  <text x="45" y="185" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">
                    {fmtNum(minY, 1)}
                  </text>

                  {/* Train scatter */}
                  {trainPoints.slice(0, 350).map((pt, i) => (
                    <circle
                      key={`rtr-${i}`}
                      cx={mx(pt.x)}
                      cy={my(pt.y)}
                      r="3.4"
                      fill="#38bdf8"
                      fillOpacity="0.7"
                      className="cursor-pointer"
                      onMouseEnter={() =>
                        setHoverRegPoint({
                          split: 'Train',
                          idx: i + 1,
                          x: pt.x,
                          actualY: pt.y,
                          lineY: slope * pt.x + interceptEff,
                        })
                      }
                      onMouseLeave={() => setHoverRegPoint(null)}
                    />
                  ))}

                  {/* Optional Test scatter */}
                  {showTestOnLine &&
                    testPoints.slice(0, 200).map((pt, i) => (
                      <circle
                        key={`rte-${i}`}
                        cx={mx(pt.x)}
                        cy={my(pt.y)}
                        r="4"
                        fill="#10b981"
                        stroke="#08080A"
                        strokeWidth="1"
                        className="cursor-pointer"
                        onMouseEnter={() =>
                          setHoverRegPoint({
                            split: 'Test',
                            idx: i + 1,
                            x: pt.x,
                            actualY: pt.y,
                            lineY: slope * pt.x + interceptEff,
                          })
                        }
                        onMouseLeave={() => setHoverRegPoint(null)}
                      />
                    ))}

                  {/* Residual highlight on hover */}
                  {hoverRegPoint && Number.isFinite(hoverRegPoint.lineY) && (
                    <line
                      x1={mx(hoverRegPoint.x)}
                      y1={my(hoverRegPoint.actualY)}
                      x2={mx(hoverRegPoint.x)}
                      y2={my(hoverRegPoint.lineY)}
                      stroke="#E2C068"
                      strokeDasharray="3 2"
                      strokeWidth="1.4"
                    />
                  )}

                  {/* Animated Regression Line */}
                  {Number.isFinite(lineYStart) && Number.isFinite(lineYEnd) && (
                    <line
                      x1={mx(minX)}
                      y1={my(lineYStart)}
                      x2={mx(maxX)}
                      y2={my(lineYEnd)}
                      stroke="#F2542D"
                      strokeWidth="2.8"
                    />
                  )}

                  <text x="252" y="208" fill="#94a3b8" fontSize="9" textAnchor="middle">
                    {primaryFeatureName} ({fmtNum(minX, 2)} → {fmtNum(maxX, 2)})
                  </text>
                </svg>

                <div className="text-[11px] font-mono text-slate-200 bg-[#121216] border border-white/10 rounded px-3 py-1.5 flex flex-wrap justify-between gap-2">
                  {hoverRegPoint ? (
                    <>
                      <span className={hoverRegPoint.split === 'Test' ? 'text-emerald-300' : 'text-sky-300'}>
                        {hoverRegPoint.split} #{hoverRegPoint.idx}
                      </span>
                      <span>x = {fmtNum(hoverRegPoint.x, 3)}</span>
                      <span>Actual y = {fmtNum(hoverRegPoint.actualY, 2)}</span>
                      <span>Line ŷ = {fmtNum(hoverRegPoint.lineY, 2)}</span>
                    </>
                  ) : (
                    <>
                      <span className="text-[#F2542D]">
                        Slope w = {fmtNum(slope, 3)}
                      </span>
                      <span>Effective Intercept = {fmtNum(interceptEff, 3)}</span>
                      <span className="text-slate-400">
                        {matrices.featureNames.length > 1
                          ? `(Other ${matrices.featureNames.length - 1} feature(s) held at Train mean)`
                          : '(Single-feature exact fit)'}
                      </span>
                    </>
                  )}
                </div>
              </div>
            );
          })()}
        </InteractiveChartFrame>

        {/* GRAPH 5: WEIGHT AND BIAS UPDATES */}
        <InteractiveChartFrame
          title="5. Weight & Bias Parameter Updates"
          subtitle={`Live evolution of weights w and bias b across epochs 0 → ${activeSnap.epoch}`}
          fileNameSlug={`gd_weight_bias_updates_${algorithm}`}
          controls={renderChartPlaybackControls()}
          legend={[
            { label: 'Bias b', color: '#E2C068' },
            ...matrices.featureNames.slice(0, 5).map((f, j) => ({
              label: `w[${f}]`,
              color: PARAM_COLORS[j % PARAM_COLORS.length],
            })),
          ]}
        >
          {(() => {
            const full = gdResult.history;
            const numShown = Math.min(5, matrices.featureNames.length);
            const allParams = full.flatMap((h) => [h.bias, ...h.weights.slice(0, numShown)]);
            const minP = Math.min(0, ...allParams);
            const maxP = Math.max(0.5, ...allParams);
            const mx = (ep: number) => 52 + (ep / Math.max(1, maxEpochIdx)) * 395;
            const my = (v: number) => 185 - ((v - minP) / (maxP - minP || 1)) * 155;
            const inspIdx = hoverWeightEpoch ?? activeEpochIdx;
            const inspSnap = full[Math.min(inspIdx, full.length - 1)];

            return (
              <div className="space-y-2">
                <svg viewBox="0 0 470 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                  <line x1="52" y1="185" x2="452" y2="185" stroke="#334155" />
                  <line x1="52" y1="22" x2="52" y2="185" stroke="#334155" />
                  <line x1="52" y1={my(0)} x2="452" y2={my(0)} stroke="#475569" strokeDasharray="3 3" strokeOpacity="0.5" />
                  <text x="45" y="30" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">
                    {fmtNum(maxP, 1)}
                  </text>
                  <text x="45" y="185" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">
                    {fmtNum(minP, 1)}
                  </text>

                  {/* Weight lines */}
                  {Array.from({ length: numShown }).map((_, j) => {
                    const col = PARAM_COLORS[j % PARAM_COLORS.length];
                    return (
                      <g key={j}>
                        {visibleHistory.length > 1 && (
                          <polyline
                            fill="none"
                            stroke={col}
                            strokeWidth="2"
                            points={visibleHistory.map((h) => `${mx(h.epoch)},${my(h.weights[j] ?? 0)}`).join(' ')}
                          />
                        )}
                        <circle cx={mx(activeSnap.epoch)} cy={my(activeSnap.weights[j] ?? 0)} r="3.8" fill={col} />
                      </g>
                    );
                  })}

                  {/* Bias line */}
                  {visibleHistory.length > 1 && (
                    <polyline
                      fill="none"
                      stroke="#E2C068"
                      strokeWidth="2.4"
                      strokeDasharray="5 2"
                      points={visibleHistory.map((h) => `${mx(h.epoch)},${my(h.bias)}`).join(' ')}
                    />
                  )}
                  <circle cx={mx(activeSnap.epoch)} cy={my(activeSnap.bias)} r="4.2" fill="#E2C068" />

                  <line
                    x1={mx(activeSnap.epoch)}
                    y1="22"
                    x2={mx(activeSnap.epoch)}
                    y2="185"
                    stroke="#ffffff"
                    strokeOpacity="0.25"
                    strokeDasharray="3 3"
                  />

                  {full.map((h, idx) => (
                    <rect
                      key={h.epoch}
                      x={mx(h.epoch) - 200 / Math.max(1, full.length)}
                      y="20"
                      width={Math.max(5, 400 / Math.max(1, full.length))}
                      height="168"
                      fill="transparent"
                      className="cursor-crosshair"
                      onMouseEnter={() => setHoverWeightEpoch(idx)}
                      onMouseLeave={() => setHoverWeightEpoch(null)}
                    />
                  ))}

                  <text x="252" y="208" fill="#94a3b8" fontSize="9" textAnchor="middle">
                    Epochs (0 → {maxEpochIdx})
                  </text>
                </svg>

                {inspSnap && (
                  <div className="text-[11px] font-mono text-slate-200 bg-[#121216] border border-white/10 rounded px-3 py-1.5 flex flex-wrap gap-3">
                    <span className="text-white">Ep {inspSnap.epoch}:</span>
                    <span className="text-[#E2C068]">b={fmtNum(inspSnap.bias, 3)}</span>
                    {matrices.featureNames.slice(0, 4).map((f, j) => (
                      <span key={f} style={{ color: PARAM_COLORS[j % PARAM_COLORS.length] }}>
                        w[{f.slice(0, 10)}]={fmtNum(inspSnap.weights[j] ?? 0, 3)}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            );
          })()}
        </InteractiveChartFrame>

        {/* GRAPH 6: LEARNING RATE COMPARISON */}
        <InteractiveChartFrame
          title={`6. Learning Rate (η) Comparison (${algorithm.toUpperCase()})`}
          subtitle="Too slow vs balanced vs aggressive vs diverging learning rates on the exact same Train split"
          fileNameSlug={`gd_lr_comparison_${algorithm}`}
          controls={renderChartPlaybackControls()}
          legend={lrComparison.map((r) => ({ label: r.label, color: r.color }))}
        >
          {(() => {
            if (lrComparison.length === 0) return null;
            const baselineCost = Math.max(1e-3, lrComparison[0]?.result.history[0]?.trainCost ?? 1);
            const yCap = baselineCost * 2.4;
            const clampCost = (c: number) => Math.min(yCap, Math.max(0, Number.isFinite(c) ? c : yCap));
            const mx = (ep: number) => 52 + (ep / Math.max(1, maxEpochIdx)) * 395;
            const my = (c: number) => 185 - (clampCost(c) / (yCap || 1)) * 155;
            const inspEp = hoverLrEpoch ?? activeEpochIdx;

            return (
              <div className="space-y-2">
                <svg viewBox="0 0 470 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                  <line x1="52" y1="185" x2="452" y2="185" stroke="#334155" />
                  <line x1="52" y1="22" x2="52" y2="185" stroke="#334155" />
                  <text x="45" y="30" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">
                    {fmtNum(yCap, 1)}
                  </text>
                  <text x="45" y="185" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">
                    0
                  </text>

                  {lrComparison.map((run) => {
                    const slice = run.result.history.slice(0, activeEpochIdx + 1);
                    const lastPt = slice[slice.length - 1];
                    return (
                      <g key={run.label}>
                        {slice.length > 1 && (
                          <polyline
                            fill="none"
                            stroke={run.color}
                            strokeWidth={run.role === 'active' ? '2.8' : '1.9'}
                            strokeDasharray={run.role === 'diverging' ? '4 2' : undefined}
                            points={slice.map((h) => `${mx(h.epoch)},${my(h.trainCost)}`).join(' ')}
                          />
                        )}
                        {lastPt && (
                          <circle
                            cx={mx(lastPt.epoch)}
                            cy={my(lastPt.trainCost)}
                            r={run.role === 'active' ? '4.5' : '3.3'}
                            fill={run.color}
                          />
                        )}
                      </g>
                    );
                  })}

                  <line
                    x1={mx(activeSnap.epoch)}
                    y1="22"
                    x2={mx(activeSnap.epoch)}
                    y2="185"
                    stroke="#E2C068"
                    strokeOpacity="0.4"
                    strokeDasharray="3 3"
                  />

                  {gdResult.history.map((h, idx) => (
                    <rect
                      key={h.epoch}
                      x={mx(h.epoch) - 200 / Math.max(1, gdResult.history.length)}
                      y="20"
                      width={Math.max(5, 400 / Math.max(1, gdResult.history.length))}
                      height="168"
                      fill="transparent"
                      className="cursor-crosshair"
                      onMouseEnter={() => setHoverLrEpoch(idx)}
                      onMouseLeave={() => setHoverLrEpoch(null)}
                    />
                  ))}

                  <text x="252" y="208" fill="#94a3b8" fontSize="9" textAnchor="middle">
                    Epochs (Diverging runs clamped at 2.4× initial cost)
                  </text>
                </svg>

                <div className="text-[11px] font-mono text-slate-200 bg-[#121216] border border-white/10 rounded px-3 py-1.5 flex flex-wrap gap-3">
                  <span className="text-white">Ep {inspEp}:</span>
                  {lrComparison.map((r) => {
                    const snap = r.result.history[Math.min(inspEp, r.result.history.length - 1)];
                    return (
                      <span key={r.label} style={{ color: r.color }}>
                        {r.label.split(' ')[0]}={r.result.diverged && inspEp >= (r.result.divergedAtEpoch ?? 999) ? 'DIVERGED' : fmtNum(snap?.trainCost ?? 0, 2)}
                      </span>
                    );
                  })}
                </div>
              </div>
            );
          })()}
        </InteractiveChartFrame>
      </div>

      {/* GRAPH 7 (FULL WIDTH): BGD VS SGD VS MBGD COMPARISON */}
      <InteractiveChartFrame
        title="7. BGD vs SGD vs Mini-Batch GD Convergence Comparison"
        subtitle={`Matched η = ${learningRate}, Epochs = ${epochs}, Seed = ${randomState}, MBGD Batch = ${clampedBatchSize} on "${dataset.fileName}"`}
        fileNameSlug="gd_bgd_vs_sgd_vs_mbgd"
        controls={renderChartPlaybackControls()}
        legend={optimizerSuite.map((o) => ({ label: `${o.algorithmName}`, color: o.color }))}
      >
        {(() => {
          if (optimizerSuite.length === 0) return null;
          const baseInit = Math.max(1e-3, optimizerSuite[0].result.history[0]?.trainCost ?? 1);
          const allFiniteCosts = optimizerSuite.flatMap((o) =>
            o.result.history.map((h) => Math.min(baseInit * 2.2, h.trainCost)),
          );
          const maxC = Math.max(1e-3, ...allFiniteCosts);
          const mx = (ep: number) => 56 + (ep / Math.max(1, maxEpochIdx)) * 660;
          const my = (c: number) => 195 - (Math.min(maxC, Math.max(0, c)) / (maxC || 1)) * 165;
          const inspEp = hoverOptEpoch ?? activeEpochIdx;

          return (
            <div className="space-y-2">
              <svg viewBox="0 0 740 230" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                <line x1="56" y1="195" x2="720" y2="195" stroke="#334155" />
                <line x1="56" y1="22" x2="56" y2="195" stroke="#334155" />
                <text x="48" y="30" fill="#94a3b8" fontSize="9.5" fontFamily="monospace" textAnchor="end">
                  {fmtNum(maxC, 1)}
                </text>
                <text x="48" y="195" fill="#94a3b8" fontSize="9.5" fontFamily="monospace" textAnchor="end">
                  0
                </text>

                {optimizerSuite.map((opt) => {
                  const slice = opt.result.history.slice(0, activeEpochIdx + 1);
                  const last = slice[slice.length - 1];
                  return (
                    <g key={opt.algorithm}>
                      {slice.length > 1 && (
                        <polyline
                          fill="none"
                          stroke={opt.color}
                          strokeWidth={opt.algorithm === algorithm ? '3' : '2.1'}
                          strokeOpacity={opt.algorithm === algorithm ? '1' : '0.85'}
                          points={slice.map((h) => `${mx(h.epoch)},${my(h.trainCost)}`).join(' ')}
                        />
                      )}
                      {last && (
                        <circle
                          cx={mx(last.epoch)}
                          cy={my(last.trainCost)}
                          r={opt.algorithm === algorithm ? '5' : '3.8'}
                          fill={opt.color}
                        />
                      )}
                    </g>
                  );
                })}

                <line
                  x1={mx(activeSnap.epoch)}
                  y1="22"
                  x2={mx(activeSnap.epoch)}
                  y2="195"
                  stroke="#E2C068"
                  strokeDasharray="4 3"
                  strokeOpacity="0.6"
                />

                {gdResult.history.map((h, idx) => (
                  <rect
                    key={h.epoch}
                    x={mx(h.epoch) - 330 / Math.max(1, gdResult.history.length)}
                    y="20"
                    width={Math.max(6, 660 / Math.max(1, gdResult.history.length))}
                    height="178"
                    fill="transparent"
                    className="cursor-crosshair"
                    onMouseEnter={() => setHoverOptEpoch(idx)}
                    onMouseLeave={() => setHoverOptEpoch(null)}
                  />
                ))}

                <text x="388" y="218" fill="#94a3b8" fontSize="9.5" textAnchor="middle">
                  Epochs (0 → {maxEpochIdx}) · Hover any epoch to compare BGD vs SGD vs MBGD Train Cost
                </text>
              </svg>

              <div className="text-[11px] font-mono text-slate-200 bg-[#121216] border border-white/10 rounded px-3 py-1.5 flex flex-wrap justify-between gap-3">
                <span className="text-white">Epoch {inspEp}:</span>
                {optimizerSuite.map((o) => {
                  const snap = o.result.history[Math.min(inspEp, o.result.history.length - 1)];
                  return (
                    <span key={o.algorithm} style={{ color: o.color }}>
                      {o.shortLabel} J = {o.result.diverged && inspEp >= (o.result.divergedAtEpoch ?? 999) ? 'DIVERGED' : fmtNum(snap?.trainCost ?? 0, 3)} (Updates: {snap?.updatesCumulative ?? 0})
                    </span>
                  );
                })}
              </div>
            </div>
          );
        })()}
      </InteractiveChartFrame>

      {/* SECTION 2: MATHEMATICAL FORMULAS & LIVE NUMERICAL CALCULATION */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 p-5 rounded-xl bg-[#08080A] border border-white/10 space-y-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-sky-300">
            <Activity className="w-4 h-4" />
            <span>MATHEMATICAL FORMULATION ({getGDAlgorithmLabel(algorithm).toUpperCase()})</span>
          </div>
          <p className="text-xs text-slate-300 leading-relaxed">{algoFormulaMeta.batchDesc}</p>

          <div className="space-y-2.5 text-xs">
            <div>
              <div className="text-[11px] text-slate-400 mb-1">1. Linear Hypothesis &amp; Cost Function</div>
              <MathFormula display latex={`\\hat{y}^{(i)} = \\mathbf{w}^\\top \\mathbf{x}^{(i)} + b, \\qquad ${algoFormulaMeta.costLatex}`} />
            </div>
            <div>
              <div className="text-[11px] text-slate-400 mb-1">2. Exact Partial Derivatives (Gradients)</div>
              <MathFormula display latex={`${algoFormulaMeta.gradWLatex}, \\qquad ${algoFormulaMeta.gradBLatex}`} />
            </div>
            <div>
              <div className="text-[11px] text-slate-400 mb-1">3. Gradient Descent Parameter Update Rule</div>
              <MathFormula
                display
                latex={`w_j := w_j - \\eta \\frac{\\partial J}{\\partial w_j}, \\qquad b := b - \\eta \\frac{\\partial J}{\\partial b}`}
              />
            </div>
          </div>
        </div>

        {/* LIVE STEP-BY-STEP NUMERICAL TRACE FOR CURRENT EPOCH */}
        <div className="lg:col-span-6 p-5 rounded-xl bg-[#08080A] border border-[#C8A046]/30 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-[#E2C068]">
              <Gauge className="w-4 h-4" />
              <span>LIVE NUMERICAL CALCULATION — EPOCH {activeSnap.epoch}</span>
            </div>
            <span className="text-[11px] font-mono text-slate-400">{activeSnap.sampleTrace.batchLabel}</span>
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-xs font-mono tabular-nums">
            <div className="p-2.5 rounded-lg bg-[#121216] border border-white/10">
              <div className="text-[10px] font-sans text-slate-400">Sample Input x[{primaryFeatureName}]</div>
              <div className="text-sky-300 font-semibold mt-0.5">{fmtNum(activeSnap.sampleTrace.sampleFeatureVal, 4)}</div>
            </div>
            <div className="p-2.5 rounded-lg bg-[#121216] border border-white/10">
              <div className="text-[10px] font-sans text-slate-400">Actual Target y</div>
              <div className="text-emerald-300 font-semibold mt-0.5">{fmtNum(activeSnap.sampleTrace.sampleTargetVal, 4)}</div>
            </div>
            <div className="p-2.5 rounded-lg bg-[#121216] border border-white/10">
              <div className="text-[10px] font-sans text-slate-400">Prediction Before Update ŷ</div>
              <div className="text-white font-semibold mt-0.5">{fmtNum(activeSnap.sampleTrace.predBefore, 4)}</div>
            </div>
            <div className="p-2.5 rounded-lg bg-[#121216] border border-white/10">
              <div className="text-[10px] font-sans text-slate-400">Residual Error (ŷ − y)</div>
              <div className="text-[#F2542D] font-semibold mt-0.5">{fmtNum(activeSnap.sampleTrace.errorBefore, 4)}</div>
            </div>
          </div>

          <div className="p-3.5 rounded-lg bg-[#121216] border border-white/10 space-y-2 text-xs font-mono tabular-nums">
            <div className="font-sans text-[11px] font-semibold text-sky-300">
              Exact Arithmetic Substitution (w[{primaryFeatureName}] &amp; bias b):
            </div>
            <div className="text-slate-200">
              ∂J/∂w = <span className="text-purple-300">{fmtNum(activeSnap.sampleTrace.gradPrimary, 4)}</span> · ∂J/∂b ={' '}
              <span className="text-purple-300">{fmtNum(activeSnap.sampleTrace.gradBias, 4)}</span>
            </div>
            <div className="text-slate-200">
              w_new = {fmtNum(activeSnap.sampleTrace.weightPrimaryBefore, 4)} − ({learningRate} × {fmtNum(activeSnap.sampleTrace.gradPrimary, 4)}) ={' '}
              <strong className="text-emerald-300">{fmtNum(activeSnap.sampleTrace.weightPrimaryAfter, 4)}</strong>
            </div>
            <div className="text-slate-200">
              b_new = {fmtNum(activeSnap.sampleTrace.biasBefore, 4)} − ({learningRate} × {fmtNum(activeSnap.sampleTrace.gradBias, 4)}) ={' '}
              <strong className="text-[#E2C068]">{fmtNum(activeSnap.sampleTrace.biasAfter, 4)}</strong>
            </div>
          </div>

          <div className="p-3 rounded-lg bg-[#121216] border border-white/10 text-xs flex flex-wrap justify-between gap-2">
            <span className="text-slate-300">
              Train MSE: <strong className="font-mono text-sky-300">{fmtNum(activeSnap.trainMse, 3)}</strong>
            </span>
            <span className="text-slate-300">
              Test MSE: <strong className="font-mono text-[#F2542D]">{fmtNum(activeSnap.testMse, 3)}</strong>
            </span>
            <span className="text-slate-300">
              Test R²: <strong className="font-mono text-emerald-300">{fmtNum(activeSnap.testR2, 4)}</strong>
            </span>
          </div>
        </div>
      </div>

      {/* SECTION 3: BGD vs SGD vs MBGD EXPLANATION + COMPARISON DASHBOARD */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="p-4 rounded-xl bg-[#08080A] border border-sky-500/30 space-y-1.5">
          <div className="font-display text-sm font-bold text-sky-300">Batch Gradient Descent (BGD)</div>
          <p className="text-xs text-slate-300 leading-relaxed">
            Averages gradients over all <span className="font-mono text-white">{validation.nTrain}</span> training rows before each step. Produces smooth, deterministic descent but makes only 1 update per epoch and slows down on huge datasets.
          </p>
        </div>
        <div className="p-4 rounded-xl bg-[#08080A] border border-[#F2542D]/35 space-y-1.5">
          <div className="font-display text-sm font-bold text-[#F2542D]">Stochastic Gradient Descent (SGD)</div>
          <p className="text-xs text-slate-300 leading-relaxed">
            Updates parameters after every single shuffled row (<span className="font-mono text-white">{validation.nTrain}</span> updates/epoch). Converges rapidly early on, with characteristic noisy zig-zagging near the minimum.
          </p>
        </div>
        <div className="p-4 rounded-xl bg-[#08080A] border border-emerald-500/30 space-y-1.5">
          <div className="font-display text-sm font-bold text-emerald-300">Mini-Batch Gradient Descent (MBGD)</div>
          <p className="text-xs text-slate-300 leading-relaxed">
            Updates parameters every <span className="font-mono text-white">{clampedBatchSize}</span> shuffled samples (<span className="font-mono text-white">{Math.ceil(validation.nTrain / clampedBatchSize)}</span> updates/epoch). Combines vectorized efficiency with low-variance, fast convergence.
          </p>
        </div>
      </div>

      {/* OPTIMIZER COMPARISON DASHBOARD TABLE */}
      <div className="p-5 rounded-xl bg-[#08080A] border border-white/10 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-400">
              <ShieldCheck className="w-4 h-4" />
              <span>FAIR OPTIMIZER COMPARISON DASHBOARD (IDENTICAL SPLIT &amp; HYPERPARAMETERS)</span>
            </div>
            <p className="text-xs text-slate-400 mt-0.5">
              All three optimizers trained strictly on the same {validation.nTrain} Train rows (η={learningRate}, {epochs} epochs) and evaluated on the {validation.nTest} Held-Out Test rows.
            </p>
          </div>
          <div className="text-xs font-mono text-slate-300">
            Active Optimizer: <strong className="text-[#E2C068]">{algorithm.toUpperCase()}</strong>
          </div>
        </div>

        <div className="overflow-x-auto rounded-xl border border-white/10 bg-[#121216]">
          <table className="w-full text-left text-xs font-mono tabular-nums">
            <thead>
              <tr className="border-b border-white/10 text-sky-300">
                <th className="px-4 py-3 font-sans">Algorithm</th>
                <th className="px-4 py-3">Updates</th>
                <th className="px-4 py-3">Train MSE</th>
                <th className="px-4 py-3">Test MSE</th>
                <th className="px-4 py-3">Test RMSE</th>
                <th className="px-4 py-3">Test R²</th>
                <th className="px-4 py-3">Time</th>
                <th className="px-4 py-3 font-sans">Convergence Behavior</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5 text-slate-200">
              {optimizerSuite.map((row) => {
                const fin = row.result.finalSnapshot;
                const isSelected = row.algorithm === algorithm;
                return (
                  <tr
                    key={row.algorithm}
                    onClick={() => setAlgorithm(row.algorithm)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-[#F2542D]/10' : 'hover:bg-white/5'
                    }`}
                  >
                    <td className="px-4 py-3 font-sans font-semibold text-white">
                      <span className="inline-flex items-center gap-2">
                        <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: row.color }} />
                        <span>{row.algorithmName}</span>
                      </span>
                    </td>
                    <td className="px-4 py-3">{row.result.totalUpdates.toLocaleString()}</td>
                    <td className="px-4 py-3 text-sky-300">{fmtNum(fin.trainMse, 3)}</td>
                    <td className="px-4 py-3 text-[#F2542D]">{fmtNum(fin.testMse, 3)}</td>
                    <td className="px-4 py-3">{fmtNum(fin.testRmse, 3)}</td>
                    <td className="px-4 py-3 text-emerald-300 font-semibold">{fmtNum(fin.testR2, 4)}</td>
                    <td className="px-4 py-3">{row.result.wallTimeMs.toFixed(2)} ms</td>
                    <td className="px-4 py-3 font-sans text-xs">
                      <span
                        className={
                          row.result.stabilityStatus === 'diverged'
                            ? 'text-rose-300 font-semibold'
                            : row.result.stabilityStatus === 'slow'
                            ? 'text-amber-300'
                            : 'text-emerald-300'
                        }
                      >
                        {row.result.stabilityStatus.toUpperCase()} — {row.result.stabilityMessage}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* SECTION 4: EPOCH-BY-EPOCH ITERATION TELEMETRY TABLE */}
      <div className="p-5 rounded-xl bg-[#08080A] border border-white/10 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div className="inline-flex items-center gap-2 text-xs font-semibold text-slate-200">
            <Layers className="w-4 h-4 text-[#F2542D]" />
            <span>EPOCH-BY-EPOCH ITERATION TELEMETRY (CLICK ANY ROW TO INSPECT)</span>
          </div>
          <button
            type="button"
            onClick={() => setShowCalcTable((v) => !v)}
            className="px-3 py-1 rounded bg-[#121216] border border-white/10 text-xs text-slate-300 hover:text-white cursor-pointer"
          >
            {showCalcTable ? 'Hide Table' : 'Show Table'}
          </button>
        </div>

        {showCalcTable && (
          <div className="max-h-64 overflow-y-auto rounded-lg border border-white/10 bg-[#121216]">
            <table className="w-full text-left text-xs font-mono tabular-nums">
              <thead className="sticky top-0 bg-[#0A162E] text-sky-300 border-b border-white/10">
                <tr>
                  <th className="px-3 py-2">Epoch</th>
                  <th className="px-3 py-2">Updates</th>
                  <th className="px-3 py-2">w[{primaryFeatureName.slice(0, 12)}]</th>
                  <th className="px-3 py-2">Bias b</th>
                  <th className="px-3 py-2">||∇J||</th>
                  <th className="px-3 py-2">Train J</th>
                  <th className="px-3 py-2">Test RMSE</th>
                  <th className="px-3 py-2">Test R²</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5 text-slate-200">
                {gdResult.history.map((h) => {
                  const isCurrent = h.epoch === activeSnap.epoch;
                  return (
                    <tr
                      key={h.epoch}
                      onClick={() => {
                        setPlaybackState('paused');
                        setCurrentEpoch(h.epoch);
                      }}
                      className={`cursor-pointer ${
                        isCurrent ? 'bg-[#F2542D]/20 text-white font-semibold' : 'hover:bg-white/5'
                      }`}
                    >
                      <td className="px-3 py-1.5">{h.epoch}</td>
                      <td className="px-3 py-1.5">{h.updatesCumulative}</td>
                      <td className="px-3 py-1.5 text-sky-300">{fmtNum(h.weights[safePrimaryIdx] ?? 0, 4)}</td>
                      <td className="px-3 py-1.5 text-[#E2C068]">{fmtNum(h.bias, 4)}</td>
                      <td className="px-3 py-1.5 text-purple-300">{fmtNum(h.gradNorm, 3)}</td>
                      <td className="px-3 py-1.5">{fmtNum(h.trainCost, 3)}</td>
                      <td className="px-3 py-1.5 text-[#F2542D]">{fmtNum(h.testRmse, 3)}</td>
                      <td className="px-3 py-1.5 text-emerald-300">{fmtNum(h.testR2, 4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
