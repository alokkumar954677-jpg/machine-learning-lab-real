import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Database,
  FileSpreadsheet,
  GitCompare,
  LayoutDashboard,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  TrendingUp,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { CompleteMathWalkthrough } from '../components/CompleteMathWalkthrough';
import { EdaVisualGrid } from '../components/EdaVisualGrid';
import { InteractiveChartFrame } from '../components/InteractiveChartFrame';
import { DatasetSession } from '../hooks/useDatasetSession';
import { AppRoute } from '../types';
import {
  buildRegressionTrainingRun,
  buildResidualHistogram,
  evaluateTrainAndTestModels,
  runClassificationTrainingHistory,
} from '../utils/dashboardModelEngine';
import {
  estimateRecommendedMaxLr,
  GDAlgorithmId,
  predictLinearVector,
  validateGradientDescentInputs,
} from '../utils/gradientDescentEngine';
import { runKMeans } from '../utils/mlAlgorithms';

interface FinalDashboardPageProps {
  session: DatasetSession;
  onNavigate: (route: AppRoute, targetId?: string) => void;
}

type SpeedMode = 'slow' | 'normal' | 'fast';
type PlaybackState = 'idle' | 'playing' | 'paused';

const SPEED_MS: Record<SpeedMode, number> = {
  slow: 700,
  normal: 240,
  fast: 70,
};

const CLUSTER_COLORS = ['#38bdf8', '#F2542D', '#10b981', '#E2C068', '#a855f7'];

function fmt(v: number, dec = 3): string {
  if (!Number.isFinite(v)) return '—';
  if (Math.abs(v) >= 10000 || (Math.abs(v) > 0 && Math.abs(v) < 0.0001)) {
    return v.toExponential(2);
  }
  return v.toFixed(dec);
}

export function FinalDashboardPage({ session, onNavigate }: FinalDashboardPageProps) {
  const {
    dataset,
    excludedCols,
    qualityAudit,
    targetCol,
    selectedFeatureCols,
    cleanOpts,
    rawProfiles,
    dupCount,
    outlierSummary,
    engineeredSpecs,
    splitResult,
    canStratify,
    encodingMethod,
    scalingMethod,
    effectiveTask,
    trainedResults,
    evalModel,
    evalModelDiagnostics,
    activeEvalModelIdx,
    setActiveEvalModelIdx,
    setStepIdx,
    matrices,
    randomState,
    polyDegree,
    kmeansK,
    selectedRegAlgos,
    selectedClsAlgos,
  } = session;

  // Interactive Model Training Animation State
  const [gdAlgorithm, setGdAlgorithm] = useState<GDAlgorithmId>('bgd');
  const [learningRate, setLearningRate] = useState<number>(0.1);
  const [epochs, setEpochs] = useState<number>(45);
  const [batchSize, setBatchSize] = useState<number>(8);
  const [primaryFeatureIdx, setPrimaryFeatureIdx] = useState<number>(0);
  const [secondaryFeatureIdx, setSecondaryFeatureIdx] = useState<number>(1);
  const [currentEpoch, setCurrentEpoch] = useState<number>(0);
  const [playbackState, setPlaybackState] = useState<PlaybackState>('idle');
  const [speedMode, setSpeedMode] = useState<SpeedMode>('normal');
  const [showEdaSection, setShowEdaSection] = useState<boolean>(false);

  // Interactive Chart Hover States
  const [hoverActPred, setHoverActPred] = useState<{
    split: string;
    idx: number;
    actual: number;
    pred: number;
    err: number;
  } | null>(null);
  const [hoverRegLine, setHoverRegLine] = useState<{
    split: string;
    idx: number;
    x: number;
    y: number;
    yHat: number;
  } | null>(null);
  const [hoverLossEp, setHoverLossEp] = useState<number | null>(null);
  const [hoverResidPt, setHoverResidPt] = useState<{
    split: string;
    idx: number;
    pred: number;
    resid: number;
  } | null>(null);
  const [hoverHistIdx, setHoverHistIdx] = useState<number | null>(null);
  const [hoverRocIdx, setHoverRocIdx] = useState<number | null>(null);
  const [hoverPrIdx, setHoverPrIdx] = useState<number | null>(null);
  const [hoverFeatIdx, setHoverFeatIdx] = useState<number | null>(null);
  const [hoverLcIdx, setHoverLcIdx] = useState<number | null>(null);
  const [hoverModelIdx, setHoverModelIdx] = useState<number | null>(null);
  const [hoverBoundaryPt, setHoverBoundaryPt] = useState<{
    split: string;
    idx: number;
    x1: number;
    x2: number;
    actual: string;
    probPos: number;
  } | null>(null);

  const safePrimaryIdx = Math.max(
    0,
    Math.min(primaryFeatureIdx, Math.max(0, matrices.featureNames.length - 1)),
  );
  const safeSecondaryIdx = Math.max(
    0,
    Math.min(
      secondaryFeatureIdx === safePrimaryIdx && matrices.featureNames.length > 1
        ? (safePrimaryIdx + 1) % matrices.featureNames.length
        : secondaryFeatureIdx,
      Math.max(0, matrices.featureNames.length - 1),
    ),
  );
  const primaryFeatureName = matrices.featureNames[safePrimaryIdx] ?? 'x₁';
  const secondaryFeatureName = matrices.featureNames[safeSecondaryIdx] ?? primaryFeatureName;

  const yTrainNum = useMemo(
    () => (targetCol ? splitResult.trainRows.map((r) => Number(r[targetCol]) || 0) : []),
    [splitResult.trainRows, targetCol],
  );
  const yTestNum = useMemo(
    () => (targetCol ? splitResult.testRows.map((r) => Number(r[targetCol]) || 0) : []),
    [splitResult.testRows, targetCol],
  );
  const yTrainCls = useMemo(
    () => (targetCol ? splitResult.trainRows.map((r) => String(r[targetCol] ?? '')) : []),
    [splitResult.trainRows, targetCol],
  );
  const yTestCls = useMemo(
    () => (targetCol ? splitResult.testRows.map((r) => String(r[targetCol] ?? '')) : []),
    [splitResult.testRows, targetCol],
  );

  const totalMissing = useMemo(
    () => rawProfiles.reduce((sum, p) => sum + p.missingCount, 0),
    [rawProfiles],
  );

  const recMaxLr = useMemo(
    () => estimateRecommendedMaxLr(matrices.XTrain),
    [matrices.XTrain],
  );

  const effectiveLr = useMemo(() => {
    if (effectiveTask === 'regression') {
      return Math.min(learningRate, Math.max(1e-5, recMaxLr * 0.9));
    }
    return learningRate;
  }, [effectiveTask, learningRate, recMaxLr]);

  const regValidation = useMemo(
    () =>
      validateGradientDescentInputs({
        task: effectiveTask,
        targetCol,
        selectedFeatureCols,
        featureNames: matrices.featureNames,
        XTrain: matrices.XTrain,
        XTest: matrices.XTest,
        yTrainRaw: targetCol ? splitResult.trainRows.map((r) => r[targetCol]) : [],
        yTestRaw: targetCol ? splitResult.testRows.map((r) => r[targetCol]) : [],
        scalingMethod,
      }),
    [
      effectiveTask,
      targetCol,
      selectedFeatureCols,
      matrices.featureNames,
      matrices.XTrain,
      matrices.XTest,
      splitResult.trainRows,
      splitResult.testRows,
      scalingMethod,
    ],
  );

  const clampedBatchSize = Math.max(2, Math.min(Math.max(2, matrices.XTrain.length), batchSize));

  // Real Regression History (BGD / SGD / MBGD)
  const regRun = useMemo(() => {
    if (effectiveTask !== 'regression' || !regValidation.valid) return null;
    return buildRegressionTrainingRun(
      matrices.XTrain,
      yTrainNum,
      matrices.XTest,
      yTestNum,
      matrices.featureNames,
      {
        algorithm: gdAlgorithm,
        learningRate: effectiveLr,
        epochs,
        batchSize: clampedBatchSize,
        primaryFeatureIdx: safePrimaryIdx,
        seed: randomState,
      },
    );
  }, [
    effectiveTask,
    regValidation.valid,
    matrices.XTrain,
    matrices.XTest,
    matrices.featureNames,
    yTrainNum,
    yTestNum,
    gdAlgorithm,
    effectiveLr,
    epochs,
    clampedBatchSize,
    safePrimaryIdx,
    randomState,
  ]);

  const clsEffectiveLr = Math.max(0.01, Math.min(1.5, learningRate * 2));

  // Real Classification History (Logistic Regression BGD / SGD / MBGD)
  const clsRun = useMemo(() => {
    if (
      effectiveTask !== 'classification' ||
      !targetCol ||
      matrices.XTrain.length < 3 ||
      matrices.featureNames.length === 0
    ) {
      return null;
    }
    return runClassificationTrainingHistory(
      matrices.XTrain,
      yTrainCls,
      matrices.XTest,
      yTestCls,
      matrices.featureNames,
      {
        algorithm: gdAlgorithm,
        learningRate: clsEffectiveLr,
        epochs,
        batchSize: clampedBatchSize,
        primaryFeatureIdx: safePrimaryIdx,
        seed: randomState,
      },
    );
  }, [
    effectiveTask,
    targetCol,
    matrices.XTrain,
    matrices.XTest,
    matrices.featureNames,
    yTrainCls,
    yTestCls,
    gdAlgorithm,
    clsEffectiveLr,
    epochs,
    clampedBatchSize,
    safePrimaryIdx,
    randomState,
  ]);

  // Real Clustering History (K-Means)
  const clustRun = useMemo(() => {
    if (effectiveTask !== 'clustering' || matrices.XTrain.length < 3 || matrices.featureNames.length === 0) {
      return null;
    }
    return runKMeans(matrices.XTrain, kmeansK, 20);
  }, [effectiveTask, matrices.XTrain, matrices.featureNames.length, kmeansK]);

  // Separate Train & Test Metrics across Leaderboard models
  const trainTestLeaderboard = useMemo(() => {
    const names =
      effectiveTask === 'regression'
        ? selectedRegAlgos
        : effectiveTask === 'classification'
        ? selectedClsAlgos
        : [];
    return evaluateTrainAndTestModels({
      task: effectiveTask,
      XTrain: matrices.XTrain,
      XTest: matrices.XTest,
      yTrainNum,
      yTestNum,
      yTrainCls,
      yTestCls,
      featureNames: matrices.featureNames,
      modelNames: names,
      polyDegree,
    });
  }, [
    effectiveTask,
    selectedRegAlgos,
    selectedClsAlgos,
    matrices.XTrain,
    matrices.XTest,
    matrices.featureNames,
    yTrainNum,
    yTestNum,
    yTrainCls,
    yTestCls,
    polyDegree,
  ]);

  const maxEpochIdx = useMemo(() => {
    if (effectiveTask === 'regression' && regRun) return Math.max(0, regRun.history.length - 1);
    if (effectiveTask === 'classification' && clsRun) return Math.max(0, clsRun.history.length - 1);
    if (effectiveTask === 'clustering' && clustRun) return Math.max(0, clustRun.history.length - 1);
    return 0;
  }, [effectiveTask, regRun, clsRun, clustRun]);

  // Default to final trained epoch whenever dataset / task / hyperparameters change
  useEffect(() => {
    setCurrentEpoch(maxEpochIdx);
    setPlaybackState('idle');
  }, [
    dataset.fileName,
    targetCol,
    selectedFeatureCols.join(','),
    effectiveTask,
    gdAlgorithm,
    effectiveLr,
    epochs,
    clampedBatchSize,
    maxEpochIdx,
  ]);

  // Playback timer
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

  const bestModelSummary = useMemo(() => {
    if (trainedResults.length === 0) {
      return { name: 'Select X & y to train', metricLabel: 'Model Status', value: '—' };
    }
    if (effectiveTask === 'regression') {
      const sorted = [...trainedResults].sort(
        (a, b) => (b.regMetrics?.r2 ?? -Infinity) - (a.regMetrics?.r2 ?? -Infinity),
      );
      const top = sorted[0];
      return {
        name: top.name,
        metricLabel: 'Best Test R²',
        value: top.regMetrics ? top.regMetrics.r2.toFixed(4) : '—',
      };
    }
    if (effectiveTask === 'classification') {
      const sorted = [...trainedResults].sort(
        (a, b) => (b.clsMetrics?.accuracy ?? -Infinity) - (a.clsMetrics?.accuracy ?? -Infinity),
      );
      const top = sorted[0];
      return {
        name: top.name,
        metricLabel: 'Best Test Accuracy',
        value: top.clsMetrics ? `${(top.clsMetrics.accuracy * 100).toFixed(1)}%` : '—',
      };
    }
    const top = trainedResults[0];
    return {
      name: top.name,
      metricLabel: 'Silhouette Score',
      value: top.clustMetrics ? top.clustMetrics.silhouette.toFixed(4) : '—',
    };
  }, [trainedResults, effectiveTask]);

  const activeEpoch = Math.min(currentEpoch, maxEpochIdx);
  const regSnap = regRun ? regRun.history[Math.min(activeEpoch, regRun.history.length - 1)] : null;
  const regPrevSnap =
    regRun && activeEpoch > 0 ? regRun.history[Math.min(activeEpoch - 1, regRun.history.length - 1)] : null;
  const clsSnap = clsRun ? clsRun.history[Math.min(activeEpoch, clsRun.history.length - 1)] : null;
  const clsPrevSnap =
    clsRun && activeEpoch > 0 ? clsRun.history[Math.min(activeEpoch - 1, clsRun.history.length - 1)] : null;
  const clustSnap = clustRun
    ? clustRun.history[Math.min(activeEpoch, clustRun.history.length - 1)]
    : null;

  const handlePlay = () => {
    if (maxEpochIdx <= 0) return;
    if (activeEpoch >= maxEpochIdx) setCurrentEpoch(0);
    setPlaybackState('playing');
  };
  const handlePause = () => {
    if (playbackState === 'playing') setPlaybackState('paused');
  };
  const handleResume = () => {
    if (activeEpoch >= maxEpochIdx) setCurrentEpoch(0);
    setPlaybackState('playing');
  };
  const handleReset = () => {
    setPlaybackState('idle');
    setCurrentEpoch(0);
  };
  const handleStepBack = () => {
    setPlaybackState('paused');
    setCurrentEpoch((e) => Math.max(0, e - 1));
  };
  const handleStepForward = () => {
    setPlaybackState('paused');
    setCurrentEpoch((e) => Math.min(maxEpochIdx, e + 1));
  };

  // Standardized Play/Pause/Resume/Reset/Slow-Normal-Fast/Step controls embedded into EVERY playable chart
  const renderChartPlaybackBar = () => (
    <div className="flex flex-wrap items-center gap-1.5">
      {playbackState === 'playing' ? (
        <button
          type="button"
          onClick={handlePause}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-400 text-[#08080A] text-sm font-bold cursor-pointer"
        >
          <Pause className="w-3.5 h-3.5" />
          <span>Pause</span>
        </button>
      ) : playbackState === 'paused' ? (
        <button
          type="button"
          onClick={handleResume}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-400 text-[#08080A] text-sm font-bold cursor-pointer"
        >
          <Play className="w-3.5 h-3.5" />
          <span>Resume</span>
        </button>
      ) : (
        <button
          type="button"
          onClick={handlePlay}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white text-sm font-bold cursor-pointer"
        >
          <Play className="w-3.5 h-3.5" />
          <span>Play</span>
        </button>
      )}
      <button
        type="button"
        onClick={handleStepBack}
        disabled={activeEpoch === 0}
        title="Step Backward"
        aria-label="Step Backward"
        className="p-2 rounded-lg bg-[#121216] border border-white/15 text-slate-200 hover:text-white disabled:opacity-40 cursor-pointer"
      >
        <ChevronLeft className="w-4 h-4" />
      </button>
      <button
        type="button"
        onClick={handleStepForward}
        disabled={activeEpoch >= maxEpochIdx}
        title="Step Forward"
        aria-label="Step Forward"
        className="p-2 rounded-lg bg-[#121216] border border-white/15 text-slate-200 hover:text-white disabled:opacity-40 cursor-pointer"
      >
        <ChevronRight className="w-4 h-4" />
      </button>
      <button
        type="button"
        onClick={handleReset}
        title="Reset to Epoch 0 (Before Training)"
        className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#121216] border border-white/15 text-slate-200 hover:text-white text-sm cursor-pointer"
      >
        <RotateCcw className="w-3.5 h-3.5" />
        <span>Reset</span>
      </button>
      <div className="inline-flex rounded-lg overflow-hidden border border-white/15 bg-[#121216]">
        {(['slow', 'normal', 'fast'] as const).map((sp) => (
          <button
            key={sp}
            type="button"
            onClick={() => setSpeedMode(sp)}
            className={`px-2.5 py-1.5 text-sm capitalize cursor-pointer ${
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
  );

  // Live Regression predictions & residuals at activeEpoch
  const regTrainPreds = useMemo(() => {
    if (!regSnap) return [];
    return predictLinearVector(matrices.XTrain, regSnap.weights, regSnap.bias);
  }, [regSnap, matrices.XTrain]);

  const regTestPreds = useMemo(() => {
    if (!regSnap) return [];
    return predictLinearVector(matrices.XTest, regSnap.weights, regSnap.bias);
  }, [regSnap, matrices.XTest]);

  const regResidualsTrain = useMemo(
    () => yTrainNum.map((y, i) => y - (regTrainPreds[i] ?? 0)),
    [yTrainNum, regTrainPreds],
  );
  const regResidualsTest = useMemo(
    () => yTestNum.map((y, i) => y - (regTestPreds[i] ?? 0)),
    [yTestNum, regTestPreds],
  );

  const regErrorHistogram = useMemo(
    () => buildResidualHistogram([...regResidualsTrain, ...regResidualsTest], 7),
    [regResidualsTrain, regResidualsTest],
  );

  const hasTrainableData = matrices.XTrain.length >= 3 && matrices.featureNames.length > 0;

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 sm:py-10 space-y-8">
      {/* HEADER */}
      <header className="p-6 sm:p-8 rounded-2xl bg-gradient-to-br from-[#0A162E] via-[#0B1528] to-[#080C16] border border-[#C8A046]/40 shadow-xl space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-5">
          <div className="space-y-2">
            <div className="inline-flex items-center gap-2 text-sm md:text-base font-semibold text-[#E2C068]">
              <LayoutDashboard className="w-5 h-5" />
              <span>ALS AI · ALOK ML LAB — FINAL ML DASHBOARD</span>
            </div>
            <h1 className="font-display text-[26px] md:text-[32px] font-bold text-white leading-tight">
              {dataset.fileName} — Interactive ML Report
            </h1>
            <p className="text-base md:text-[18px] text-slate-200 leading-relaxed">
              Features (X): <span className="font-mono text-sky-300">{selectedFeatureCols.join(', ') || 'None selected'}</span> · Target (y):{' '}
              <span className="font-mono text-emerald-300">{targetCol ?? 'None (Unsupervised)'}</span> · Task:{' '}
              <strong className="text-[#E2C068] uppercase">{effectiveTask}</strong>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => {
                setStepIdx(5);
                onNavigate('dataset-lab');
              }}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[#080E1C] hover:bg-white/10 border border-white/20 text-sm md:text-base font-semibold text-white cursor-pointer"
            >
              <Database className="w-4 h-4 text-[#F2542D]" />
              <span>Edit X / y in Dataset Lab</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setStepIdx(8);
                onNavigate('dataset-lab');
              }}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[#F2542D] hover:bg-[#e04722] text-white text-sm md:text-base font-semibold cursor-pointer"
            >
              <TrendingUp className="w-4 h-4" />
              <span>Open GD Visual Lab</span>
            </button>
          </div>
        </div>

        {/* TOP KPI SUMMARY CARDS */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4 pt-2">
          <div className="p-4 rounded-xl bg-[#070C17] border border-white/10 space-y-1">
            <div className="flex items-center justify-between text-sm text-slate-300">
              <span>Train / Test Split</span>
              <FileSpreadsheet className="w-4 h-4 text-sky-400" />
            </div>
            <div className="text-xl md:text-2xl font-mono tabular-nums font-bold text-white">
              {splitResult.trainRows.length} / {splitResult.testRows.length}
            </div>
            <div className="text-sm text-slate-300">
              X={selectedFeatureCols.length} ({excludedCols.length} excl.)
            </div>
          </div>

          <div className="p-4 rounded-xl bg-[#070C17] border border-white/10 space-y-1">
            <div className="text-sm text-slate-300">Missing Values</div>
            <div className={`text-xl md:text-2xl font-mono tabular-nums font-bold ${totalMissing > 0 ? 'text-amber-300' : 'text-emerald-300'}`}>
              {totalMissing} cells
            </div>
            <div className="text-sm text-slate-300">
              {cleanOpts.numericImputation} / {cleanOpts.categoricalImputation}
            </div>
          </div>

          <div className="p-4 rounded-xl bg-[#070C17] border border-white/10 space-y-1">
            <div className="text-sm text-slate-300">Duplicate Rows</div>
            <div className={`text-xl md:text-2xl font-mono tabular-nums font-bold ${dupCount > 0 ? 'text-amber-300' : 'text-emerald-300'}`}>
              {dupCount} found
            </div>
            <div className="text-sm text-slate-300">
              {cleanOpts.dropDuplicates ? 'Removed cleanly' : 'Kept as-is'}
            </div>
          </div>

          <div className="p-4 rounded-xl bg-[#070C17] border border-white/10 space-y-1">
            <div className="text-sm text-slate-300">Outlier Audit</div>
            <div className={`text-xl md:text-2xl font-mono tabular-nums font-bold ${outlierSummary.uniqueFlaggedRows > 0 ? 'text-[#F2542D]' : 'text-emerald-300'}`}>
              {outlierSummary.uniqueFlaggedRows} flagged
            </div>
            <div className="text-sm text-slate-300">
              Strategy: <span className="text-white">{cleanOpts.outlierStrategy}</span>
            </div>
          </div>

          <div className="p-4 rounded-xl bg-[#0A162E] border border-[#C8A046]/60 space-y-1">
            <div className="flex items-center justify-between text-sm text-[#E2C068] font-semibold">
              <span>{bestModelSummary.metricLabel}</span>
              <CheckCircle2 className="w-4 h-4" />
            </div>
            <div className="text-xl md:text-2xl font-mono tabular-nums font-bold text-white">
              {bestModelSummary.value}
            </div>
            <div className="text-sm text-slate-200 truncate">{bestModelSummary.name}</div>
          </div>
        </div>
      </header>

      {/* BLOCKER WHEN DATASET / FEATURES INVALID */}
      {!hasTrainableData && (
        <div className="p-6 rounded-2xl bg-amber-950/35 border border-amber-500/45 space-y-3 text-base md:text-[18px] text-amber-100">
          <div className="flex items-center gap-2 font-bold text-white text-xl">
            <AlertTriangle className="w-5 h-5 text-amber-400" />
            <span>Action Required: Select Input Features (X) &amp; Target (y)</span>
          </div>
          <p>
            Select at least one non-empty feature column (X) and at least 3 training rows in Dataset Lab Stage 6 to generate interactive graphs and complete mathematical derivations.
          </p>
          <button
            type="button"
            onClick={() => {
              setStepIdx(5);
              onNavigate('dataset-lab');
            }}
            className="px-5 py-2.5 rounded-xl bg-[#F2542D] text-white font-semibold cursor-pointer"
          >
            Go to Dataset Lab Stage 6 →
          </button>
        </div>
      )}

      {/* VALIDATION GUARD WHEN TARGET CONTAINS MISSING/INVALID VALUES OR SINGLE CLASS */}
      {hasTrainableData &&
        ((effectiveTask === 'regression' && !regValidation.valid) ||
          (effectiveTask === 'classification' && !clsRun)) && (
          <div className="p-6 rounded-2xl bg-amber-950/35 border border-amber-500/45 space-y-2 text-base md:text-[18px] text-amber-100">
            <div className="flex items-center gap-2 font-bold text-white text-xl">
              <AlertTriangle className="w-5 h-5 text-amber-400" />
              <span>Input Target Validation Notice</span>
            </div>
            {effectiveTask === 'regression' ? (
              <ul className="list-disc pl-5 space-y-1">
                {regValidation.errors.map((err, i) => (
                  <li key={i}>{err}</li>
                ))}
              </ul>
            ) : (
              <p>
                Classification requires at least 2 distinct target class labels in the Training split. Adjust your split ratio or target column in Dataset Lab Stage 6.
              </p>
            )}
          </div>
        )}

      {/* ==================== PART 1: BEFORE TRAINING VS AFTER TRAINING ==================== */}
      {hasTrainableData && (effectiveTask === 'regression' ? regRun && regSnap : effectiveTask === 'classification' ? clsRun && clsSnap : clustSnap) && (
        <section className="p-6 sm:p-7 rounded-2xl bg-[#091122] border border-[#C8A046]/35 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 pb-4">
            <div className="space-y-1">
              <div className="inline-flex items-center gap-2 text-sm font-semibold text-[#E2C068]">
                <GitCompare className="w-4 h-4" />
                <span>PART 1 · MODEL COMPARISON</span>
              </div>
              <h2 className="font-display text-[22px] md:text-[24px] font-bold text-white">
                Before Training vs After Training
              </h2>
              <p className="text-base md:text-[18px] text-slate-200">
                Inspect exact initial parameters &amp; predictions at Epoch 0 compared side-by-side against the trained model, or scrub continuously with the toggle/slider.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setPlaybackState('paused');
                  setCurrentEpoch(0);
                }}
                className={`px-4 py-2 rounded-xl text-sm md:text-base font-semibold border cursor-pointer ${
                  activeEpoch === 0
                    ? 'bg-amber-400 text-[#08080A] border-amber-400'
                    : 'bg-[#070C17] border-white/20 text-slate-200 hover:border-white/40'
                }`}
              >
                Before Training (Ep 0)
              </button>
              <button
                type="button"
                onClick={() => {
                  setPlaybackState('paused');
                  setCurrentEpoch(maxEpochIdx);
                }}
                className={`px-4 py-2 rounded-xl text-sm md:text-base font-semibold border cursor-pointer ${
                  activeEpoch === maxEpochIdx
                    ? 'bg-emerald-400 text-[#08080A] border-emerald-400'
                    : 'bg-[#070C17] border-white/20 text-slate-200 hover:border-white/40'
                }`}
              >
                After Training (Ep {maxEpochIdx})
              </button>
            </div>
          </div>

          {/* Interactive Before <-> After Slider */}
          <div className="p-4 rounded-xl bg-[#070C17] border border-white/10 flex flex-col sm:flex-row sm:items-center gap-4">
            <span className="text-base font-semibold text-amber-300 shrink-0">Before (Epoch 0)</span>
            <input
              type="range"
              min={0}
              max={maxEpochIdx}
              step={1}
              value={activeEpoch}
              onChange={(e) => {
                setPlaybackState('paused');
                setCurrentEpoch(Number(e.target.value));
              }}
              className="w-full accent-[#C8A046]"
              aria-label="Scrub between Before Training and After Training"
            />
            <span className="text-base font-semibold text-emerald-300 shrink-0">
              After (Epoch {maxEpochIdx}) · Active: <strong className="text-white font-mono">Ep {activeEpoch}</strong>
            </span>
          </div>

          {/* SIDE-BY-SIDE CARDS: REGRESSION */}
          {effectiveTask === 'regression' && regRun && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              {/* BEFORE TRAINING */}
              <div className="p-5 rounded-xl bg-[#070C17] border border-amber-500/40 space-y-3">
                <div className="text-base md:text-[18px] font-bold text-amber-300">
                  BEFORE TRAINING (Epoch 0 · Untrained Baseline)
                </div>
                <div className="space-y-2 text-base md:text-[18px] text-slate-200 font-mono">
                  <div>
                    Weights w⁽⁰⁾: [{regRun.history[0].weights.slice(0, 4).map((w) => fmt(w, 2)).join(', ')}
                    {regRun.history[0].weights.length > 4 ? ', …' : ''}]
                  </div>
                  <div>Bias b⁽⁰⁾: {fmt(regRun.history[0].bias, 3)}</div>
                  <div>
                    Initial Line ({primaryFeatureName}): ŷ = 0.00·x + 0.00
                  </div>
                  <div>
                    Sample Initial Prediction (Row #1): ŷ₁⁽⁰⁾ = 0.000 (Actual y₁ = {fmt(yTrainNum[0] ?? 0, 2)})
                  </div>
                  <div className="pt-1 text-[#F2542D] font-bold">
                    Initial Train Cost J⁽⁰⁾: {fmt(regRun.history[0].trainCost, 3)} · Train RMSE: {fmt(regRun.history[0].trainRmse, 3)}
                  </div>
                  <div className="text-slate-300">
                    Initial Test RMSE: {fmt(regRun.history[0].testRmse, 3)} · Test R²: {fmt(regRun.history[0].testR2, 4)}
                  </div>
                </div>
              </div>

              {/* AFTER TRAINING */}
              <div className="p-5 rounded-xl bg-[#0A162E] border border-emerald-400/50 space-y-3">
                <div className="flex items-center justify-between gap-2 text-base md:text-[18px] font-bold text-emerald-300">
                  <span>AFTER TRAINING (Epoch {regRun.finalSnapshot.epoch} · {gdAlgorithm.toUpperCase()})</span>
                  <ArrowRight className="w-5 h-5 hidden sm:block" />
                </div>
                <div className="space-y-2 text-base md:text-[18px] text-slate-100 font-mono">
                  <div>
                    Weights w⁽ᵀ⁾: [{regRun.finalSnapshot.weights.slice(0, 4).map((w) => fmt(w, 3)).join(', ')}
                    {regRun.finalSnapshot.weights.length > 4 ? ', …' : ''}]
                  </div>
                  <div>Bias b⁽ᵀ⁾: {fmt(regRun.finalSnapshot.bias, 3)}</div>
                  <div>
                    Updated Slope ({primaryFeatureName}): w = {fmt(regRun.finalSnapshot.weights[safePrimaryIdx] ?? 0, 3)}
                  </div>
                  <div>
                    Sample Trained Prediction (Row #1): ŷ₁⁽ᵀ⁾ ={' '}
                    {fmt(predictLinearVector([matrices.XTrain[0]], regRun.finalSnapshot.weights, regRun.finalSnapshot.bias)[0] ?? 0, 2)}{' '}
                    (Actual y₁ = {fmt(yTrainNum[0] ?? 0, 2)})
                  </div>
                  <div className="pt-1 text-sky-300 font-bold">
                    Final Train Cost J⁽ᵀ⁾: {fmt(regRun.finalSnapshot.trainCost, 3)} · Train RMSE: {fmt(regRun.finalSnapshot.trainRmse, 3)}
                  </div>
                  <div className="text-emerald-300 font-bold">
                    Held-Out Test RMSE: {fmt(regRun.finalSnapshot.testRmse, 3)} · Test R²: {fmt(regRun.finalSnapshot.testR2, 4)}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* SIDE-BY-SIDE CARDS: CLASSIFICATION */}
          {effectiveTask === 'classification' && clsRun && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <div className="p-5 rounded-xl bg-[#070C17] border border-amber-500/40 space-y-3">
                <div className="text-base md:text-[18px] font-bold text-amber-300">
                  BEFORE TRAINING (Epoch 0 · Untrained Weights)
                </div>
                <div className="space-y-2 text-base md:text-[18px] text-slate-200 font-mono">
                  <div>Weights w⁽⁰⁾: [{clsRun.history[0].weights.slice(0, 4).map((w) => fmt(w, 2)).join(', ')}] · Bias: 0.00</div>
                  <div>Initial Probability P(y={clsRun.positiveClass}): 50.0% (Logit z = 0)</div>
                  <div>Initial Decision Boundary: Undefined (w = 0)</div>
                  <div className="text-[#F2542D] font-bold">
                    Initial Train Log Loss: {fmt(clsRun.history[0].trainLogLoss, 4)}
                  </div>
                  <div className="text-slate-300">
                    Initial Test Acc: {(clsRun.history[0].testMetrics.accuracy * 100).toFixed(1)}% · ROC-AUC: {fmt(clsRun.history[0].aucRoc, 3)}
                  </div>
                </div>
              </div>

              <div className="p-5 rounded-xl bg-[#0A162E] border border-emerald-400/50 space-y-3">
                <div className="text-base md:text-[18px] font-bold text-emerald-300">
                  AFTER TRAINING (Epoch {clsRun.finalSnapshot.epoch} · {gdAlgorithm.toUpperCase()})
                </div>
                <div className="space-y-2 text-base md:text-[18px] text-slate-100 font-mono">
                  <div>
                    Weights w⁽ᵀ⁾: [{clsRun.finalSnapshot.weights.slice(0, 4).map((w) => fmt(w, 3)).join(', ')}] · Bias: {fmt(clsRun.finalSnapshot.bias, 3)}
                  </div>
                  <div>
                    Sample Prob Row #1: {((clsRun.finalSnapshot.trainProba[0]?.[clsRun.positiveClass] ?? 0) * 100).toFixed(1)}% (Actual: {yTrainCls[0]})
                  </div>
                  <div>
                    Decision Boundary: {fmt(clsRun.finalSnapshot.weights[safePrimaryIdx] ?? 0, 2)}·x₁ + {fmt(clsRun.finalSnapshot.weights[safeSecondaryIdx] ?? 0, 2)}·x₂ + b = 0
                  </div>
                  <div className="text-sky-300 font-bold">
                    Final Train Log Loss: {fmt(clsRun.finalSnapshot.trainLogLoss, 4)} · Train Acc: {(clsRun.finalSnapshot.trainMetrics.accuracy * 100).toFixed(1)}%
                  </div>
                  <div className="text-emerald-300 font-bold">
                    Held-Out Test Acc: {(clsRun.finalSnapshot.testMetrics.accuracy * 100).toFixed(1)}% · F1: {(clsRun.finalSnapshot.testMetrics.f1 * 100).toFixed(1)}% · ROC-AUC: {fmt(clsRun.finalSnapshot.aucRoc, 3)}
                  </div>
                </div>
              </div>
            </div>
          )}
        </section>
      )}

      {/* ==================== PART 4: INTERACTIVE TRAINING ANIMATION CONTROLS ==================== */}
      {hasTrainableData && effectiveTask !== 'clustering' && (
        <section className="p-6 sm:p-7 rounded-2xl bg-[#091122] border border-white/15 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 pb-4">
            <div className="space-y-1">
              <div className="inline-flex items-center gap-2 text-sm font-semibold text-sky-300">
                <Activity className="w-4 h-4" />
                <span>PART 4 · MODEL TRAINING ANIMATION ({gdAlgorithm.toUpperCase()})</span>
              </div>
              <h2 className="font-display text-[22px] md:text-[24px] font-bold text-white">
                Step-by-Step Optimization Controller
              </h2>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {(['bgd', 'sgd', 'mbgd'] as const).map((algo) => (
                <button
                  key={algo}
                  type="button"
                  onClick={() => {
                    setGdAlgorithm(algo);
                    if (effectiveTask === 'regression' && algo === 'sgd' && learningRate > 0.05) {
                      setLearningRate(Number(Math.max(0.01, Math.min(0.05, recMaxLr * 0.25)).toPrecision(2)));
                    }
                  }}
                  className={`px-4 py-2 rounded-xl text-sm md:text-base font-bold border cursor-pointer ${
                    gdAlgorithm === algo
                      ? 'bg-[#F2542D] border-[#F2542D] text-white'
                      : 'bg-[#070C17] border-white/15 text-slate-300 hover:text-white'
                  }`}
                >
                  {algo.toUpperCase()}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="p-4 rounded-xl bg-[#070C17] border border-white/10 space-y-2">
              <div className="flex justify-between text-base">
                <span className="text-slate-300">Learning Rate η</span>
                <span className="font-mono font-bold text-[#E2C068]">
                  {effectiveTask === 'regression' ? fmt(effectiveLr, 3) : fmt(clsEffectiveLr, 3)}
                </span>
              </div>
              {effectiveTask === 'regression' ? (() => {
                const minLr = Math.max(0.001, Number((recMaxLr * 0.02).toPrecision(2)));
                const maxLr = Math.max(minLr + 0.01, Number((recMaxLr * 0.85).toPrecision(2)));
                const stepLr = Math.max(0.001, Number(((maxLr - minLr) / 40).toPrecision(2)));
                return (
                  <input
                    type="range"
                    min={minLr}
                    max={maxLr}
                    step={stepLr}
                    value={Math.min(maxLr, Math.max(minLr, effectiveLr))}
                    onChange={(e) => setLearningRate(Number(e.target.value))}
                    className="w-full accent-[#C8A046]"
                  />
                );
              })() : (
                <input
                  type="range"
                  min={0.01}
                  max={0.75}
                  step={0.01}
                  value={Math.min(0.75, Math.max(0.01, learningRate))}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  className="w-full accent-[#C8A046]"
                />
              )}
            </div>

            <div className="p-4 rounded-xl bg-[#070C17] border border-white/10 space-y-2">
              <div className="flex justify-between text-base">
                <span className="text-slate-300">Epochs</span>
                <span className="font-mono font-bold text-white">{epochs}</span>
              </div>
              <input
                type="range"
                min="10"
                max="120"
                step="5"
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full accent-[#C8A046]"
              />
            </div>

            <div className="p-4 rounded-xl bg-[#070C17] border border-white/10 space-y-2">
              <div className="flex justify-between text-base">
                <span className="text-slate-300">Mini-Batch Size B</span>
                <span className="font-mono font-bold text-emerald-300">
                  {gdAlgorithm === 'bgd' ? matrices.XTrain.length : gdAlgorithm === 'sgd' ? 1 : clampedBatchSize}
                </span>
              </div>
              <input
                type="range"
                min="2"
                max={Math.max(4, Math.min(32, matrices.XTrain.length))}
                step="1"
                disabled={gdAlgorithm !== 'mbgd'}
                value={clampedBatchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full accent-emerald-400 disabled:opacity-40"
              />
            </div>

            <label className="p-4 rounded-xl bg-[#070C17] border border-white/10 space-y-2 block">
              <span className="text-base text-slate-300 block">Primary Feature Axis</span>
              <select
                value={safePrimaryIdx}
                onChange={(e) => setPrimaryFeatureIdx(Number(e.target.value))}
                className="w-full px-3 py-1.5 rounded-lg bg-[#0A162E] border border-white/20 text-base text-white font-mono"
              >
                {matrices.featureNames.map((f, idx) => (
                  <option key={f} value={idx}>{f}</option>
                ))}
              </select>
            </label>
          </div>

          {/* Global Transport Controls + Live Epoch Telemetry */}
          <div className="p-4 rounded-xl bg-[#070C17] border border-white/10 flex flex-wrap items-center justify-between gap-4">
            {renderChartPlaybackBar()}
            <div className="text-base font-mono text-slate-200">
              Epoch <strong className="text-[#E2C068]">{activeEpoch}</strong> / {maxEpochIdx} · Updates:{' '}
              <strong className="text-white">
                {effectiveTask === 'regression' ? regSnap?.updatesCumulative ?? 0 : clsSnap?.updatesCumulative ?? 0}
              </strong>
            </div>
          </div>

          {/* Live Step Parameter & Gradient Cards */}
          {effectiveTask === 'regression' && regSnap && (
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 font-mono">
              <div className="p-3.5 rounded-xl bg-[#070C17] border border-white/10">
                <div className="text-sm font-sans text-slate-400">Weight w[{primaryFeatureName.slice(0, 10)}]</div>
                <div className="text-lg font-bold text-sky-300 mt-0.5">{fmt(regSnap.weights[safePrimaryIdx] ?? 0, 4)}</div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#070C17] border border-white/10">
                <div className="text-sm font-sans text-slate-400">Bias b</div>
                <div className="text-lg font-bold text-[#E2C068] mt-0.5">{fmt(regSnap.bias, 4)}</div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#070C17] border border-white/10">
                <div className="text-sm font-sans text-slate-400">Train Loss J</div>
                <div className="text-lg font-bold text-white mt-0.5">{fmt(regSnap.trainCost, 3)}</div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#070C17] border border-white/10">
                <div className="text-sm font-sans text-slate-400">Δ Loss (vs prev)</div>
                <div className={`text-lg font-bold mt-0.5 ${regPrevSnap && regSnap.trainCost - regPrevSnap.trainCost <= 0 ? 'text-emerald-300' : 'text-amber-300'}`}>
                  {regPrevSnap ? fmt(regSnap.trainCost - regPrevSnap.trainCost, 3) : '—'}
                </div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#070C17] border border-white/10">
                <div className="text-sm font-sans text-slate-400">Gradient ||∇J||</div>
                <div className="text-lg font-bold text-purple-300 mt-0.5">{fmt(regSnap.gradNorm, 3)}</div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#070C17] border border-white/10">
                <div className="text-sm font-sans text-slate-400">Test R² (Held-Out)</div>
                <div className={`text-lg font-bold mt-0.5 ${regSnap.testR2 < 0 ? 'text-[#F2542D]' : 'text-emerald-300'}`}>
                  {fmt(regSnap.testR2, 4)}
                </div>
              </div>
            </div>
          )}

          {effectiveTask === 'regression' && regRun && (
            <div
              className={`px-4 py-2.5 rounded-xl border text-base ${
                regRun.stabilityStatus === 'diverged' || regRun.stabilityStatus === 'oscillating'
                  ? 'bg-amber-950/35 border-amber-500/45 text-amber-200'
                  : 'bg-[#070C17] border-white/10 text-slate-300'
              }`}
            >
              <strong className="text-white uppercase mr-2">{regRun.stabilityStatus}:</strong>
              {regRun.stabilityMessage}
            </div>
          )}

          {effectiveTask === 'classification' && clsSnap && (
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 font-mono">
              <div className="p-3.5 rounded-xl bg-[#070C17] border border-white/10">
                <div className="text-sm font-sans text-slate-400">Weight w[{primaryFeatureName.slice(0, 10)}]</div>
                <div className="text-lg font-bold text-sky-300 mt-0.5">{fmt(clsSnap.weights[safePrimaryIdx] ?? 0, 4)}</div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#070C17] border border-white/10">
                <div className="text-sm font-sans text-slate-400">Bias b</div>
                <div className="text-lg font-bold text-[#E2C068] mt-0.5">{fmt(clsSnap.bias, 4)}</div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#070C17] border border-white/10">
                <div className="text-sm font-sans text-slate-400">Train Log Loss</div>
                <div className="text-lg font-bold text-white mt-0.5">{fmt(clsSnap.trainLogLoss, 4)}</div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#070C17] border border-white/10">
                <div className="text-sm font-sans text-slate-400">Δ Log Loss</div>
                <div className={`text-lg font-bold mt-0.5 ${clsPrevSnap && clsSnap.trainLogLoss - clsPrevSnap.trainLogLoss <= 0 ? 'text-emerald-300' : 'text-amber-300'}`}>
                  {clsPrevSnap ? fmt(clsSnap.trainLogLoss - clsPrevSnap.trainLogLoss, 4) : '—'}
                </div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#070C17] border border-white/10">
                <div className="text-sm font-sans text-slate-400">Gradient ||∇J||</div>
                <div className="text-lg font-bold text-purple-300 mt-0.5">{fmt(clsSnap.gradNorm, 3)}</div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#070C17] border border-white/10">
                <div className="text-sm font-sans text-slate-400">Test Accuracy</div>
                <div className="text-lg font-bold text-emerald-300 mt-0.5">{(clsSnap.testMetrics.accuracy * 100).toFixed(1)}%</div>
              </div>
            </div>
          )}
        </section>
      )}

      {/* ==================== PART 2 & 5: PLAYABLE FINAL GRAPH COLLECTION ==================== */}
      {hasTrainableData && (
        <section className="space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="space-y-1">
              <div className="inline-flex items-center gap-2 text-sm font-semibold text-[#E2C068]">
                <BarChart3 className="w-4 h-4" />
                <span>PARTS 2 &amp; 5 · TASK-AWARE INTERACTIVE GRAPHS</span>
              </div>
              <h2 className="font-display text-[22px] md:text-[24px] font-bold text-white">
                Final Graph Collection ({effectiveTask.toUpperCase()})
              </h2>
            </div>
            {trainedResults.length > 0 && (
              <label className="flex items-center gap-2 text-base text-slate-200">
                <span>Leaderboard Model for Importance / Learning Curve:</span>
                <select
                  value={activeEvalModelIdx}
                  onChange={(e) => setActiveEvalModelIdx(Number(e.target.value))}
                  className="px-3 py-2 rounded-xl bg-[#091122] border border-white/20 text-base text-white"
                >
                  {trainedResults.map((r, i) => (
                    <option key={r.name} value={i}>{r.name}</option>
                  ))}
                </select>
              </label>
            )}
          </div>

          {/* ---------- REGRESSION GRAPHS ---------- */}
          {effectiveTask === 'regression' && regRun && regSnap && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* 1. Actual vs Predicted (Playable) */}
              <InteractiveChartFrame largeTypography
                title={`Actual vs Predicted (${targetCol})`}
                subtitle={`Epoch ${activeEpoch} / ${maxEpochIdx} · Train & Held-Out Test scatter vs ideal y = ŷ`}
                fileNameSlug="final_actual_vs_predicted"
                controls={renderChartPlaybackBar()}
                legend={[
                  { label: 'Train Split', color: '#38bdf8' },
                  { label: 'Held-Out Test Split', color: '#F2542D' },
                  { label: 'Ideal y = ŷ', color: '#10b981' },
                ]}
              >
                {(() => {
                  const all = [...yTrainNum, ...yTestNum, ...regTrainPreds, ...regTestPreds].filter(Number.isFinite);
                  const minV = Math.min(...all);
                  const maxV = Math.max(minV + 1e-3, ...all);
                  const mx = (v: number) => 70 + ((v - minV) / (maxV - minV || 1)) * 475;
                  const my = (v: number) => 240 - ((v - minV) / (maxV - minV || 1)) * 205;
                  return (
                    <div className="space-y-2">
                      <svg viewBox="0 0 580 290" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                        <line x1="70" y1="240" x2="545" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <line x1="70" y1="30" x2="70" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <text x="62" y="38" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">{fmt(maxV, 1)}</text>
                        <text x="62" y="242" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">{fmt(minV, 1)}</text>
                        <line x1={mx(minV)} y1={my(minV)} x2={mx(maxV)} y2={my(maxV)} stroke="#10b981" strokeWidth="2" strokeDasharray="6 4" />
                        {yTrainNum.slice(0, 300).map((act, i) => (
                          <circle
                            key={`tr-${i}`}
                            cx={mx(act)}
                            cy={my(regTrainPreds[i] ?? 0)}
                            r="4.2"
                            fill="#38bdf8"
                            fillOpacity="0.65"
                            className="cursor-pointer"
                            onMouseEnter={() => setHoverActPred({ split: 'Train', idx: i + 1, actual: act, pred: regTrainPreds[i] ?? 0, err: act - (regTrainPreds[i] ?? 0) })}
                            onMouseLeave={() => setHoverActPred(null)}
                          />
                        ))}
                        {yTestNum.slice(0, 200).map((act, i) => (
                          <circle
                            key={`te-${i}`}
                            cx={mx(act)}
                            cy={my(regTestPreds[i] ?? 0)}
                            r="5.5"
                            fill="#F2542D"
                            stroke="#ffffff"
                            strokeWidth="1.2"
                            className="cursor-pointer"
                            onMouseEnter={() => setHoverActPred({ split: 'Test', idx: i + 1, actual: act, pred: regTestPreds[i] ?? 0, err: act - (regTestPreds[i] ?? 0) })}
                            onMouseLeave={() => setHoverActPred(null)}
                          />
                        ))}
                        <text x="308" y="276" fill="#e2e8f0" fontSize="15.5" textAnchor="middle">
                          Actual {targetCol} (y) vs Predicted ŷ
                        </text>
                      </svg>
                      <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/10 rounded-lg px-3 py-2">
                        {hoverActPred
                          ? `${hoverActPred.split} #${hoverActPred.idx}: Actual = ${fmt(hoverActPred.actual, 2)} · Predicted = ${fmt(hoverActPred.pred, 2)} · Error = ${fmt(hoverActPred.err, 2)}`
                          : `Epoch ${activeEpoch}: Train RMSE = ${fmt(regSnap.trainRmse, 3)} · Held-Out Test RMSE = ${fmt(regSnap.testRmse, 3)} · Test R² = ${fmt(regSnap.testR2, 4)}`}
                      </div>
                    </div>
                  );
                })()}
              </InteractiveChartFrame>

              {/* 2. Animated Regression Line (Playable) */}
              <InteractiveChartFrame largeTypography
                title={`Regression Line (${primaryFeatureName} → ${targetCol})`}
                subtitle={`Epoch ${activeEpoch} / ${maxEpochIdx} · Line updates live from flat y=0 to final slope`}
                fileNameSlug="final_regression_line"
                controls={renderChartPlaybackBar()}
                legend={[
                  { label: 'Train Samples', color: '#38bdf8' },
                  { label: 'Test Samples', color: '#10b981' },
                  { label: 'GD Line ŷ(x)', color: '#F2542D' },
                ]}
              >
                {(() => {
                  const nTr = matrices.XTrain.length;
                  let interceptEff = regSnap.bias;
                  for (let j = 0; j < matrices.featureNames.length; j++) {
                    if (j === safePrimaryIdx) continue;
                    const meanJ = matrices.XTrain.reduce((s, r) => s + (r[j] ?? 0), 0) / Math.max(1, nTr);
                    interceptEff += (regSnap.weights[j] ?? 0) * meanJ;
                  }
                  const slope = regSnap.weights[safePrimaryIdx] ?? 0;
                  const xs = [...matrices.XTrain.map((r) => r[safePrimaryIdx] ?? 0), ...matrices.XTest.map((r) => r[safePrimaryIdx] ?? 0)];
                  const minX = Math.min(...xs);
                  const maxX = Math.max(minX + 1e-3, ...xs);
                  const yL0 = slope * minX + interceptEff;
                  const yL1 = slope * maxX + interceptEff;
                  const ys = [...yTrainNum, ...yTestNum, yL0, yL1].filter(Number.isFinite);
                  const minY = Math.min(...ys);
                  const maxY = Math.max(minY + 1e-3, ...ys);
                  const mx = (x: number) => 70 + ((x - minX) / (maxX - minX || 1)) * 475;
                  const my = (y: number) => 240 - ((y - minY) / (maxY - minY || 1)) * 205;
                  return (
                    <div className="space-y-2">
                      <svg viewBox="0 0 580 290" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                        <line x1="70" y1="240" x2="545" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <line x1="70" y1="30" x2="70" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <text x="62" y="38" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">{fmt(maxY, 1)}</text>
                        <text x="62" y="242" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">{fmt(minY, 1)}</text>
                        {matrices.XTrain.slice(0, 300).map((r, i) => {
                          const x = r[safePrimaryIdx] ?? 0;
                          const y = yTrainNum[i];
                          return (
                            <circle
                              key={`ltr-${i}`}
                              cx={mx(x)}
                              cy={my(y)}
                              r="4.2"
                              fill="#38bdf8"
                              fillOpacity="0.68"
                              className="cursor-pointer"
                              onMouseEnter={() => setHoverRegLine({ split: 'Train', idx: i + 1, x, y, yHat: slope * x + interceptEff })}
                              onMouseLeave={() => setHoverRegLine(null)}
                            />
                          );
                        })}
                        {matrices.XTest.slice(0, 200).map((r, i) => {
                          const x = r[safePrimaryIdx] ?? 0;
                          const y = yTestNum[i];
                          return (
                            <circle
                              key={`lte-${i}`}
                              cx={mx(x)}
                              cy={my(y)}
                              r="5"
                              fill="#10b981"
                              stroke="#070C17"
                              strokeWidth="1.2"
                              className="cursor-pointer"
                              onMouseEnter={() => setHoverRegLine({ split: 'Test', idx: i + 1, x, y, yHat: slope * x + interceptEff })}
                              onMouseLeave={() => setHoverRegLine(null)}
                            />
                          );
                        })}
                        {hoverRegLine && (
                          <line
                            x1={mx(hoverRegLine.x)}
                            y1={my(hoverRegLine.y)}
                            x2={mx(hoverRegLine.x)}
                            y2={my(hoverRegLine.yHat)}
                            stroke="#E2C068"
                            strokeDasharray="4 2"
                            strokeWidth="2"
                          />
                        )}
                        <line x1={mx(minX)} y1={my(yL0)} x2={mx(maxX)} y2={my(yL1)} stroke="#F2542D" strokeWidth="3.2" />
                        <text x="308" y="276" fill="#e2e8f0" fontSize="15.5" textAnchor="middle">
                          {primaryFeatureName} → ŷ = {fmt(slope, 2)}·x + {fmt(interceptEff, 2)}
                        </text>
                      </svg>
                      <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/10 rounded-lg px-3 py-2">
                        {hoverRegLine
                          ? `${hoverRegLine.split} #${hoverRegLine.idx}: x = ${fmt(hoverRegLine.x, 3)} · Actual = ${fmt(hoverRegLine.y, 2)} · Line ŷ = ${fmt(hoverRegLine.yHat, 2)}`
                          : `Slope w[${primaryFeatureName}] = ${fmt(slope, 3)} · Effective Intercept = ${fmt(interceptEff, 3)}`}
                      </div>
                    </div>
                  );
                })()}
              </InteractiveChartFrame>

              {/* 3. Loss vs Epochs (Playable) */}
              <InteractiveChartFrame largeTypography
                title="Loss vs Epochs (Train vs Held-Out Test)"
                subtitle={`Cost J(w,b) across Epochs 0 → ${maxEpochIdx} (${gdAlgorithm.toUpperCase()})`}
                fileNameSlug="final_loss_vs_epochs"
                controls={renderChartPlaybackBar()}
                legend={[
                  { label: 'Train Cost J', color: '#38bdf8' },
                  { label: 'Test Cost J', color: '#F2542D' },
                ]}
              >
                {(() => {
                  const full = regRun.history;
                  const vis = full.slice(0, activeEpoch + 1);
                  const maxC = Math.max(1e-3, ...full.map((h) => Math.max(h.trainCost, h.testCost)));
                  const mx = (ep: number) => 70 + (ep / Math.max(1, maxEpochIdx)) * 475;
                  const my = (c: number) => 240 - (c / (maxC || 1)) * 205;
                  const insp = full[hoverLossEp ?? activeEpoch];
                  return (
                    <div className="space-y-2">
                      <svg viewBox="0 0 580 290" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                        <line x1="70" y1="240" x2="545" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <line x1="70" y1="30" x2="70" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <text x="62" y="38" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">{fmt(maxC, 1)}</text>
                        <text x="62" y="242" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">0</text>
                        <polyline fill="none" stroke="#38bdf8" strokeOpacity="0.2" strokeDasharray="4 4" strokeWidth="1.5" points={full.map((h) => `${mx(h.epoch)},${my(h.trainCost)}`).join(' ')} />
                        {vis.length > 1 && (
                          <>
                            <polyline fill="none" stroke="#38bdf8" strokeWidth="2.8" points={vis.map((h) => `${mx(h.epoch)},${my(h.trainCost)}`).join(' ')} />
                            <polyline fill="none" stroke="#F2542D" strokeWidth="2.6" points={vis.map((h) => `${mx(h.epoch)},${my(h.testCost)}`).join(' ')} />
                          </>
                        )}
                        <line x1={mx(regSnap.epoch)} y1="30" x2={mx(regSnap.epoch)} y2="240" stroke="#E2C068" strokeDasharray="4 3" strokeWidth="1.5" />
                        <circle cx={mx(regSnap.epoch)} cy={my(regSnap.trainCost)} r="5.5" fill="#38bdf8" />
                        <circle cx={mx(regSnap.epoch)} cy={my(regSnap.testCost)} r="5.5" fill="#F2542D" />
                        {full.map((h, idx) => (
                          <rect
                            key={h.epoch}
                            x={mx(h.epoch) - 240 / Math.max(1, full.length)}
                            y="26"
                            width={Math.max(8, 480 / Math.max(1, full.length))}
                            height="218"
                            fill="transparent"
                            className="cursor-crosshair"
                            onMouseEnter={() => setHoverLossEp(idx)}
                            onMouseLeave={() => setHoverLossEp(null)}
                          />
                        ))}
                        <text x="308" y="276" fill="#e2e8f0" fontSize="15.5" textAnchor="middle">
                          Training Epochs (0 → {maxEpochIdx})
                        </text>
                      </svg>
                      {insp && (
                        <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/10 rounded-lg px-3 py-2">
                          Epoch {insp.epoch}: Train Cost J = {fmt(insp.trainCost, 3)} · Test Cost J = {fmt(insp.testCost, 3)} · Test R² = {fmt(insp.testR2, 4)}
                        </div>
                      )}
                    </div>
                  );
                })()}
              </InteractiveChartFrame>

              {/* 4. Residual Plot (Playable) */}
              <InteractiveChartFrame largeTypography
                title="Residual Plot (y − ŷ vs Predicted ŷ)"
                subtitle={`Epoch ${activeEpoch} / ${maxEpochIdx} · Residuals shrink toward horizontal 0 line`}
                fileNameSlug="final_residual_plot"
                controls={renderChartPlaybackBar()}
                legend={[
                  { label: 'Train Residuals', color: '#38bdf8' },
                  { label: 'Test Residuals', color: '#F2542D' },
                  { label: 'Zero Error Line', color: '#10b981' },
                ]}
              >
                {(() => {
                  const allPred = [...regTrainPreds, ...regTestPreds].filter(Number.isFinite);
                  const allRes = [...regResidualsTrain, ...regResidualsTest].filter(Number.isFinite);
                  const minX = Math.min(...allPred);
                  const maxX = Math.max(minX + 1e-3, ...allPred);
                  const maxAbsR = Math.max(1e-3, ...allRes.map((r) => Math.abs(r)));
                  const mx = (x: number) => 70 + ((x - minX) / (maxX - minX || 1)) * 475;
                  const my = (r: number) => 135 - (r / maxAbsR) * 100;
                  return (
                    <div className="space-y-2">
                      <svg viewBox="0 0 580 290" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                        <line x1="70" y1="240" x2="545" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <line x1="70" y1="30" x2="70" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <line x1="70" y1={my(0)} x2="545" y2={my(0)} stroke="#10b981" strokeDasharray="5 4" strokeWidth="2" />
                        <text x="62" y="42" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">+{fmt(maxAbsR, 1)}</text>
                        <text x="62" y="140" fill="#34d399" fontSize="15" fontFamily="monospace" textAnchor="end">0</text>
                        <text x="62" y="238" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">-{fmt(maxAbsR, 1)}</text>
                        {regTrainPreds.slice(0, 300).map((p, i) => (
                          <circle
                            key={`res-tr-${i}`}
                            cx={mx(p)}
                            cy={my(regResidualsTrain[i] ?? 0)}
                            r="4"
                            fill="#38bdf8"
                            fillOpacity="0.65"
                            className="cursor-pointer"
                            onMouseEnter={() => setHoverResidPt({ split: 'Train', idx: i + 1, pred: p, resid: regResidualsTrain[i] ?? 0 })}
                            onMouseLeave={() => setHoverResidPt(null)}
                          />
                        ))}
                        {regTestPreds.slice(0, 200).map((p, i) => (
                          <circle
                            key={`res-te-${i}`}
                            cx={mx(p)}
                            cy={my(regResidualsTest[i] ?? 0)}
                            r="5.2"
                            fill="#F2542D"
                            stroke="#ffffff"
                            strokeWidth="1.1"
                            className="cursor-pointer"
                            onMouseEnter={() => setHoverResidPt({ split: 'Test', idx: i + 1, pred: p, resid: regResidualsTest[i] ?? 0 })}
                            onMouseLeave={() => setHoverResidPt(null)}
                          />
                        ))}
                        <text x="308" y="276" fill="#e2e8f0" fontSize="15.5" textAnchor="middle">
                          Predicted Value ŷ
                        </text>
                      </svg>
                      <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/10 rounded-lg px-3 py-2">
                        {hoverResidPt
                          ? `${hoverResidPt.split} #${hoverResidPt.idx}: ŷ = ${fmt(hoverResidPt.pred, 2)} · Residual (y − ŷ) = ${fmt(hoverResidPt.resid, 3)}`
                          : `Epoch ${activeEpoch}: Mean |Residual| (Test MAE) = ${fmt(regSnap.testMae, 3)}`}
                      </div>
                    </div>
                  );
                })()}
              </InteractiveChartFrame>

              {/* 5. Error Distribution Histogram (Playable) */}
              <InteractiveChartFrame largeTypography
                title="Error Distribution (Residual Histogram)"
                subtitle={`Epoch ${activeEpoch} / ${maxEpochIdx} · Spread of (y − ŷ) errors across bins`}
                fileNameSlug="final_error_distribution"
                controls={renderChartPlaybackBar()}
              >
                {(() => {
                  const bins = regErrorHistogram;
                  const maxCnt = Math.max(1, ...bins.map((b) => b.count));
                  const barW = 460 / Math.max(1, bins.length);
                  return (
                    <div className="space-y-2">
                      <svg viewBox="0 0 580 290" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                        <line x1="70" y1="230" x2="545" y2="230" stroke="#475569" strokeWidth="1.5" />
                        <line x1="70" y1="30" x2="70" y2="230" stroke="#475569" strokeWidth="1.5" />
                        <text x="62" y="38" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">{maxCnt}</text>
                        <text x="62" y="232" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">0</text>
                        {bins.map((b, i) => {
                          const h = (b.count / maxCnt) * 190;
                          const x = 78 + i * barW;
                          const y = 230 - h;
                          const active = hoverHistIdx === i;
                          return (
                            <g
                              key={b.range}
                              onMouseEnter={() => setHoverHistIdx(i)}
                              onMouseLeave={() => setHoverHistIdx(null)}
                              className="cursor-pointer"
                            >
                              <rect
                                x={x}
                                y={y}
                                width={Math.max(16, barW - 10)}
                                height={h}
                                rx="4"
                                fill={active ? '#E2C068' : '#38bdf8'}
                              />
                              <text x={x + (barW - 10) / 2} y={Math.max(24, y - 6)} fill="#ffffff" fontSize="15" fontFamily="monospace" textAnchor="middle">
                                {b.count}
                              </text>
                            </g>
                          );
                        })}
                        <text x="308" y="274" fill="#e2e8f0" fontSize="15.5" textAnchor="middle">
                          Residual Error Range (y − ŷ)
                        </text>
                      </svg>
                      <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/10 rounded-lg px-3 py-2">
                        {hoverHistIdx !== null && bins[hoverHistIdx]
                          ? `Bin [${bins[hoverHistIdx].range}]: ${bins[hoverHistIdx].count} predictions`
                          : `Hover any bar to inspect residual bin count at Epoch ${activeEpoch}`}
                      </div>
                    </div>
                  );
                })()}
              </InteractiveChartFrame>

              {/* 6. Model Comparison Bar Chart (All Trained Regression Models) */}
              <InteractiveChartFrame largeTypography
                title="Model Comparison (Train vs Held-Out Test R²)"
                subtitle="Click any model bar to inspect its Feature Importance & Learning Curve"
                fileNameSlug="final_regression_model_comparison"
                legend={[
                  { label: 'Train R²', color: '#38bdf8' },
                  { label: 'Held-Out Test R²', color: '#10b981' },
                ]}
              >
                {(() => {
                  const rows = trainTestLeaderboard.slice(0, 7);
                  if (rows.length === 0) {
                    return <div className="p-4 text-base text-slate-300">Train regression models in Dataset Lab Stage 10 to compare.</div>;
                  }
                  const insp = hoverModelIdx !== null ? rows[hoverModelIdx] : null;
                  return (
                    <div className="space-y-2">
                      <svg viewBox="0 0 580 290" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                        {rows.map((r, i) => {
                          const y = 20 + i * 36;
                          const trR2 = Math.max(0, Math.min(1, r.trainRegMetrics?.r2 ?? 0));
                          const teR2 = Math.max(0, Math.min(1, r.testRegMetrics?.r2 ?? 0));
                          return (
                            <g
                              key={r.name}
                              className="cursor-pointer"
                              onMouseEnter={() => setHoverModelIdx(i)}
                              onMouseLeave={() => setHoverModelIdx(null)}
                              onClick={() => {
                                const idxInTrained = trainedResults.findIndex((t) => t.name === r.name);
                                if (idxInTrained >= 0) setActiveEvalModelIdx(idxInTrained);
                              }}
                            >
                              <text x="10" y={y + 18} fill="#f1f5f9" fontSize="15" fontFamily="sans-serif">
                                {r.name.slice(0, 18)}
                              </text>
                              <rect x="195" y={y + 2} width={Math.max(4, trR2 * 290)} height="11" rx="3" fill="#38bdf8" />
                              <rect x="195" y={y + 16} width={Math.max(4, teR2 * 290)} height="11" rx="3" fill="#10b981" />
                              <text
                                x="570"
                                y={y + 20}
                                fill={(r.testRegMetrics?.r2 ?? 0) < 0 ? '#F2542D' : '#a7f3d0'}
                                fontSize="15"
                                fontFamily="monospace"
                                textAnchor="end"
                              >
                                {(r.testRegMetrics?.r2 ?? 0).toFixed(3)}
                              </text>
                            </g>
                          );
                        })}
                      </svg>
                      <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/10 rounded-lg px-3 py-2">
                        {insp
                          ? `${insp.name}: Train R² = ${(insp.trainRegMetrics?.r2 ?? 0).toFixed(4)} · Test R² = ${(insp.testRegMetrics?.r2 ?? 0).toFixed(4)} · Test RMSE = ${(insp.testRegMetrics?.rmse ?? 0).toFixed(3)}`
                          : 'Hover a model row for Train vs Test metrics; click to switch active inspected model.'}
                      </div>
                    </div>
                  );
                })()}
              </InteractiveChartFrame>
            </div>
          )}

          {/* ---------- CLASSIFICATION GRAPHS ---------- */}
          {effectiveTask === 'classification' && clsRun && clsSnap && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* 1. Decision Boundary Plot (Playable) */}
              <InteractiveChartFrame largeTypography
                title={`Decision Boundary (${matrices.featureNames.length > 1 ? `${primaryFeatureName} vs ${secondaryFeatureName}` : primaryFeatureName})`}
                subtitle={
                  matrices.featureNames.length > 1
                    ? `Epoch ${activeEpoch} / ${maxEpochIdx} · Moving linear boundary w₁x₁ + w₂x₂ + b = 0`
                    : `Epoch ${activeEpoch} / ${maxEpochIdx} · 1D threshold x₁ = -b/w₁ (select ≥2 features for 2D plane)`
                }
                fileNameSlug="final_decision_boundary"
                controls={
                  <div className="flex flex-wrap items-center gap-2">
                    {matrices.featureNames.length > 1 && (
                      <select
                        value={safeSecondaryIdx}
                        onChange={(e) => setSecondaryFeatureIdx(Number(e.target.value))}
                        className="px-2.5 py-1.5 rounded-lg bg-[#121216] border border-white/20 text-sm text-white font-mono"
                      >
                        {matrices.featureNames.map((f, idx) => (
                          <option key={f} value={idx}>Y: {f}</option>
                        ))}
                      </select>
                    )}
                    {renderChartPlaybackBar()}
                  </div>
                }
                legend={[
                  { label: `Class ${clsRun.negativeClass}`, color: '#38bdf8' },
                  { label: `Class ${clsRun.positiveClass}`, color: '#F2542D' },
                  { label: 'Decision Boundary', color: '#E2C068' },
                ]}
              >
                {(() => {
                  const ptsTr = matrices.XTrain.map((r, i) => ({
                    split: 'Train',
                    idx: i + 1,
                    x1: r[safePrimaryIdx] ?? 0,
                    x2: r[safeSecondaryIdx] ?? 0,
                    actual: yTrainCls[i],
                    probPos: clsSnap.trainProba[i]?.[clsRun.positiveClass] ?? 0.5,
                  }));
                  const ptsTe = matrices.XTest.map((r, i) => ({
                    split: 'Test',
                    idx: i + 1,
                    x1: r[safePrimaryIdx] ?? 0,
                    x2: r[safeSecondaryIdx] ?? 0,
                    actual: yTestCls[i],
                    probPos: clsSnap.testProba[i]?.[clsRun.positiveClass] ?? 0.5,
                  }));
                  const allPts = [...ptsTr, ...ptsTe];
                  const minX = Math.min(...allPts.map((p) => p.x1));
                  const maxX = Math.max(minX + 1e-3, ...allPts.map((p) => p.x1));
                  const minY = Math.min(...allPts.map((p) => p.x2));
                  const maxY = Math.max(minY + 1e-3, ...allPts.map((p) => p.x2));
                  const mx = (v: number) => 70 + ((v - minX) / (maxX - minX || 1)) * 475;
                  const my = (v: number) => 240 - ((v - minY) / (maxY - minY || 1)) * 205;

                  // Effective 2D projection of hyperplane holding other features at Train mean
                  const w1 = clsSnap.weights[safePrimaryIdx] ?? 0;
                  const w2 = safeSecondaryIdx !== safePrimaryIdx ? clsSnap.weights[safeSecondaryIdx] ?? 0 : 0;
                  let bEff = clsSnap.bias;
                  for (let j = 0; j < matrices.featureNames.length; j++) {
                    if (j === safePrimaryIdx || j === safeSecondaryIdx) continue;
                    const meanJ = matrices.XTrain.reduce((s, r) => s + (r[j] ?? 0), 0) / Math.max(1, matrices.XTrain.length);
                    bEff += (clsSnap.weights[j] ?? 0) * meanJ;
                  }

                  const boundarySegment = (() => {
                    if (Math.abs(w1) < 1e-6 && Math.abs(w2) < 1e-6) return null;
                    if (Math.abs(w2) >= 1e-5) {
                      const y0 = (-w1 * minX - bEff) / w2;
                      const y1 = (-w1 * maxX - bEff) / w2;
                      return { x1: mx(minX), y1: Math.max(25, Math.min(245, my(y0))), x2: mx(maxX), y2: Math.max(25, Math.min(245, my(y1))) };
                    }
                    const xBound = -bEff / w1;
                    return { x1: mx(xBound), y1: 30, x2: mx(xBound), y2: 240 };
                  })();

                  return (
                    <div className="space-y-2">
                      <svg viewBox="0 0 580 290" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                        <line x1="70" y1="240" x2="545" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <line x1="70" y1="30" x2="70" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <text x="62" y="38" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">{fmt(maxY, 1)}</text>
                        <text x="62" y="242" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">{fmt(minY, 1)}</text>
                        {boundarySegment && (
                          <line
                            x1={boundarySegment.x1}
                            y1={boundarySegment.y1}
                            x2={boundarySegment.x2}
                            y2={boundarySegment.y2}
                            stroke="#E2C068"
                            strokeWidth="3"
                          />
                        )}
                        {allPts.slice(0, 320).map((p, i) => (
                          <circle
                            key={i}
                            cx={mx(p.x1)}
                            cy={my(p.x2)}
                            r={p.split === 'Test' ? '5.6' : '4.2'}
                            fill={p.actual === clsRun.positiveClass ? '#F2542D' : '#38bdf8'}
                            stroke={p.split === 'Test' ? '#ffffff' : 'none'}
                            strokeWidth={p.split === 'Test' ? '1.3' : '0'}
                            className="cursor-pointer"
                            onMouseEnter={() => setHoverBoundaryPt(p)}
                            onMouseLeave={() => setHoverBoundaryPt(null)}
                          />
                        ))}
                        <text x="308" y="276" fill="#e2e8f0" fontSize="15.5" textAnchor="middle">
                          {primaryFeatureName} vs {secondaryFeatureName} (Test outlined in white)
                        </text>
                      </svg>
                      <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/10 rounded-lg px-3 py-2">
                        {hoverBoundaryPt
                          ? `${hoverBoundaryPt.split} #${hoverBoundaryPt.idx} (${hoverBoundaryPt.actual}): P(${clsRun.positiveClass}) = ${(hoverBoundaryPt.probPos * 100).toFixed(1)}%`
                          : activeEpoch === 0
                          ? 'Epoch 0 (Before Training): All weights = 0, so no separating boundary exists yet.'
                          : `Epoch ${activeEpoch}: Test Accuracy = ${(clsSnap.testMetrics.accuracy * 100).toFixed(1)}%`}
                      </div>
                    </div>
                  );
                })()}
              </InteractiveChartFrame>

              {/* 2. Classification Loss vs Epochs (Playable) */}
              <InteractiveChartFrame largeTypography
                title="Log Loss vs Epochs (Train vs Held-Out Test)"
                subtitle={`Epoch ${activeEpoch} / ${maxEpochIdx} · Binary Cross-Entropy converging from ln(2)=0.6931`}
                fileNameSlug="final_cls_loss_vs_epochs"
                controls={renderChartPlaybackBar()}
                legend={[
                  { label: 'Train Log Loss', color: '#38bdf8' },
                  { label: 'Test Log Loss', color: '#F2542D' },
                ]}
              >
                {(() => {
                  const full = clsRun.history;
                  const vis = full.slice(0, activeEpoch + 1);
                  const maxL = Math.max(0.75, ...full.map((h) => Math.max(h.trainLogLoss, h.testLogLoss)));
                  const mx = (ep: number) => 70 + (ep / Math.max(1, maxEpochIdx)) * 475;
                  const my = (l: number) => 240 - (l / (maxL || 1)) * 205;
                  const insp = full[hoverLossEp ?? activeEpoch];
                  return (
                    <div className="space-y-2">
                      <svg viewBox="0 0 580 290" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                        <line x1="70" y1="240" x2="545" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <line x1="70" y1="30" x2="70" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <text x="62" y="38" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">{fmt(maxL, 2)}</text>
                        <text x="62" y="242" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">0</text>
                        {vis.length > 1 && (
                          <>
                            <polyline fill="none" stroke="#38bdf8" strokeWidth="2.8" points={vis.map((h) => `${mx(h.epoch)},${my(h.trainLogLoss)}`).join(' ')} />
                            <polyline fill="none" stroke="#F2542D" strokeWidth="2.5" points={vis.map((h) => `${mx(h.epoch)},${my(h.testLogLoss)}`).join(' ')} />
                          </>
                        )}
                        <circle cx={mx(clsSnap.epoch)} cy={my(clsSnap.trainLogLoss)} r="5.5" fill="#38bdf8" />
                        <circle cx={mx(clsSnap.epoch)} cy={my(clsSnap.testLogLoss)} r="5.5" fill="#F2542D" />
                        {full.map((h, idx) => (
                          <rect
                            key={h.epoch}
                            x={mx(h.epoch) - 240 / Math.max(1, full.length)}
                            y="26"
                            width={Math.max(8, 480 / Math.max(1, full.length))}
                            height="218"
                            fill="transparent"
                            className="cursor-crosshair"
                            onMouseEnter={() => setHoverLossEp(idx)}
                            onMouseLeave={() => setHoverLossEp(null)}
                          />
                        ))}
                        <text x="308" y="276" fill="#e2e8f0" fontSize="15.5" textAnchor="middle">
                          Training Epochs (0 → {maxEpochIdx})
                        </text>
                      </svg>
                      {insp && (
                        <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/10 rounded-lg px-3 py-2">
                          Epoch {insp.epoch}: Train Log Loss = {fmt(insp.trainLogLoss, 4)} · Test Log Loss = {fmt(insp.testLogLoss, 4)}
                        </div>
                      )}
                    </div>
                  );
                })()}
              </InteractiveChartFrame>

              {/* 3. Playable Confusion Matrix */}
              <InteractiveChartFrame largeTypography
                title="Confusion Matrix (Held-Out Test Split)"
                subtitle={`Epoch ${activeEpoch} / ${maxEpochIdx} · TP=${clsSnap.testMetrics.tp}, TN=${clsSnap.testMetrics.tn}, FP=${clsSnap.testMetrics.fp}, FN=${clsSnap.testMetrics.fn}`}
                fileNameSlug="final_confusion_matrix"
                controls={renderChartPlaybackBar()}
              >
                <div className="p-3 bg-[#070C17] rounded-xl border border-white/10 space-y-4">
                  <div className="overflow-x-auto">
                    <table className="w-full text-center font-mono text-base md:text-[17px] border border-white/15">
                      <thead>
                        <tr className="bg-[#0A162E] text-sky-300 border-b border-white/15">
                          <th className="py-3 px-4 text-left">Actual \ Pred</th>
                          {clsSnap.testMetrics.labels.map((lbl) => (
                            <th key={lbl} className="py-3 px-4">{lbl}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/10">
                        {clsSnap.testMetrics.labels.map((rLbl, rIdx) => (
                          <tr key={rLbl}>
                            <td className="py-3 px-4 text-left font-bold text-white">{rLbl}</td>
                            {clsSnap.testMetrics.confusionMatrix[rIdx].map((cnt, cIdx) => (
                              <td
                                key={cIdx}
                                className={`py-3 px-4 text-xl font-bold ${
                                  rIdx === cIdx ? 'bg-emerald-500/20 text-emerald-300' : 'bg-rose-500/10 text-rose-300'
                                }`}
                              >
                                {cnt}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <div className="text-base font-mono text-slate-200 flex flex-wrap justify-between gap-3">
                    <span>Accuracy: <strong className="text-emerald-300">{(clsSnap.testMetrics.accuracy * 100).toFixed(1)}%</strong></span>
                    <span>Precision: <strong className="text-sky-300">{(clsSnap.testMetrics.precision * 100).toFixed(1)}%</strong></span>
                    <span>Recall: <strong className="text-[#E2C068]">{(clsSnap.testMetrics.recall * 100).toFixed(1)}%</strong></span>
                    <span>F1: <strong className="text-white">{(clsSnap.testMetrics.f1 * 100).toFixed(1)}%</strong></span>
                  </div>
                </div>
              </InteractiveChartFrame>

              {/* 4. Playable ROC Curve */}
              <InteractiveChartFrame largeTypography
                title={`ROC Curve (AUC = ${clsSnap.aucRoc.toFixed(3)})`}
                subtitle={`Epoch ${activeEpoch} / ${maxEpochIdx} · TPR vs FPR across decision thresholds`}
                fileNameSlug="final_roc_curve"
                controls={renderChartPlaybackBar()}
                legend={[
                  { label: `ROC Curve (${clsSnap.positiveClass})`, color: '#10b981' },
                  { label: 'Random Guess (AUC=0.5)', color: '#64748b' },
                ]}
              >
                {(() => {
                  const pts = clsSnap.rocCurve;
                  const mx = (x: number) => 70 + x * 475;
                  const my = (y: number) => 240 - y * 205;
                  const insp = hoverRocIdx !== null ? pts[hoverRocIdx] : null;
                  return (
                    <div className="space-y-2">
                      <svg viewBox="0 0 580 290" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                        <line x1="70" y1="240" x2="545" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <line x1="70" y1="30" x2="70" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <text x="62" y="38" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">1.0</text>
                        <text x="62" y="242" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">0.0</text>
                        <line x1={mx(0)} y1={my(0)} x2={mx(1)} y2={my(1)} stroke="#64748b" strokeDasharray="5 4" strokeWidth="1.8" />
                        <polyline fill="none" stroke="#10b981" strokeWidth="3" points={pts.map((p) => `${mx(p.x)},${my(p.y)}`).join(' ')} />
                        {pts.map((p, idx) => (
                          <circle
                            key={idx}
                            cx={mx(p.x)}
                            cy={my(p.y)}
                            r="5"
                            fill="#34d399"
                            className="cursor-pointer"
                            onMouseEnter={() => setHoverRocIdx(idx)}
                            onMouseLeave={() => setHoverRocIdx(null)}
                          />
                        ))}
                        <text x="308" y="276" fill="#e2e8f0" fontSize="15.5" textAnchor="middle">
                          False Positive Rate (FPR) → True Positive Rate (TPR)
                        </text>
                      </svg>
                      <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/10 rounded-lg px-3 py-2">
                        {insp
                          ? `FPR = ${(insp.x * 100).toFixed(1)}% · TPR = ${(insp.y * 100).toFixed(1)}%`
                          : `Epoch ${activeEpoch}: ROC-AUC = ${clsSnap.aucRoc.toFixed(4)}`}
                      </div>
                    </div>
                  );
                })()}
              </InteractiveChartFrame>

              {/* 5. Playable Precision-Recall Curve */}
              <InteractiveChartFrame largeTypography
                title={`Precision-Recall Curve (PR-AUC = ${clsSnap.prAuc.toFixed(3)})`}
                subtitle={`Epoch ${activeEpoch} / ${maxEpochIdx} · Precision vs Recall trade-off`}
                fileNameSlug="final_pr_curve"
                controls={renderChartPlaybackBar()}
              >
                {(() => {
                  const pts = clsSnap.prCurve;
                  const mx = (x: number) => 70 + x * 475;
                  const my = (y: number) => 240 - y * 205;
                  const insp = hoverPrIdx !== null ? pts[hoverPrIdx] : null;
                  return (
                    <div className="space-y-2">
                      <svg viewBox="0 0 580 290" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                        <line x1="70" y1="240" x2="545" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <line x1="70" y1="30" x2="70" y2="240" stroke="#475569" strokeWidth="1.5" />
                        <text x="62" y="38" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">1.0</text>
                        <text x="62" y="242" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">0.0</text>
                        <polyline fill="none" stroke="#a855f7" strokeWidth="3" points={pts.map((p) => `${mx(p.x)},${my(p.y)}`).join(' ')} />
                        {pts.map((p, idx) => (
                          <circle
                            key={idx}
                            cx={mx(p.x)}
                            cy={my(p.y)}
                            r="5"
                            fill="#c084fc"
                            className="cursor-pointer"
                            onMouseEnter={() => setHoverPrIdx(idx)}
                            onMouseLeave={() => setHoverPrIdx(null)}
                          />
                        ))}
                        <text x="308" y="276" fill="#e2e8f0" fontSize="15.5" textAnchor="middle">
                          Recall (Sensitivity) → Precision
                        </text>
                      </svg>
                      <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/10 rounded-lg px-3 py-2">
                        {insp
                          ? `Recall = ${(insp.x * 100).toFixed(1)}% · Precision = ${(insp.y * 100).toFixed(1)}%`
                          : `Epoch ${activeEpoch}: PR-AUC = ${clsSnap.prAuc.toFixed(4)}`}
                      </div>
                    </div>
                  );
                })()}
              </InteractiveChartFrame>

              {/* 6. Classification Model Comparison */}
              <InteractiveChartFrame largeTypography
                title="Model Comparison (Train vs Held-Out Test Accuracy)"
                subtitle="Click any bar to switch active model for Feature Importance & Learning Curve"
                fileNameSlug="final_classification_model_comparison"
                legend={[
                  { label: 'Train Accuracy %', color: '#38bdf8' },
                  { label: 'Test Accuracy %', color: '#10b981' },
                ]}
              >
                {(() => {
                  const rows = trainTestLeaderboard.slice(0, 7);
                  if (rows.length === 0) {
                    return <div className="p-4 text-base text-slate-300">Train classification models in Dataset Lab Stage 10 to compare.</div>;
                  }
                  const insp = hoverModelIdx !== null ? rows[hoverModelIdx] : null;
                  return (
                    <div className="space-y-2">
                      <svg viewBox="0 0 580 290" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                        {rows.map((r, i) => {
                          const y = 20 + i * 36;
                          const trA = r.trainAccuracy ?? 0;
                          const teA = r.testAccuracy ?? 0;
                          return (
                            <g
                              key={r.name}
                              className="cursor-pointer"
                              onMouseEnter={() => setHoverModelIdx(i)}
                              onMouseLeave={() => setHoverModelIdx(null)}
                              onClick={() => {
                                const idxInTrained = trainedResults.findIndex((t) => t.name === r.name);
                                if (idxInTrained >= 0) setActiveEvalModelIdx(idxInTrained);
                              }}
                            >
                              <text x="10" y={y + 18} fill="#f1f5f9" fontSize="15">{r.name.slice(0, 18)}</text>
                              <rect x="195" y={y + 2} width={Math.max(4, trA * 290)} height="11" rx="3" fill="#38bdf8" />
                              <rect x="195" y={y + 16} width={Math.max(4, teA * 290)} height="11" rx="3" fill="#10b981" />
                              <text x="570" y={y + 20} fill="#a7f3d0" fontSize="15" fontFamily="monospace" textAnchor="end">
                                {(teA * 100).toFixed(1)}%
                              </text>
                            </g>
                          );
                        })}
                      </svg>
                      <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/10 rounded-lg px-3 py-2">
                        {insp
                          ? `${insp.name}: Train Acc = ${((insp.trainAccuracy ?? 0) * 100).toFixed(1)}% · Test Acc = ${((insp.testAccuracy ?? 0) * 100).toFixed(1)}%`
                          : 'Hover a model bar to inspect Train vs Test Accuracy.'}
                      </div>
                    </div>
                  );
                })()}
              </InteractiveChartFrame>
            </div>
          )}

          {/* ---------- SHARED SUPERVISED GRAPHS: FEATURE IMPORTANCE & LEARNING CURVE ---------- */}
          {effectiveTask !== 'clustering' && evalModel && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {evalModelDiagnostics.featureImportances.length > 0 && (
                <InteractiveChartFrame largeTypography
                  title={`Feature Importance (${evalModel.name})`}
                  subtitle="Permutation importance computed strictly on Held-Out Test Split"
                  fileNameSlug="final_feature_importance"
                >
                  {(() => {
                    const items = evalModelDiagnostics.featureImportances.slice(0, 7);
                    const maxP = Math.max(1, ...items.map((x) => x.importancePct));
                    return (
                      <div className="space-y-2">
                        <svg viewBox="0 0 580 280" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                          {items.map((item, idx) => {
                            const y = 18 + idx * 35;
                            const bw = Math.max(6, (item.importancePct / maxP) * 280);
                            return (
                              <g
                                key={item.feature}
                                className="cursor-pointer"
                                onMouseEnter={() => setHoverFeatIdx(idx)}
                                onMouseLeave={() => setHoverFeatIdx(null)}
                              >
                                <text x="10" y={y + 18} fill="#f1f5f9" fontSize="15" fontFamily="monospace">
                                  {item.feature.slice(0, 16)}
                                </text>
                                <rect x="190" y={y + 4} width="285" height="20" rx="4" fill="rgba(255,255,255,0.05)" />
                                <rect x="190" y={y + 4} width={bw} height="20" rx="4" fill={hoverFeatIdx === idx ? '#E2C068' : '#10b981'} />
                                <text x="570" y={y + 19} fill="#a7f3d0" fontSize="15" fontFamily="monospace" textAnchor="end">
                                  {item.importancePct.toFixed(1)}%
                                </text>
                              </g>
                            );
                          })}
                        </svg>
                        <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/10 rounded-lg px-3 py-2">
                          {hoverFeatIdx !== null && items[hoverFeatIdx]
                            ? `${items[hoverFeatIdx].feature}: Importance ${items[hoverFeatIdx].importancePct.toFixed(1)}% (Score Drop = ${items[hoverFeatIdx].rawDrop.toFixed(4)})`
                            : 'Hover a feature bar to see exact held-out permutation score drop.'}
                        </div>
                      </div>
                    );
                  })()}
                </InteractiveChartFrame>
              )}

              {evalModelDiagnostics.learningCurve.length >= 2 && (
                <InteractiveChartFrame largeTypography
                  title={`Learning Curve (${evalModel.name})`}
                  subtitle={`Train vs Held-Out Test ${effectiveTask === 'regression' ? 'R²' : 'Accuracy'} across 25% → 100% training sizes`}
                  fileNameSlug="final_learning_curve"
                  legend={[
                    { label: 'Train Score', color: '#38bdf8' },
                    { label: 'Held-Out Test Score', color: '#F2542D' },
                  ]}
                >
                  {(() => {
                    const pts = evalModelDiagnostics.learningCurve;
                    const allS = pts.flatMap((p) => [p.trainScore, p.testScore]);
                    const minS = Math.min(0, ...allS);
                    const maxS = Math.max(1, ...allS);
                    const mx = (i: number) => 70 + (i / Math.max(1, pts.length - 1)) * 475;
                    const my = (s: number) => 235 - ((s - minS) / (maxS - minS || 1)) * 195;
                    const insp = hoverLcIdx !== null ? pts[hoverLcIdx] : null;
                    return (
                      <div className="space-y-2">
                        <svg viewBox="0 0 580 280" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                          <line x1="70" y1="235" x2="545" y2="235" stroke="#475569" strokeWidth="1.5" />
                          <line x1="70" y1="30" x2="70" y2="235" stroke="#475569" strokeWidth="1.5" />
                          <text x="62" y="38" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">{maxS.toFixed(2)}</text>
                          <text x="62" y="238" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">{minS.toFixed(2)}</text>
                          <polyline fill="none" stroke="#38bdf8" strokeWidth="3" points={pts.map((p, i) => `${mx(i)},${my(p.trainScore)}`).join(' ')} />
                          <polyline fill="none" stroke="#F2542D" strokeWidth="3" points={pts.map((p, i) => `${mx(i)},${my(p.testScore)}`).join(' ')} />
                          {pts.map((p, i) => (
                            <g key={p.fractionPct} className="cursor-pointer" onMouseEnter={() => setHoverLcIdx(i)} onMouseLeave={() => setHoverLcIdx(null)}>
                              <circle cx={mx(i)} cy={my(p.trainScore)} r="5.5" fill="#38bdf8" />
                              <circle cx={mx(i)} cy={my(p.testScore)} r="5.5" fill="#F2542D" />
                              <text x={mx(i)} y="256" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="middle">{p.fractionPct}%</text>
                            </g>
                          ))}
                          <text x="308" y="274" fill="#e2e8f0" fontSize="15" textAnchor="middle">Training Sample Percentage</text>
                        </svg>
                        <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/10 rounded-lg px-3 py-2">
                          {insp
                            ? `${insp.fractionPct}% (${insp.trainSize} rows): Train = ${insp.trainScore.toFixed(3)} · Test = ${insp.testScore.toFixed(3)}`
                            : 'Hover any data point to inspect Train vs Test generalization gap.'}
                        </div>
                      </div>
                    );
                  })()}
                </InteractiveChartFrame>
              )}
            </div>
          )}

          {/* ---------- CLUSTERING GRAPHS ---------- */}
          {effectiveTask === 'clustering' && clustRun && clustSnap && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <InteractiveChartFrame largeTypography
                title={`K-Means Clusters & Centroids (K=${kmeansK})`}
                subtitle={`Iteration ${activeEpoch} / ${maxEpochIdx} · Inertia = ${clustSnap.inertia.toFixed(2)}`}
                fileNameSlug="final_kmeans_clusters"
                controls={renderChartPlaybackBar()}
              >
                {(() => {
                  const pts = matrices.XTrain.map((r, i) => ({
                    x: r[safePrimaryIdx] ?? 0,
                    y: r[safeSecondaryIdx] ?? r[0] ?? 0,
                    c: clustSnap.assignments[i] ?? 0,
                  }));
                  const minX = Math.min(...pts.map((p) => p.x));
                  const maxX = Math.max(minX + 1e-3, ...pts.map((p) => p.x));
                  const minY = Math.min(...pts.map((p) => p.y));
                  const maxY = Math.max(minY + 1e-3, ...pts.map((p) => p.y));
                  const mx = (v: number) => 70 + ((v - minX) / (maxX - minX || 1)) * 475;
                  const my = (v: number) => 240 - ((v - minY) / (maxY - minY || 1)) * 205;
                  return (
                    <svg viewBox="0 0 580 290" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                      <line x1="70" y1="240" x2="545" y2="240" stroke="#475569" strokeWidth="1.5" />
                      <line x1="70" y1="30" x2="70" y2="240" stroke="#475569" strokeWidth="1.5" />
                      {pts.map((p, i) => (
                        <circle key={i} cx={mx(p.x)} cy={my(p.y)} r="5" fill={CLUSTER_COLORS[p.c % CLUSTER_COLORS.length]} />
                      ))}
                      {clustSnap.centroids.map((c, ci) => (
                        <circle
                          key={ci}
                          cx={mx(c[safePrimaryIdx] ?? 0)}
                          cy={my(c[safeSecondaryIdx] ?? c[0] ?? 0)}
                          r="9"
                          fill={CLUSTER_COLORS[ci % CLUSTER_COLORS.length]}
                          stroke="#ffffff"
                          strokeWidth="2.5"
                        />
                      ))}
                      <text x="308" y="276" fill="#e2e8f0" fontSize="15.5" textAnchor="middle">
                        {primaryFeatureName} vs {secondaryFeatureName}
                      </text>
                    </svg>
                  );
                })()}
              </InteractiveChartFrame>

              <InteractiveChartFrame largeTypography
                title="K-Means Inertia vs Iteration"
                subtitle={`Iteration ${activeEpoch} / ${maxEpochIdx}`}
                fileNameSlug="final_kmeans_inertia"
                controls={renderChartPlaybackBar()}
              >
                {(() => {
                  const full = clustRun.history;
                  const vis = full.slice(0, activeEpoch + 1);
                  const maxI = Math.max(1, ...full.map((h) => h.inertia));
                  const mx = (i: number) => 70 + (i / Math.max(1, full.length - 1)) * 475;
                  const my = (v: number) => 240 - (v / maxI) * 205;
                  return (
                    <svg viewBox="0 0 580 290" className="w-full h-auto bg-[#070C17] rounded-xl border border-white/10">
                      <line x1="70" y1="240" x2="545" y2="240" stroke="#475569" strokeWidth="1.5" />
                      <line x1="70" y1="30" x2="70" y2="240" stroke="#475569" strokeWidth="1.5" />
                      <text x="62" y="38" fill="#cbd5e1" fontSize="15" fontFamily="monospace" textAnchor="end">{maxI.toFixed(0)}</text>
                      {vis.length > 1 && (
                        <polyline fill="none" stroke="#E2C068" strokeWidth="3" points={vis.map((h, i) => `${mx(i)},${my(h.inertia)}`).join(' ')} />
                      )}
                      <circle cx={mx(activeEpoch)} cy={my(clustSnap.inertia)} r="6" fill="#F2542D" />
                      <text x="308" y="276" fill="#e2e8f0" fontSize="15.5" textAnchor="middle">
                        K-Means Iterations
                      </text>
                    </svg>
                  );
                })()}
              </InteractiveChartFrame>
            </div>
          )}
        </section>
      )}

      {/* ==================== MODEL LEADERBOARD (SEPARATE TRAIN VS TEST METRICS) ==================== */}
      <section className="p-6 sm:p-7 rounded-2xl bg-[#091122] border border-white/15 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-[22px] md:text-[24px] font-bold text-white">
              Train vs Held-Out Test Leaderboard ({effectiveTask.toUpperCase()})
            </h2>
            <p className="text-base md:text-[18px] text-slate-300">
              Training and Test metrics computed strictly separately to verify zero overfitting or data leakage. Click any model row to inspect.
            </p>
          </div>
        </div>

        {trainTestLeaderboard.length > 0 ? (
          <div className="overflow-x-auto rounded-xl border border-white/10 bg-[#070C17]">
            <table className="w-full text-left font-mono text-[16px] md:text-[18px] tabular-nums">
              <thead>
                <tr className="border-b border-white/15 text-[#E2C068]">
                  <th className="px-4 py-3 font-sans">Model</th>
                  {effectiveTask === 'regression' ? (
                    <>
                      <th className="px-4 py-3">Train RMSE</th>
                      <th className="px-4 py-3">Test RMSE</th>
                      <th className="px-4 py-3">Train R²</th>
                      <th className="px-4 py-3">Test R²</th>
                      <th className="px-4 py-3">Test MAE</th>
                      <th className="px-4 py-3">Test Adj. R²</th>
                    </>
                  ) : (
                    <>
                      <th className="px-4 py-3">Train Acc</th>
                      <th className="px-4 py-3">Test Acc</th>
                      <th className="px-4 py-3">Test Precision</th>
                      <th className="px-4 py-3">Test Recall</th>
                      <th className="px-4 py-3">Test F1</th>
                      <th className="px-4 py-3">Log Loss</th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5">
                {trainTestLeaderboard.map((row) => {
                  const isActive = evalModel?.name === row.name;
                  return (
                    <tr
                      key={row.name}
                      onClick={() => {
                        const idx = trainedResults.findIndex((t) => t.name === row.name);
                        if (idx >= 0) setActiveEvalModelIdx(idx);
                      }}
                      className={`cursor-pointer transition-colors ${
                        isActive ? 'bg-[#F2542D]/15 text-white' : 'text-slate-200 hover:bg-white/5'
                      }`}
                    >
                      <td className="px-4 py-3 font-sans font-semibold text-white">{row.name}</td>
                      {row.trainRegMetrics && row.testRegMetrics && (
                        <>
                          <td className="px-4 py-3 text-sky-300">{row.trainRegMetrics.rmse.toFixed(3)}</td>
                          <td className="px-4 py-3 text-[#F2542D]">{row.testRegMetrics.rmse.toFixed(3)}</td>
                          <td className="px-4 py-3 text-sky-300">{row.trainRegMetrics.r2.toFixed(4)}</td>
                          <td className="px-4 py-3 text-emerald-300 font-bold">{row.testRegMetrics.r2.toFixed(4)}</td>
                          <td className="px-4 py-3">{row.testRegMetrics.mae.toFixed(3)}</td>
                          <td className="px-4 py-3">{row.testRegMetrics.adjustedR2.toFixed(4)}</td>
                        </>
                      )}
                      {row.trainClsMetrics && row.testClsMetrics && (
                        <>
                          <td className="px-4 py-3 text-sky-300">{(row.trainClsMetrics.accuracy * 100).toFixed(1)}%</td>
                          <td className="px-4 py-3 text-emerald-300 font-bold">{(row.testClsMetrics.accuracy * 100).toFixed(1)}%</td>
                          <td className="px-4 py-3">{(row.testClsMetrics.precision * 100).toFixed(1)}%</td>
                          <td className="px-4 py-3">{(row.testClsMetrics.recall * 100).toFixed(1)}%</td>
                          <td className="px-4 py-3">{(row.testClsMetrics.f1 * 100).toFixed(1)}%</td>
                          <td className="px-4 py-3">{row.testClsMetrics.logLoss?.toFixed(4) ?? '—'}</td>
                        </>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="p-4 rounded-xl bg-amber-950/25 border border-amber-500/35 text-base text-amber-200">
            Select supervised features &amp; target in Dataset Lab to compare models across Train and Test splits.
          </div>
        )}
      </section>

      {/* ==================== PART 3: COMPLETE MATHEMATICAL WALKTHROUGH ==================== */}
      {hasTrainableData && (
        <CompleteMathWalkthrough
          session={session}
          regRun={regRun}
          clsRun={clsRun}
          activeEpochIdx={activeEpoch}
          primaryFeatureIdx={safePrimaryIdx}
        />
      )}

      {/* ==================== EXPLORATORY DATA ANALYSIS (PRESERVED) ==================== */}
      <section className="p-6 rounded-2xl bg-[#091122] border border-white/15 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-[22px] md:text-[24px] font-bold text-white">
              Exploratory Data Analysis &amp; Multi-Method Correlations
            </h2>
            <p className="text-base text-slate-300">
              Complete dataset distributions, missing counts, boxplots, and correlation heatmaps.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowEdaSection((v) => !v)}
            className="px-4 py-2 rounded-xl bg-[#070C17] border border-white/20 text-sm md:text-base font-semibold text-[#E2C068] hover:border-[#E2C068] cursor-pointer"
          >
            {showEdaSection ? 'Collapse EDA Grid' : 'Expand Full EDA Grid'}
          </button>
        </div>
        {showEdaSection && <EdaVisualGrid session={session} compact />}
      </section>

      {/* ==================== OUTLIER AUDIT RECORDS (PRESERVED) ==================== */}
      {outlierSummary.records.length > 0 && (
        <section className="p-6 rounded-2xl bg-[#091122] border border-white/15 space-y-3 overflow-x-auto">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-display text-[22px] md:text-[24px] font-bold text-white">
              Outlier Audit Records (1.5×IQR &amp; Z-Score |z| &gt; 2.5)
            </h2>
            <span className="text-base text-slate-300">
              Total flags: {outlierSummary.totalFlaggedCells} · Handling: <strong className="text-white">{cleanOpts.outlierStrategy}</strong>
            </span>
          </div>
          <table className="w-full text-left font-mono text-[16px] md:text-[18px] tabular-nums">
            <thead>
              <tr className="border-b border-white/15 text-slate-300">
                <th className="py-2 pr-4">Row #</th>
                <th className="py-2 pr-4">Column</th>
                <th className="py-2 pr-4">Raw Value</th>
                <th className="py-2 pr-4">Z-Score</th>
                <th className="py-2">Detection Method</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5 text-slate-200">
              {outlierSummary.records.slice(0, 8).map((rec, i) => (
                <tr key={i}>
                  <td className="py-2 pr-4 text-[#F2542D]">#{rec.rowIndex}</td>
                  <td className="py-2 pr-4 font-sans text-white">{rec.column}</td>
                  <td className="py-2 pr-4 font-bold">{rec.value.toFixed(2)}</td>
                  <td className="py-2 pr-4">{rec.zScore.toFixed(2)}</td>
                  <td className="py-2 font-sans text-slate-300">{rec.reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {/* ==================== LEAKAGE-FREE PIPELINE AUDIT FOOTER (PRESERVED) ==================== */}
      <footer className="p-6 rounded-2xl bg-[#0A162E] border border-emerald-500/40 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="inline-flex items-center gap-2 text-sm md:text-base font-semibold text-emerald-400">
            <ShieldCheck className="w-5 h-5" />
            <span>LEAKAGE-FREE ONE-DATASET PIPELINE VERIFIED</span>
          </div>
          <p className="text-base md:text-[18px] text-slate-200 leading-relaxed">
            Processed <strong>{dataset.fileName}</strong> ({splitResult.trainRows.length} Train / {splitResult.testRows.length} Test,{' '}
            {canStratify ? 'Stratified' : 'Random'} split, {encodingMethod} encoding, {scalingMethod} scaling, {engineeredSpecs.length}{' '}
            engineered features). Top performer: <strong className="text-[#F2542D]">{bestModelSummary.name}</strong> ({bestModelSummary.value}).
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 shrink-0">
          {targetCol && (
            <div className="text-base font-mono text-slate-200 bg-[#070C17] border border-white/15 px-4 py-2 rounded-xl">
              Target y: <span className="text-white font-bold">{targetCol}</span>
            </div>
          )}
          <div className="text-sm text-slate-400">
            Quality Audit: {qualityAudit.emptyColumns.length} empty · {qualityAudit.constantColumns.length} constant
          </div>
        </div>
      </footer>
    </div>
  );
}
