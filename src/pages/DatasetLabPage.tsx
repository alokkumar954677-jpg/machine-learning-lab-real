import {
  AlertTriangle,
  CheckCircle2,
  FileSpreadsheet,
  LayoutDashboard,
  Loader2,
  Play,
  Plus,
  ShieldCheck,
  Trash2,
  Upload,
} from 'lucide-react';
import { useMemo, useState } from 'react';
import { EdaVisualGrid } from '../components/EdaVisualGrid';
import { ErrorAndEvalLabs } from '../components/ErrorAndEvalLabs';
import { GradientDescentVisualLab } from '../components/GradientDescentVisualLab';
import { InteractiveChartFrame } from '../components/InteractiveChartFrame';
import { MathWorkingLab } from '../components/MathWorkingLab';
import { ALL_ALGORITHMS } from '../data/algorithms';
import {
  DatasetSession,
  DEFAULT_CLASSIFICATION_ALGOS,
  DEFAULT_REGRESSION_ALGOS,
} from '../hooks/useDatasetSession';
import {
  CleaningOptions,
  EncodingMethod,
  EngineeredFeature,
  FeatureSelectionMethod,
  ScalingMethod,
  STARTER_DATASETS,
} from '../utils/datasetEngine';

const JOURNEY_STEPS = [
  '1. Upload',
  '2. Profile & Outliers',
  '3. EDA & Correlation',
  '4. Clean Data',
  '5. Feature Engineering',
  '6. Select X & y',
  '7. Split, Encode & Scale',
  '8. Understand ML Math',
  '9. Gradient Descent Lab',
  '10. Train & Compare',
  '11. Error & Eval Lab',
  '12. Final Summary',
];

interface DatasetLabPageProps {
  session: DatasetSession;
  onOpenDashboard: () => void;
}

export function DatasetLabPage({ session, onOpenDashboard }: DatasetLabPageProps) {
  const {
    stepIdx,
    setStepIdx,
    dataset,
    uploadError,
    uploadWarning,
    isLoadingUpload,
    isCustomUpload,
    excludedCols,
    toggleExcludeCol,
    applyRemovalSuggestions,
    clearExcludedCols,
    targetCol,
    setTargetCol,
    selectedFeatures,
    toggleFeature,
    selectAllFeaturesExceptTarget,
    clearSelectedFeatures,
    confirmedBinning,
    applyTargetBinning,
    clearTargetBinning,
    cleanOpts,
    setCleanOpts,
    engineeredSpecs,
    setEngineeredSpecs,
    newFeatKind,
    setNewFeatKind,
    newFeatColA,
    setNewFeatColA,
    newFeatColB,
    setNewFeatColB,
    fsMethod,
    setFsMethod,
    fsTopK,
    setFsTopK,
    fsVarianceThresh,
    setFsVarianceThresh,
    featureSelectionResult,
    applySelectedFeaturesFromFS,
    testRatio,
    setTestRatio,
    randomState,
    setRandomState,
    useStratify,
    setUseStratify,
    encodingMethod,
    setEncodingMethod,
    scalingMethod,
    setScalingMethod,
    scalingComparison,
    setChosenTask,
    selectedRegAlgos,
    selectedClsAlgos,
    toggleAlgoSelection,
    polyDegree,
    setPolyDegree,
    kmeansK,
    setKmeansK,
    setActiveEvalModelIdx,
    rawProfiles,
    dupCount,
    qualityAudit,
    classImbalance,
    outlierSummary,
    cleanedResult,
    engineeredResult,
    workingRows,
    allActiveHeaders,
    activeProfiles,
    numericCols,
    selectedFeatureCols,
    canStratify,
    splitResult,
    matrices,
    pcaPreview,
    compatibility,
    effectiveTask,
    trainedResults,
    handleFileUpload,
    loadStarter,
    handleAddFeature,
    handleAddPoly2ForTopFeatures,
  } = session;

  const [inspectOutlierCol, setInspectOutlierCol] = useState<string>('');
  const [selectedWorkingAlgoId, setSelectedWorkingAlgoId] = useState<string>('simple-linear-regression');
  const [binThresholdInput, setBinThresholdInput] = useState<string>('');
  const [binPosLabel, setBinPosLabel] = useState<string>('High');
  const [binNegLabel, setBinNegLabel] = useState<string>('Low');
  const [showBinDialog, setShowBinDialog] = useState(false);

  const rawNumericProfiles = rawProfiles.filter((p) => p.type === 'numeric');
  const activeOutlierCol =
    outlierSummary.perColumn.find((c) => c.column === inspectOutlierCol)?.column ??
    outlierSummary.perColumn[0]?.column ??
    '';
  const activeOutlierMeta = outlierSummary.perColumn.find((c) => c.column === activeOutlierCol);
  const totalMissingCells = rawProfiles.reduce((s, p) => s + p.missingCount, 0);

  const targetProfile = activeProfiles.find((p) => p.name === targetCol);
  const needsManualSelection = selectedFeatureCols.length === 0 || (isCustomUpload && targetCol === null && effectiveTask !== 'clustering');

  const workingAlgo = useMemo(
    () => ALL_ALGORITHMS.find((a) => a.id === selectedWorkingAlgoId) ?? ALL_ALGORITHMS[0],
    [selectedWorkingAlgoId],
  );

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-white/10 pb-4">
        <div className="space-y-1">
          <div className="text-xs text-[#F2542D] font-medium">
            One Active Dataset: <span className="font-mono text-white">{dataset.fileName}</span> ({dataset.rows.length} rows × {dataset.headers.length} cols) · X: <span className="font-mono text-sky-300">{selectedFeatureCols.length}</span> · y: <span className="font-mono text-emerald-300">{targetCol ?? 'None'}</span>
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white">
            One Dataset, Complete ML Laboratory
          </h1>
          <p className="text-sm text-slate-300">
            Upload one dataset and carry it cleanly through EDA, manual feature/target selection, live algorithm mathematics, error calculations, and Final ML Dashboard.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={stepIdx === 0}
            onClick={() => setStepIdx((s) => Math.max(0, s - 1))}
            className="px-3.5 py-2 rounded-lg border border-white/15 text-xs font-medium text-slate-200 hover:bg-white/5 disabled:opacity-40 cursor-pointer whitespace-nowrap shrink-0"
          >
            Previous Stage
          </button>
          <button
            type="button"
            disabled={stepIdx >= JOURNEY_STEPS.length - 1}
            onClick={() => setStepIdx((s) => Math.min(JOURNEY_STEPS.length - 1, s + 1))}
            className="px-4 py-2 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white text-xs font-semibold disabled:opacity-40 cursor-pointer whitespace-nowrap shrink-0"
          >
            Next Stage →
          </button>
          <button
            type="button"
            onClick={() => setStepIdx(8)}
            className="px-3.5 py-2 rounded-lg bg-[#0A162E] border border-[#C8A046]/50 hover:border-[#E2C068] text-[#E2C068] text-xs font-semibold cursor-pointer whitespace-nowrap shrink-0"
          >
            Gradient Descent Lab
          </button>
          <button
            type="button"
            onClick={onOpenDashboard}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-white text-[#08080A] hover:bg-slate-200 text-xs font-semibold cursor-pointer whitespace-nowrap shrink-0"
          >
            <LayoutDashboard className="w-3.5 h-3.5 text-[#F2542D]" />
            Final ML Dashboard
          </button>
        </div>
      </div>

      {/* Explicit Manual Selection Alert after custom upload */}
      {isCustomUpload && selectedFeatureCols.length === 0 && (
        <div className="p-4 rounded-xl bg-amber-950/30 border border-amber-500/40 flex flex-wrap items-center justify-between gap-3">
          <div className="text-xs text-amber-200">
            <strong className="text-amber-300">Manual Selection Required:</strong> We never auto-guess your target or input columns on upload. Select Input Features (X) and Target Column (y) in Stage 6 before training models.
          </div>
          <button
            type="button"
            onClick={() => setStepIdx(5)}
            className="px-3.5 py-1.5 rounded-lg bg-[#F2542D] text-white text-xs font-semibold cursor-pointer"
          >
            Select Features (X) &amp; Target (y) →
          </button>
        </div>
      )}

      {/* 12-Stage Progress Stepper */}
      <div className="flex flex-wrap gap-1.5 p-1.5 bg-[#121216] border border-white/10 rounded-xl">
        {JOURNEY_STEPS.map((label, idx) => (
          <button
            key={label}
            type="button"
            onClick={() => setStepIdx(idx)}
            className={`px-2.5 py-1.5 text-xs font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              stepIdx === idx
                ? 'bg-[#F2542D] text-white font-semibold'
                : idx < stepIdx
                ? 'bg-emerald-500/10 text-emerald-300 border border-emerald-500/20'
                : 'text-slate-300 hover:text-white hover:bg-white/5'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* STAGE WORKSPACE */}
      <div className="bg-[#121216] border border-white/10 rounded-xl p-5 sm:p-7 space-y-6">
        {/* STAGE 1: UPLOAD */}
        {stepIdx === 0 && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="lg:col-span-6 p-6 rounded-xl bg-[#08080A] border border-dashed border-[#F2542D]/50 flex flex-col items-center justify-center text-center space-y-4">
                <Upload className="w-8 h-8 text-[#F2542D]" />
                <div className="space-y-1">
                  <h2 className="font-display text-lg font-bold text-white">Upload Your CSV or Excel (.XLSX) Dataset</h2>
                  <p className="text-xs text-slate-400 max-w-md">
                    Stored in one shared session across EDA, Outliers, Algorithm Math, Model Comparison, and Final Dashboard. Nothing is auto-guessed after upload.
                  </p>
                </div>
                <label className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white font-semibold text-xs cursor-pointer">
                  {isLoadingUpload ? <Loader2 className="w-4 h-4 animate-spin" /> : <FileSpreadsheet className="w-4 h-4" />}
                  {isLoadingUpload ? 'Parsing Dataset…' : 'Choose .CSV or .XLSX File'}
                  <input type="file" accept=".csv,.xlsx,.xls" onChange={handleFileUpload} className="hidden" disabled={isLoadingUpload} />
                </label>
                {uploadWarning && (
                  <div className="p-3 rounded-lg bg-amber-950/40 border border-amber-500/40 text-xs text-amber-200">
                    {uploadWarning}
                  </div>
                )}
                {uploadError && (
                  <div className="p-3 rounded-lg bg-rose-950/40 border border-rose-500/40 text-xs text-rose-200">
                    {uploadError}
                  </div>
                )}
              </div>

              <div className="lg:col-span-6 space-y-3">
                <h3 className="font-display text-sm font-bold text-white">Or Load a Starter Dataset</h3>
                {STARTER_DATASETS.map((st) => (
                  <button
                    key={st.id}
                    type="button"
                    onClick={() => loadStarter(st.id)}
                    className={`w-full text-left p-4 rounded-xl border transition-colors cursor-pointer ${
                      dataset.fileName === st.data.fileName
                        ? 'bg-[#F2542D]/15 border-[#F2542D]/60'
                        : 'bg-[#08080A] border-white/10 hover:border-[#F2542D]/40'
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs font-semibold text-[#F2542D] mb-1">
                      <span>{st.title}</span>
                      {dataset.fileName === st.data.fileName && <span className="text-emerald-400">Active</span>}
                    </div>
                    <p className="text-xs text-slate-300">{st.subtitle}</p>
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-300">
                <span className="font-semibold text-white">
                  Data Preview (First 8 of {dataset.rows.length} rows · {dataset.headers.length} columns)
                </span>
                <div className="flex flex-wrap gap-4 font-mono">
                  <span className="text-amber-300">Missing cells: {totalMissingCells}</span>
                  <span className="text-amber-300">Duplicate rows: {dupCount}</span>
                  <span className="text-[#F2542D]">Outlier rows: {outlierSummary.uniqueFlaggedRows}</span>
                </div>
              </div>
              <div className="overflow-x-auto rounded-lg border border-white/10 bg-[#08080A]">
                <table className="w-full text-left text-xs font-mono tabular-nums">
                  <thead>
                    <tr className="border-b border-white/10 text-sky-300">
                      <th className="px-3 py-2.5 text-slate-500">#</th>
                      {dataset.headers.map((h) => (
                        <th key={h} className="px-3 py-2.5 whitespace-nowrap">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5">
                    {dataset.rows.slice(0, 8).map((row, idx) => (
                      <tr key={idx} className="text-slate-200">
                        <td className="px-3 py-2 text-slate-500">{idx + 1}</td>
                        {dataset.headers.map((h) => (
                          <td key={h} className="px-3 py-2 whitespace-nowrap">
                            {row[h] === null ? <span className="text-rose-400">NULL</span> : String(row[h])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* STAGE 2: PROFILE, MISSING VALUES, DUPLICATES & OUTLIERS */}
        {stepIdx === 1 && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-display text-xl font-bold text-white">
                  Stage 2: Dataset Profile, Missing Values, Duplicates &amp; Outliers
                </h2>
                <p className="text-xs text-slate-300">
                  Full statistical summary, 1.5×IQR fence audit, and |Z| &gt; 2.5 outlier audit computed from your uploaded rows.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setStepIdx(5)}
                className="px-3.5 py-2 rounded-lg bg-[#F2542D] text-white text-xs font-semibold cursor-pointer"
              >
                Go to Manual Feature &amp; Target Selection →
              </button>
            </div>

            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
              <div className="p-3.5 rounded-xl bg-[#08080A] border border-white/10">
                <div className="text-slate-400">Shape (Rows × Cols)</div>
                <div className="text-lg font-mono font-bold text-white mt-0.5">{dataset.rows.length} × {dataset.headers.length}</div>
                <div className="text-[11px] text-slate-400 mt-0.5">Active Cols: {dataset.headers.length - excludedCols.length}</div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#08080A] border border-white/10">
                <div className="text-slate-400">Missing Values</div>
                <div className={`text-lg font-mono font-bold mt-0.5 ${totalMissingCells > 0 ? 'text-amber-300' : 'text-emerald-400'}`}>
                  {totalMissingCells} cells ({qualityAudit.totalMissingPct.toFixed(1)}%)
                </div>
                <div className="text-[11px] text-slate-400 mt-0.5">Empty cols: {qualityAudit.emptyColumns.length} · Const: {qualityAudit.constantColumns.length}</div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#08080A] border border-white/10">
                <div className="text-slate-400">Exact Duplicates &amp; IDs</div>
                <div className={`text-lg font-mono font-bold mt-0.5 ${dupCount > 0 || qualityAudit.identifierColumns.length > 0 ? 'text-amber-300' : 'text-emerald-400'}`}>
                  {dupCount} dups ({qualityAudit.duplicateRowPct.toFixed(1)}%)
                </div>
                <div className="text-[11px] text-slate-400 mt-0.5">
                  ID cols: {qualityAudit.identifierColumns.length} · Inf/Mixed: {qualityAudit.infiniteColumns.length + qualityAudit.mixedTypeColumns.length}
                </div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#08080A] border border-white/10">
                <div className="text-slate-400">Outliers (IQR / Z-Score)</div>
                <div className={`text-lg font-mono font-bold mt-0.5 ${outlierSummary.uniqueFlaggedRows > 0 ? 'text-[#F2542D]' : 'text-emerald-400'}`}>
                  {outlierSummary.uniqueFlaggedRows} rows ({outlierSummary.totalFlaggedCells} flags)
                </div>
                <div className="text-[11px] text-slate-400 mt-0.5">Z&gt;3.0 extreme: {outlierSummary.zScore30FlaggedCount}</div>
              </div>
            </div>

            {/* Suggested Column Exclusions (Explicit User Confirmation — Never Auto-Dropped) */}
            {(qualityAudit.removalSuggestions.length > 0 || excludedCols.length > 0) && (
              <div className="p-4 rounded-xl bg-amber-950/20 border border-amber-500/35 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="font-display text-sm font-bold text-amber-300">
                      Column Quality Audit &amp; Explicit Removal Suggestions (Never Auto-Dropped)
                    </h3>
                    <p className="text-xs text-slate-300">
                      Confirm which empty, constant, or identifier columns to exclude from modeling. You remain in full control.
                    </p>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {qualityAudit.removalSuggestions.some((s) => s.severity === 'high' && !excludedCols.includes(s.column)) && (
                      <button
                        type="button"
                        onClick={() =>
                          applyRemovalSuggestions(
                            qualityAudit.removalSuggestions.filter((s) => s.severity === 'high').map((s) => s.column),
                          )
                        }
                        className="px-3 py-1.5 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white text-xs font-semibold cursor-pointer"
                      >
                        Exclude Flagged High-Risk Columns
                      </button>
                    )}
                    {excludedCols.length > 0 && (
                      <button
                        type="button"
                        onClick={clearExcludedCols}
                        className="px-3 py-1.5 rounded-lg bg-white/10 text-slate-200 text-xs cursor-pointer"
                      >
                        Restore All ({excludedCols.length})
                      </button>
                    )}
                  </div>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                  {qualityAudit.removalSuggestions.map((s) => {
                    const isExcl = excludedCols.includes(s.column);
                    return (
                      <div key={s.column} className="p-3 rounded-lg bg-[#08080A] border border-white/10 flex items-start justify-between gap-3 text-xs">
                        <div className="space-y-0.5 min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="font-mono font-bold text-white truncate">{s.column}</span>
                            <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 font-mono uppercase text-[10px]">
                              {s.category}
                            </span>
                          </div>
                          <p className="text-slate-400">{s.reason}</p>
                        </div>
                        <button
                          type="button"
                          disabled={s.column === targetCol}
                          onClick={() => toggleExcludeCol(s.column)}
                          className={`px-2.5 py-1 rounded font-semibold shrink-0 cursor-pointer disabled:opacity-40 ${
                            isExcl ? 'bg-emerald-600/25 text-emerald-300 border border-emerald-500/40' : 'bg-white/10 text-white hover:bg-[#F2542D]'
                          }`}
                        >
                          {s.column === targetCol ? 'Target y' : isExcl ? 'Excluded ✓' : 'Exclude'}
                        </button>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Class Imbalance Warning when Target is discrete */}
            {classImbalance && (
              <div className={`p-4 rounded-xl border text-xs space-y-2 ${
                classImbalance.severity === 'severe'
                  ? 'bg-rose-950/25 border-rose-500/40 text-rose-200'
                  : 'bg-[#08080A] border-sky-500/30 text-slate-200'
              }`}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-bold text-white">
                    Class Balance Audit for &ldquo;{classImbalance.targetCol}&rdquo; (Imbalance Ratio {classImbalance.ratio}:1)
                  </span>
                  <span className="font-mono uppercase text-sky-300">{classImbalance.severity}</span>
                </div>
                <p>{classImbalance.note}</p>
                <div className="flex flex-wrap gap-3 font-mono">
                  {classImbalance.classes.map((c) => (
                    <span key={c.label} className="px-2 py-0.5 rounded bg-white/5 border border-white/10">
                      {c.label}: {c.count} ({c.pct.toFixed(1)}%)
                    </span>
                  ))}
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {rawProfiles.map((p) => {
                const isExcl = excludedCols.includes(p.name);
                return (
                  <div key={p.name} className={`p-4 rounded-xl bg-[#08080A] border space-y-2 ${isExcl ? 'border-rose-500/30 opacity-65' : 'border-white/10'}`}>
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="font-display text-base font-bold text-white truncate">
                        {p.name}{' '}
                        {targetCol === p.name && <span className="text-xs font-normal text-emerald-400">(Target y)</span>}
                        {isExcl && <span className="text-xs font-normal text-rose-400">(Excluded)</span>}
                      </h3>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {p.isIdentifier && <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300">ID</span>}
                        {p.isConstant && <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300">CONST</span>}
                        <span className="text-xs font-mono text-sky-400 uppercase">{p.type}</span>
                      </div>
                    </div>
                    <div className="flex flex-wrap gap-2 text-xs font-mono tabular-nums text-slate-300">
                      <span className={p.missingCount > 0 ? 'text-amber-300' : ''}>Miss: {p.missingCount} ({p.missingPct.toFixed(1)}%)</span>
                      <span>·</span>
                      <span>Uniq: {p.uniqueCount}</span>
                      {p.type === 'numeric' ? (
                        <>
                          <span>·</span>
                          <span>Min/Max: {p.min?.toFixed(1)}/{p.max?.toFixed(1)}</span>
                          <span>·</span>
                          <span>Mean: {p.mean?.toFixed(2)}</span>
                          <span>·</span>
                          <span>Var: {p.variance?.toFixed(2)}</span>
                          <span>·</span>
                          <span>Skew: {p.skewness?.toFixed(2)}</span>
                          <span>·</span>
                          <span>0s: {p.zeroCount}</span>
                          <span>·</span>
                          <span className={(p.outlierCount ?? 0) > 0 ? 'text-[#F2542D] font-semibold' : ''}>
                            IQR: {p.outlierCount}
                          </span>
                          <span>·</span>
                          <span className={(p.zOutlierCount ?? 0) > 0 ? 'text-rose-400 font-semibold' : ''}>
                            |Z|&gt;2.5: {p.zOutlierCount ?? 0}
                          </span>
                        </>
                      ) : !p.isEmpty ? (
                        <>
                          <span>·</span>
                          <span>Mode: {p.mode}</span>
                        </>
                      ) : null}
                    </div>
                    <p className="text-xs text-slate-400">{p.meaningNote}</p>
                  </div>
                );
              })}
            </div>

            {rawNumericProfiles.length > 0 && (
              <div className="p-5 rounded-xl bg-[#08080A] border border-[#F2542D]/30 space-y-4">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div>
                    <h3 className="font-display text-base font-bold text-white">
                      Outlier Visualization &amp; Flagged Records (1.5×IQR + Z-Score)
                    </h3>
                    <p className="text-xs text-slate-300">
                      Outliers are flagged and explained — never removed silently. Decide how to treat them in Stage 4.
                    </p>
                  </div>
                  <select
                    value={activeOutlierCol}
                    onChange={(e) => setInspectOutlierCol(e.target.value)}
                    className="px-3 py-1.5 rounded-lg bg-[#121216] border border-white/15 text-xs text-white"
                  >
                    {outlierSummary.perColumn.map((c) => (
                      <option key={c.column} value={c.column}>
                        Inspect: {c.column} (IQR={c.iqrCount}, Z={c.zCount})
                      </option>
                    ))}
                  </select>
                </div>

                {activeOutlierMeta && (() => {
                  const vals = dataset.rows
                    .map((r, idx) => ({ val: Number(r[activeOutlierCol]), rowNumber: idx + 1 }))
                    .filter((item) => Number.isFinite(item.val));
                  const minV = Math.min(...vals.map((v) => v.val), activeOutlierMeta.lowFence);
                  const maxV = Math.max(...vals.map((v) => v.val), activeOutlierMeta.highFence);
                  const span = maxV - minV || 1;
                  const mapX = (v: number) => 35 + ((v - minV) / span) * 430;
                  return (
                    <svg viewBox="0 0 500 115" className="w-full h-auto bg-[#121216] rounded-lg border border-white/10">
                      <rect
                        x={mapX(activeOutlierMeta.lowFence)}
                        y="18"
                        width={Math.max(4, mapX(activeOutlierMeta.highFence) - mapX(activeOutlierMeta.lowFence))}
                        height="58"
                        fill="rgba(56, 189, 248, 0.08)"
                        stroke="#38bdf8"
                        strokeDasharray="3 3"
                      />
                      <rect
                        x={mapX(activeOutlierMeta.q1)}
                        y="32"
                        width={Math.max(4, mapX(activeOutlierMeta.q3) - mapX(activeOutlierMeta.q1))}
                        height="30"
                        fill="rgba(16, 185, 129, 0.25)"
                        stroke="#10b981"
                        strokeWidth="1.5"
                      />
                      <line x1={mapX(activeOutlierMeta.median)} y1="30" x2={mapX(activeOutlierMeta.median)} y2="64" stroke="#fff" strokeWidth="2" />
                      {vals.map((item, i) => {
                        const z = Math.abs((item.val - activeOutlierMeta.mean) / (activeOutlierMeta.std || 1));
                        const isOut = item.val < activeOutlierMeta.lowFence || item.val > activeOutlierMeta.highFence || z > 2.5;
                        return (
                          <circle
                            key={i}
                            cx={mapX(item.val)}
                            cy={47 + ((i % 3) - 1) * 7}
                            r={isOut ? 5.2 : 3.2}
                            fill={isOut ? '#F2542D' : '#38bdf8'}
                            stroke="#08080A"
                          />
                        );
                      })}
                      <text x="250" y="98" fill="#94a3b8" fontSize="9.5" textAnchor="middle">
                        IQR Fences: [{activeOutlierMeta.lowFence.toFixed(2)}, {activeOutlierMeta.highFence.toFixed(2)}] | Coral = Flagged Outliers
                      </text>
                    </svg>
                  );
                })()}

                {outlierSummary.records.length > 0 && (
                  <div className="overflow-x-auto rounded-lg border border-white/10">
                    <table className="w-full text-left text-xs font-mono tabular-nums">
                      <thead>
                        <tr className="border-b border-white/10 text-slate-400">
                          <th className="px-3 py-2">Row #</th>
                          <th className="px-3 py-2">Column</th>
                          <th className="px-3 py-2">Value</th>
                          <th className="px-3 py-2">Z-Score</th>
                          <th className="px-3 py-2">IQR Flag</th>
                          <th className="px-3 py-2">|Z|&gt;2.5 Flag</th>
                          <th className="px-3 py-2">Reason</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/5 text-slate-200">
                        {outlierSummary.records.slice(0, 12).map((rec, i) => (
                          <tr key={i}>
                            <td className="px-3 py-2 text-[#F2542D]">#{rec.rowIndex}</td>
                            <td className="px-3 py-2 font-sans text-white">{rec.column}</td>
                            <td className="px-3 py-2 font-bold">{rec.value.toFixed(2)}</td>
                            <td className="px-3 py-2">{rec.zScore.toFixed(2)}</td>
                            <td className="px-3 py-2">{rec.iqrFlag ? <span className="text-[#F2542D]">YES</span> : 'No'}</td>
                            <td className="px-3 py-2">{rec.zFlag ? <span className="text-rose-400">YES</span> : 'No'}</td>
                            <td className="px-3 py-2 font-sans text-slate-400">{rec.reason}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* STAGE 3: EDA & CORRELATION */}
        {stepIdx === 2 && (
          <div className="space-y-4">
            <div>
              <h2 className="font-display text-xl font-bold text-white">
                Stage 3: Exploratory Data Analysis &amp; Multi-Method Correlation
              </h2>
              <p className="text-xs text-slate-300">
                Missing value bars, histograms, category bars, scatterplots, numeric boxplots, pairplot matrix, and Pearson / Spearman / Kendall correlations.
              </p>
            </div>
            <EdaVisualGrid session={session} />
          </div>
        )}

        {/* STAGE 4: DATA CLEANING */}
        {stepIdx === 3 && (
          <div className="space-y-5">
            <div>
              <h2 className="font-display text-xl font-bold text-white">Stage 4: Data Cleaning &amp; Outlier Treatment</h2>
              <p className="text-xs text-slate-300">
                Select duplicate removal, imputation, and outlier handling (Keep, Cap IQR, Remove IQR, Cap Z-score, Remove Z-score, or Log1p Transform).
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <label className="p-3 rounded-lg bg-[#08080A] border border-white/10 text-xs text-slate-200 flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={cleanOpts.dropDuplicates}
                  onChange={(e) => setCleanOpts((o) => ({ ...o, dropDuplicates: e.target.checked }))}
                  className="accent-[#F2542D]"
                />
                <span>Drop Exact Duplicates ({dupCount} found)</span>
              </label>

              <label className="p-3 rounded-lg bg-[#08080A] border border-white/10 text-xs text-slate-300 space-y-1">
                <span>Numeric Missing Imputation</span>
                <select
                  value={cleanOpts.numericImputation}
                  onChange={(e) => setCleanOpts((o) => ({ ...o, numericImputation: e.target.value as CleaningOptions['numericImputation'] }))}
                  className="w-full px-2 py-1 rounded bg-[#121216] border border-white/15 text-white"
                >
                  <option value="median">Median (Outlier-safe)</option>
                  <option value="mean">Mean</option>
                  <option value="drop">Drop Rows</option>
                </select>
              </label>

              <label className="p-3 rounded-lg bg-[#08080A] border border-white/10 text-xs text-slate-300 space-y-1">
                <span>Categorical Missing Imputation</span>
                <select
                  value={cleanOpts.categoricalImputation}
                  onChange={(e) => setCleanOpts((o) => ({ ...o, categoricalImputation: e.target.value as CleaningOptions['categoricalImputation'] }))}
                  className="w-full px-2 py-1 rounded bg-[#121216] border border-white/15 text-white"
                >
                  <option value="mode">Mode (Most Frequent)</option>
                  <option value="drop">Drop Rows</option>
                </select>
              </label>

              <label className="p-3 rounded-lg bg-[#08080A] border border-[#F2542D]/40 text-xs text-slate-300 space-y-1">
                <span className="text-[#F2542D] font-semibold">Outlier Treatment ({outlierSummary.uniqueFlaggedRows} rows)</span>
                <select
                  value={cleanOpts.outlierStrategy}
                  onChange={(e) => setCleanOpts((o) => ({ ...o, outlierStrategy: e.target.value as CleaningOptions['outlierStrategy'] }))}
                  className="w-full px-2 py-1 rounded bg-[#121216] border border-white/15 text-white"
                >
                  <option value="none">Keep Outliers As-Is (Default)</option>
                  <option value="cap-iqr">Cap Outliers (Winsorize 1.5×IQR)</option>
                  <option value="remove-iqr">Remove Rows Outside 1.5×IQR</option>
                  <option value="cap-zscore">Cap Outliers (|Z| ≤ 2.5)</option>
                  <option value="remove-zscore">Remove Rows with |Z| &gt; 2.5</option>
                  <option value="log1p-outliers">Log Transform log1p(x) Skewed Tails</option>
                </select>
              </label>
            </div>

            <div className="p-4 rounded-xl bg-emerald-950/20 border border-emerald-500/30 space-y-2 text-xs text-emerald-200">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="inline-flex items-center gap-1.5 font-semibold text-emerald-400">
                  <ShieldCheck className="w-4 h-4" />
                  <span>Leakage-Free Cleaning Order: Deduplicate → Split ({splitResult.trainRows.length} Train / {splitResult.testRows.length} Test) → Fit Statistics on Train Only</span>
                </div>
                <span className="font-mono text-white">Rows: {dataset.rows.length} → {cleanedResult.cleanedRows.length}</span>
              </div>
              {cleanedResult.log.map((line, i) => <div key={i}>• {line}</div>)}
              {cleanedResult.fittedParams.length > 0 && (
                <div className="pt-2 overflow-x-auto">
                  <table className="w-full text-left text-[11px] font-mono tabular-nums border-t border-emerald-500/20">
                    <thead>
                      <tr className="text-emerald-300">
                        <th className="py-1.5 pr-3">Column</th>
                        <th className="py-1.5 pr-3">Operation</th>
                        <th className="py-1.5">Parameter Learned Strictly on Train</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/5 text-slate-200">
                      {cleanedResult.fittedParams.slice(0, 10).map((fp, i) => (
                        <tr key={i}>
                          <td className="py-1 pr-3">{fp.column}</td>
                          <td className="py-1 pr-3">{fp.action}</td>
                          <td className="py-1 text-sky-300">{fp.learnedOnTrain}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="p-3 rounded-xl bg-[#08080A] border border-white/10 overflow-x-auto space-y-2">
                <div className="text-xs font-semibold text-rose-300">Original DataFrame ({dataset.rows.length} rows)</div>
                <table className="w-full text-left text-xs font-mono tabular-nums">
                  <thead>
                    <tr className="border-b border-white/10 text-slate-400">
                      {dataset.headers.slice(0, 6).map((h) => <th key={h} className="py-1.5 pr-2 whitespace-nowrap">{h}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {dataset.rows.slice(0, 5).map((r, i) => (
                      <tr key={i} className="border-b border-white/5 text-slate-300">
                        {dataset.headers.slice(0, 6).map((h) => (
                          <td key={h} className="py-1.5 pr-2 whitespace-nowrap">{r[h] === null ? <span className="text-rose-400">NULL</span> : String(r[h])}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="p-3 rounded-xl bg-[#08080A] border border-white/10 overflow-x-auto space-y-2">
                <div className="text-xs font-semibold text-emerald-300">After Selected Cleaning ({cleanedResult.cleanedRows.length} rows)</div>
                <table className="w-full text-left text-xs font-mono tabular-nums">
                  <thead>
                    <tr className="border-b border-white/10 text-slate-400">
                      {dataset.headers.slice(0, 6).map((h) => <th key={h} className="py-1.5 pr-2 whitespace-nowrap">{h}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {cleanedResult.cleanedRows.slice(0, 5).map((r, i) => (
                      <tr key={i} className="border-b border-white/5 text-slate-200">
                        {dataset.headers.slice(0, 6).map((h) => (
                          <td key={h} className="py-1.5 pr-2 whitespace-nowrap">{String(r[h])}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* STAGE 5: FEATURE ENGINEERING, SELECTION & SCALING COMPARISON */}
        {stepIdx === 4 && (
          <div className="space-y-5">
            <div>
              <h2 className="font-display text-xl font-bold text-white">Stage 5: Feature Engineering, Selection &amp; Scaling Lab</h2>
              <p className="text-xs text-slate-300">
                Create non-linear/polynomial features (learned cleanly without modifying raw columns), run train-only Feature Selection, and compare Scalers.
              </p>
            </div>

            {numericCols.length >= 1 && (
              <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 flex flex-wrap items-end gap-3">
                <label className="text-xs text-slate-300 space-y-1">
                  <span>Operation</span>
                  <select value={newFeatKind} onChange={(e) => setNewFeatKind(e.target.value as EngineeredFeature['kind'])} className="block px-3 py-1.5 rounded bg-[#121216] border border-white/15 text-white">
                    <option value="ratio">Ratio (Col A / Col B)</option>
                    <option value="product">Interaction Product (A × B)</option>
                    <option value="difference">Difference (A − B)</option>
                    <option value="log1p">Log Transform log1p(A)</option>
                    <option value="poly2">Polynomial Square (A²)</option>
                    <option value="binning">Quantile Binning (4 Train Bins)</option>
                  </select>
                </label>

                <label className="text-xs text-slate-300 space-y-1">
                  <span>Column A</span>
                  <select value={newFeatColA || numericCols[0]} onChange={(e) => setNewFeatColA(e.target.value)} className="block px-3 py-1.5 rounded bg-[#121216] border border-white/15 text-white">
                    {numericCols.map((c) => <option key={c} value={c}>{c}</option>)}
                  </select>
                </label>

                {newFeatKind !== 'log1p' && newFeatKind !== 'poly2' && newFeatKind !== 'binning' && (
                  <label className="text-xs text-slate-300 space-y-1">
                    <span>Column B</span>
                    <select value={newFeatColB || numericCols[1] || numericCols[0]} onChange={(e) => setNewFeatColB(e.target.value)} className="block px-3 py-1.5 rounded bg-[#121216] border border-white/15 text-white">
                      {numericCols.map((c) => <option key={c} value={c}>{c}</option>)}
                    </select>
                  </label>
                )}

                <button
                  type="button"
                  onClick={handleAddFeature}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white text-xs font-semibold cursor-pointer"
                >
                  <Plus className="w-4 h-4" />
                  Create Feature
                </button>

                <button
                  type="button"
                  onClick={handleAddPoly2ForTopFeatures}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-white/10 hover:bg-white/15 text-white text-xs font-medium cursor-pointer"
                >
                  + Add X² Polynomials
                </button>
              </div>
            )}

            {engineeredSpecs.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {engineeredSpecs.map((sp) => (
                  <div key={sp.id} className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-emerald-950/30 border border-emerald-500/40 text-xs text-emerald-200 font-mono">
                    <span>{sp.name}</span>
                    <button
                      type="button"
                      onClick={() => setEngineeredSpecs((prev) => prev.filter((x) => x.id !== sp.id))}
                      className="text-rose-400 hover:text-rose-300 cursor-pointer"
                      aria-label={`Remove ${sp.name}`}
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}

            {/* Train-Only Feature Selection Lab */}
            <div className="p-4 rounded-xl bg-[#08080A] border border-sky-500/30 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="font-display text-sm font-bold text-white">
                    Train-Only Feature Selection Lab (Zero Test Leakage)
                  </h3>
                  <p className="text-xs text-slate-400">
                    Rank numeric features strictly on the {splitResult.trainRows.length} training rows using Correlation, Variance, ANOVA F, Chi-Square, RFE, or Lasso L1.
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <select
                    value={fsMethod}
                    onChange={(e) => setFsMethod(e.target.value as FeatureSelectionMethod | 'none')}
                    className="px-2.5 py-1.5 rounded bg-[#121216] border border-white/15 text-white"
                  >
                    <option value="none">Feature Selection: Off</option>
                    <option value="correlation">Pearson Correlation |r|</option>
                    <option value="anova">ANOVA F-Test</option>
                    <option value="chi2">Chi-Square (χ² Non-Negative)</option>
                    <option value="variance">Variance Threshold</option>
                    <option value="rfe">Recursive Feature Elimination (RFE)</option>
                    <option value="lasso">Lasso (L1 Sparsity)</option>
                  </select>
                  {fsMethod !== 'none' && fsMethod !== 'variance' && (
                    <label className="flex items-center gap-1.5 text-slate-300">
                      <span>Top K:</span>
                      <input
                        type="number"
                        min={1}
                        max={Math.max(1, numericCols.length)}
                        value={fsTopK}
                        onChange={(e) => setFsTopK(Math.max(1, Number(e.target.value) || 1))}
                        className="w-14 px-2 py-1 rounded bg-[#121216] border border-white/15 text-white font-mono"
                      />
                    </label>
                  )}
                  {fsMethod === 'variance' && (
                    <label className="flex items-center gap-1.5 text-slate-300">
                      <span>Var ≥</span>
                      <input
                        type="number"
                        step="0.01"
                        min={0}
                        value={fsVarianceThresh}
                        onChange={(e) => setFsVarianceThresh(Math.max(0, Number(e.target.value) || 0))}
                        className="w-20 px-2 py-1 rounded bg-[#121216] border border-white/15 text-white font-mono"
                      />
                    </label>
                  )}
                </div>
              </div>

              {featureSelectionResult && (
                <div className="space-y-2.5">
                  <div className={`p-3 rounded-lg border text-xs flex flex-wrap items-center justify-between gap-2 ${
                    featureSelectionResult.valid
                      ? 'bg-emerald-950/25 border-emerald-500/30 text-emerald-200'
                      : 'bg-amber-950/30 border-amber-500/40 text-amber-200'
                  }`}>
                    <span>{featureSelectionResult.validationMessage}</span>
                    <div className="flex items-center gap-3 font-mono">
                      <span>Before → After: <strong>{featureSelectionResult.beforeCount}</strong> → <strong>{featureSelectionResult.afterCount}</strong> features</span>
                      {featureSelectionResult.valid && (
                        <button
                          type="button"
                          onClick={applySelectedFeaturesFromFS}
                          className="px-3 py-1 rounded bg-[#F2542D] hover:bg-[#e04722] text-white font-sans font-semibold cursor-pointer"
                        >
                          Apply Selected Features to X
                        </button>
                      )}
                    </div>
                  </div>

                  {featureSelectionResult.valid && featureSelectionResult.scores.length > 0 && (
                    <div className="overflow-x-auto rounded-lg border border-white/10 bg-[#121216]">
                      <table className="w-full text-left text-xs font-mono tabular-nums">
                        <thead>
                          <tr className="border-b border-white/10 text-sky-300">
                            <th className="px-3 py-2">Feature</th>
                            <th className="px-3 py-2">Train Score</th>
                            <th className="px-3 py-2">Note</th>
                            <th className="px-3 py-2">Status</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-white/5 text-slate-200">
                          {featureSelectionResult.scores.slice(0, 12).map((sc) => (
                            <tr key={sc.feature}>
                              <td className="px-3 py-1.5 font-semibold text-white">{sc.feature}</td>
                              <td className="px-3 py-1.5">{sc.score.toFixed(4)}</td>
                              <td className="px-3 py-1.5 font-sans text-slate-400">{sc.secondaryNote}</td>
                              <td className="px-3 py-1.5">
                                {sc.selected ? (
                                  <span className="text-emerald-400 font-semibold">KEEP</span>
                                ) : (
                                  <span className="text-slate-500">Drop</span>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Empirical Feature Scaling Comparison */}
            {scalingComparison.length > 0 && (
              <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-2 overflow-x-auto">
                <div className="text-xs font-semibold text-amber-300">
                  Live Feature Scaling Comparison (Train-Fitted on Your Active X &amp; {targetCol})
                </div>
                <table className="w-full text-left text-xs font-mono tabular-nums">
                  <thead>
                    <tr className="border-b border-white/10 text-slate-400">
                      <th className="py-1.5 pr-3">Scaler</th>
                      <th className="py-1.5 pr-3">{scalingComparison[0].metricName}</th>
                      <th className="py-1.5 pr-3">{scalingComparison[0].secondaryName}</th>
                      <th className="py-1.5">Active</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5 text-slate-200">
                    {scalingComparison.map((row) => (
                      <tr key={row.method} className={row.method === scalingMethod ? 'bg-[#F2542D]/15 text-white' : ''}>
                        <td className="py-1.5 pr-3 font-sans font-semibold">{row.label}</td>
                        <td className="py-1.5 pr-3 text-sky-300">{row.metricValue}</td>
                        <td className="py-1.5 pr-3 text-emerald-300">{row.secondaryValue}</td>
                        <td className="py-1.5">
                          {row.method === scalingMethod ? (
                            <span className="text-[#F2542D] font-semibold">Active</span>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setScalingMethod(row.method)}
                              className="text-sky-400 hover:underline font-sans cursor-pointer"
                            >
                              Use {row.label}
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <div className="p-3 rounded-xl bg-[#08080A] border border-white/10 overflow-x-auto space-y-2">
              <div className="text-xs font-semibold text-emerald-300">Feature-Engineered DataFrame ({allActiveHeaders.length} active columns)</div>
              <table className="w-full text-left text-xs font-mono tabular-nums">
                <thead>
                  <tr className="border-b border-white/10 text-slate-400">
                    {allActiveHeaders.slice(0, 7).map((h) => (
                      <th key={h} className={`py-1.5 pr-2 whitespace-nowrap ${engineeredResult.headersAdded.includes(h) ? 'text-[#F2542D]' : ''}`}>
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {workingRows.slice(0, 5).map((r, i) => (
                    <tr key={i} className="border-b border-white/5 text-slate-200">
                      {allActiveHeaders.slice(0, 7).map((h) => (
                        <td key={h} className="py-1.5 pr-2 whitespace-nowrap">
                          {typeof r[h] === 'number' ? Number(r[h]).toFixed(2) : String(r[h])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* STAGE 6: DEDICATED MANUAL FEATURE (X) AND TARGET (y) SELECTION */}
        {stepIdx === 5 && (
          <div className="space-y-6">
            <div>
              <h2 className="font-display text-xl font-bold text-white">
                Stage 6: Manual Feature (X) &amp; Target Column (y) Selection
              </h2>
              <p className="text-xs text-slate-300">
                Choose your input features (X) and target column (y) explicitly. Changing X or y updates all algorithms, mathematical derivations, predictions, and dashboard charts immediately.
              </p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* Input Features (X) */}
              <div className="p-5 rounded-xl bg-[#08080A] border border-white/10 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="font-display text-base font-bold text-white">1. Input Features (X)</h3>
                    <p className="text-xs text-slate-400">Select one or more predictor columns.</p>
                  </div>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={selectAllFeaturesExceptTarget}
                      className="px-2.5 py-1 rounded bg-white/10 hover:bg-white/15 text-xs text-white cursor-pointer"
                    >
                      Select All Except y
                    </button>
                    <button
                      type="button"
                      onClick={clearSelectedFeatures}
                      className="px-2.5 py-1 rounded bg-white/5 hover:bg-white/10 text-xs text-slate-300 cursor-pointer"
                    >
                      Clear X
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {allActiveHeaders.map((col) => {
                    const isTarget = col === targetCol;
                    const checked = selectedFeatures.includes(col) && !isTarget;
                    const prof = activeProfiles.find((p) => p.name === col);
                    return (
                      <label
                        key={col}
                        className={`flex items-center justify-between gap-2 px-3 py-2 rounded-lg border text-xs ${
                          isTarget
                            ? 'bg-emerald-950/20 border-emerald-500/30 text-slate-500 cursor-not-allowed'
                            : checked
                            ? 'bg-sky-500/15 border-sky-500/50 text-white cursor-pointer'
                            : 'bg-[#121216] border-white/10 text-slate-300 hover:border-white/25 cursor-pointer'
                        }`}
                      >
                        <span className="flex items-center gap-2 min-w-0">
                          <input
                            type="checkbox"
                            disabled={isTarget}
                            checked={checked}
                            onChange={() => toggleFeature(col)}
                            className="accent-[#F2542D]"
                          />
                          <span className="font-mono truncate">{col}</span>
                        </span>
                        <span className="text-[10px] font-mono text-slate-400 shrink-0">
                          {isTarget ? 'TARGET y' : prof?.isIdentifier ? 'ID ⚠' : prof?.isConstant ? 'CONST ⚠' : prof?.type ?? ''}
                        </span>
                      </label>
                    );
                  })}
                </div>

                {selectedFeatureCols.some((c) => {
                  const p = activeProfiles.find((x) => x.name === c);
                  return p?.isIdentifier || p?.isConstant || p?.isEmpty;
                }) && (
                  <div className="p-3 rounded-lg bg-amber-950/35 border border-amber-500/40 text-xs text-amber-200 flex items-start gap-2">
                    <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                    <span>
                      Warning: One or more selected X columns is flagged as a unique Identifier, Constant, or Empty column. Uncheck it or exclude it in Stage 2 to avoid ID memorization / overfitting.
                    </span>
                  </div>
                )}
              </div>

              {/* Target Column (y) + Explicit Binning Confirmation */}
              <div className="p-5 rounded-xl bg-[#08080A] border border-white/10 space-y-4">
                <div>
                  <h3 className="font-display text-base font-bold text-white">2. Target Column (y)</h3>
                  <p className="text-xs text-slate-400">
                    Pick a prediction target, or select None (Unsupervised) for Clustering &amp; PCA.
                  </p>
                </div>

                <div className="space-y-2 max-h-60 overflow-y-auto pr-1">
                  <label
                    className={`flex items-center justify-between px-3 py-2 rounded-lg border text-xs cursor-pointer ${
                      targetCol === null
                        ? 'bg-[#F2542D]/15 border-[#F2542D] text-white'
                        : 'bg-[#121216] border-white/10 text-slate-300 hover:border-white/25'
                    }`}
                  >
                    <span className="flex items-center gap-2">
                      <input
                        type="radio"
                        name="targetCol"
                        checked={targetCol === null}
                        onChange={() => setTargetCol(null)}
                        className="accent-[#F2542D]"
                      />
                      <span className="font-semibold">None (Unsupervised Clustering / PCA)</span>
                    </span>
                    <span className="text-[10px] text-slate-400">No label needed</span>
                  </label>

                  {allActiveHeaders.map((col) => {
                    const prof = activeProfiles.find((p) => p.name === col);
                    const checked = targetCol === col;
                    return (
                      <label
                        key={col}
                        className={`flex items-center justify-between px-3 py-2 rounded-lg border text-xs cursor-pointer ${
                          checked
                            ? 'bg-emerald-500/15 border-emerald-500/60 text-white'
                            : 'bg-[#121216] border-white/10 text-slate-300 hover:border-white/25'
                        }`}
                      >
                        <span className="flex items-center gap-2 min-w-0">
                          <input
                            type="radio"
                            name="targetCol"
                            checked={checked}
                            onChange={() => setTargetCol(col)}
                            className="accent-emerald-400"
                          />
                          <span className="font-mono truncate">{col}</span>
                        </span>
                        <span className="text-[10px] font-mono text-slate-400 shrink-0">
                          {prof?.type} · {prof?.uniqueCount} unique
                        </span>
                      </label>
                    );
                  })}
                </div>

                {/* Optional User-Confirmed Continuous Target Binning */}
                {targetProfile && targetProfile.type === 'numeric' && targetProfile.uniqueCount > 8 && !confirmedBinning && (
                  <div className="p-3.5 rounded-lg bg-[#121216] border border-amber-500/30 space-y-2.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs text-amber-300 font-semibold">
                        Want Classification on continuous &ldquo;{targetCol}&rdquo;?
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          setBinThresholdInput(String((targetProfile.median ?? 0).toFixed(2)));
                          setShowBinDialog((v) => !v);
                        }}
                        className="px-2.5 py-1 rounded bg-amber-500/20 text-amber-200 text-xs cursor-pointer"
                      >
                        {showBinDialog ? 'Cancel' : 'Convert with Threshold'}
                      </button>
                    </div>
                    {showBinDialog && (
                      <div className="space-y-2 pt-1 text-xs">
                        <p className="text-slate-400">
                          Confirm an explicit cutoff threshold to bin <strong>{targetCol}</strong> into a binary class column (never done automatically):
                        </p>
                        <div className="grid grid-cols-3 gap-2">
                          <label className="space-y-1 text-slate-300">
                            <span>Threshold ≥</span>
                            <input
                              type="number"
                              step="any"
                              value={binThresholdInput}
                              onChange={(e) => setBinThresholdInput(e.target.value)}
                              className="w-full px-2 py-1 rounded bg-[#08080A] border border-white/15 text-white font-mono"
                            />
                          </label>
                          <label className="space-y-1 text-slate-300">
                            <span>Above Label</span>
                            <input
                              type="text"
                              value={binPosLabel}
                              onChange={(e) => setBinPosLabel(e.target.value)}
                              className="w-full px-2 py-1 rounded bg-[#08080A] border border-white/15 text-white"
                            />
                          </label>
                          <label className="space-y-1 text-slate-300">
                            <span>Below Label</span>
                            <input
                              type="text"
                              value={binNegLabel}
                              onChange={(e) => setBinNegLabel(e.target.value)}
                              className="w-full px-2 py-1 rounded bg-[#08080A] border border-white/15 text-white"
                            />
                          </label>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            const th = Number(binThresholdInput);
                            if (Number.isFinite(th)) {
                              applyTargetBinning(th, binPosLabel || 'High', binNegLabel || 'Low');
                              setShowBinDialog(false);
                            }
                          }}
                          className="px-3.5 py-1.5 rounded-lg bg-[#F2542D] text-white font-semibold cursor-pointer"
                        >
                          Confirm &amp; Create Classification Target
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {confirmedBinning && (
                  <div className="p-3 rounded-lg bg-emerald-950/30 border border-emerald-500/40 flex items-center justify-between gap-2 text-xs text-emerald-200">
                    <span>
                      Confirmed binary target <strong>{confirmedBinning.derivedCol}</strong> ({confirmedBinning.sourceCol} ≥ {confirmedBinning.threshold} → {confirmedBinning.positiveLabel})
                    </span>
                    <button
                      type="button"
                      onClick={clearTargetBinning}
                      className="px-2.5 py-1 rounded bg-white/10 text-white cursor-pointer"
                    >
                      Revert
                    </button>
                  </div>
                )}
              </div>
            </div>

            {/* Dynamic Algorithm Compatibility Summary */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              {[
                { title: 'Regression', info: compatibility.regression },
                { title: 'Classification', info: compatibility.classification },
                { title: 'Clustering / PCA', info: compatibility.clustering },
              ].map((card) => (
                <div
                  key={card.title}
                  className={`p-4 rounded-xl border ${
                    card.info.supported && selectedFeatureCols.length > 0
                      ? 'bg-emerald-950/15 border-emerald-500/30'
                      : 'bg-[#08080A] border-white/10'
                  }`}
                >
                  <div className="flex items-center justify-between text-xs font-semibold mb-1">
                    <span className="text-white">{card.title}</span>
                    {card.info.supported && selectedFeatureCols.length > 0 ? (
                      <span className="text-emerald-400">Compatible</span>
                    ) : (
                      <span className="text-amber-400">Unavailable</span>
                    )}
                  </div>
                  <p className="text-xs text-slate-300">
                    {selectedFeatureCols.length === 0 ? 'Select at least 1 Input Feature (X) above.' : card.info.reason}
                  </p>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* STAGE 7: SPLIT, ENCODE, SCALE & PCA */}
        {stepIdx === 6 && (
          <div className="space-y-5">
            <div>
              <h2 className="font-display text-xl font-bold text-white">Stage 7: Leakage-Safe Split, Encoding, Scaling &amp; PCA</h2>
              <p className="text-xs text-slate-300">
                Split BEFORE encoding/scaling so zero Test statistics leak into Training parameters.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 text-xs text-slate-300 space-y-2">
                <div>Test Split: {Math.round(testRatio * 100)}% Test ({splitResult.testRows.length}) / {Math.round((1 - testRatio) * 100)}% Train ({splitResult.trainRows.length})</div>
                <input type="range" min="0.15" max="0.40" step="0.05" value={testRatio} onChange={(e) => setTestRatio(Number(e.target.value))} className="w-full accent-[#F2542D]" />
                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <label className="inline-flex items-center gap-2 text-slate-200 cursor-pointer">
                    <input type="checkbox" checked={useStratify} onChange={(e) => setUseStratify(e.target.checked)} className="accent-[#F2542D]" />
                    <span>Stratify ({canStratify ? 'Active' : 'N/A'})</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5 text-slate-300">
                    <span>Seed:</span>
                    <select
                      value={randomState}
                      onChange={(e) => setRandomState(Number(e.target.value))}
                      className="px-2 py-0.5 rounded bg-[#121216] border border-white/15 text-white font-mono"
                    >
                      {[42, 0, 7, 123, 2026].map((seed) => (
                        <option key={seed} value={seed}>{seed}</option>
                      ))}
                    </select>
                  </label>
                </div>
              </div>

              <label className="p-4 rounded-xl bg-[#08080A] border border-white/10 text-xs text-slate-300 space-y-1">
                <span>Categorical Encoding (Fit on Train Only)</span>
                <select value={encodingMethod} onChange={(e) => setEncodingMethod(e.target.value as EncodingMethod)} className="w-full px-3 py-2 rounded bg-[#121216] border border-white/15 text-white">
                  <option value="onehot">One-Hot Encoding</option>
                  <option value="label">Label Integer Encoding</option>
                </select>
              </label>

              <label className="p-4 rounded-xl bg-[#08080A] border border-white/10 text-xs text-slate-300 space-y-1">
                <span>Numeric Scaling (Fit on Train Only)</span>
                <select value={scalingMethod} onChange={(e) => setScalingMethod(e.target.value as ScalingMethod)} className="w-full px-3 py-2 rounded bg-[#121216] border border-white/15 text-white">
                  <option value="standard">StandardScaler (Z-score)</option>
                  <option value="minmax">MinMaxScaler [0, 1]</option>
                  <option value="robust">RobustScaler (Median/IQR)</option>
                  <option value="none">None (Raw scale)</option>
                </select>
              </label>
            </div>

            {matrices.featureNames.length > 0 ? (
              <div className="space-y-4">
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 overflow-x-auto space-y-2">
                    <div className="text-xs font-semibold text-emerald-400">
                      Scaled Train Matrix ({splitResult.trainRows.length} Train × {matrices.featureNames.length} features)
                    </div>
                    <table className="w-full text-left text-xs font-mono tabular-nums">
                      <thead>
                        <tr className="border-b border-white/10 text-slate-400">
                          {matrices.featureNames.slice(0, 6).map((f) => <th key={f} className="py-1.5 pr-3 whitespace-nowrap">{f}</th>)}
                        </tr>
                      </thead>
                      <tbody>
                        {matrices.XTrain.slice(0, 4).map((row, i) => (
                          <tr key={i} className="border-b border-white/5 text-emerald-200">
                            {row.slice(0, 6).map((v, j) => <td key={j} className="py-1.5 pr-3">{v.toFixed(3)}</td>)}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {pcaPreview && (
                    <InteractiveChartFrame
                      title="2D PCA Projection (Scaled Train)"
                      subtitle={`${(pcaPreview.explainedVarianceRatio.reduce((a, b) => a + b, 0) * 100).toFixed(1)}% variance retained`}
                      fileNameSlug="stage7_pca_preview"
                    >
                      <svg viewBox="0 0 340 160" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                        {(() => {
                          const xs = pcaPreview.projected.map((p) => p[0] ?? 0);
                          const ys = pcaPreview.projected.map((p) => p[1] ?? 0);
                          const minX = Math.min(...xs, -1);
                          const maxX = Math.max(...xs, 1);
                          const minY = Math.min(...ys, -1);
                          const maxY = Math.max(...ys, 1);
                          return pcaPreview.projected.slice(0, 500).map((p, i) => {
                            const sx = 20 + ((p[0] - minX) / (maxX - minX || 1)) * 300;
                            const sy = 140 - (((p[1] ?? 0) - minY) / (maxY - minY || 1)) * 120;
                            return <circle key={i} cx={sx} cy={sy} r="3.6" fill="#F2542D" opacity="0.85" />;
                          });
                        })()}
                      </svg>
                    </InteractiveChartFrame>
                  )}
                </div>

                {matrices.scalingSummary.length > 0 && (
                  <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 overflow-x-auto space-y-2">
                    <div className="text-xs font-semibold text-sky-300">
                      Fitted Scaler Parameters (Computed Strictly on Train Split &amp; Applied to Test)
                    </div>
                    <table className="w-full text-left text-xs font-mono tabular-nums">
                      <thead>
                        <tr className="border-b border-white/10 text-slate-400">
                          <th className="py-1.5 pr-3">Feature</th>
                          <th className="py-1.5 pr-3">{matrices.scalingSummary[0].param1Label}</th>
                          <th className="py-1.5">{matrices.scalingSummary[0].param2Label}</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/5 text-slate-200">
                        {matrices.scalingSummary.slice(0, 8).map((s) => (
                          <tr key={s.feature}>
                            <td className="py-1 pr-3">{s.feature}</td>
                            <td className="py-1 pr-3 text-emerald-300">{s.param1.toFixed(4)}</td>
                            <td className="py-1 text-sky-300">{s.param2.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            ) : (
              <div className="p-4 rounded-xl bg-amber-950/30 border border-amber-500/40 text-xs text-amber-200">
                Select at least one Input Feature (X) in Stage 6 to build your train/test matrices.
              </div>
            )}
          </div>
        )}

        {/* STAGE 8: UNDERSTAND HOW ML ALGORITHMS WORK (EMBEDDED REAL MATHEMATICAL WORKING) */}
        {stepIdx === 7 && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 pb-4">
              <div>
                <h2 className="font-display text-xl font-bold text-white">
                  Stage 8: Understand How ML Algorithms Work (Live on Your Dataset)
                </h2>
                <p className="text-xs text-slate-300">
                  Pick any algorithm below to inspect its exact objective function, step-by-step calculations, parameter controls, and Python output on &ldquo;{dataset.fileName}&rdquo;.
                </p>
              </div>
              <select
                value={selectedWorkingAlgoId}
                onChange={(e) => setSelectedWorkingAlgoId(e.target.value)}
                className="px-3 py-2 rounded-lg bg-[#08080A] border border-white/15 text-xs text-white"
              >
                {ALL_ALGORITHMS.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.categoryLabel}: {a.name}
                  </option>
                ))}
              </select>
            </div>

            <MathWorkingLab
              session={session}
              algorithmId={workingAlgo.id}
              algorithmName={workingAlgo.name}
              category={workingAlgo.category}
              onGoToFeatureSelection={() => setStepIdx(5)}
            />
          </div>
        )}

        {/* STAGE 9: INTERACTIVE GRADIENT DESCENT VISUAL LAB */}
        {stepIdx === 8 && (
          <GradientDescentVisualLab
            session={session}
            onGoToFeatureSelection={() => setStepIdx(5)}
            onGoToPreprocessing={() => setStepIdx(3)}
          />
        )}

        {/* STAGE 10: COMPATIBLE MODEL TRAINING & COMPARISON */}
        {stepIdx === 9 && (
          <div className="space-y-5">
            <div>
              <h2 className="font-display text-xl font-bold text-white">Stage 10: Compatible Model Training &amp; Leaderboard</h2>
              <p className="text-xs text-slate-300">
                Only algorithms compatible with your selected X ({selectedFeatureCols.length} cols) and target y ({targetCol ?? 'None'}) can run.
              </p>
            </div>

            {needsManualSelection && (
              <div className="p-4 rounded-xl bg-amber-950/30 border border-amber-500/40 text-xs text-amber-200 flex items-center justify-between">
                <span>Please select Input Features (X) in Stage 6 before running models.</span>
                <button type="button" onClick={() => setStepIdx(5)} className="px-3 py-1.5 rounded bg-[#F2542D] text-white font-semibold cursor-pointer">
                  Go to Stage 6
                </button>
              </div>
            )}

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {(
                [
                  { id: 'regression', title: 'Regression Models', info: compatibility.regression },
                  { id: 'classification', title: 'Classification Models', info: compatibility.classification },
                  { id: 'clustering', title: 'Unsupervised Clustering', info: compatibility.clustering },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  disabled={!item.info.supported || selectedFeatureCols.length === 0}
                  onClick={() => setChosenTask(item.id)}
                  className={`text-left p-4 rounded-xl border transition-colors ${
                    !item.info.supported || selectedFeatureCols.length === 0
                      ? 'bg-[#08080A]/60 border-white/5 opacity-60 cursor-not-allowed'
                      : effectiveTask === item.id
                      ? 'bg-[#F2542D]/15 border-[#F2542D] cursor-pointer'
                      : 'bg-[#08080A] border-white/10 hover:border-white/30 cursor-pointer'
                  }`}
                >
                  <div className="flex items-center justify-between mb-1">
                    <span className="font-display text-sm font-bold text-white">{item.title}</span>
                    {item.info.supported ? (
                      <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                    ) : (
                      <AlertTriangle className="w-4 h-4 text-amber-400" />
                    )}
                  </div>
                  <p className="text-xs text-slate-300">{item.info.reason}</p>
                </button>
              ))}
            </div>

            {effectiveTask !== 'clustering' ? (
              <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-white">
                    Toggle Compatible {effectiveTask === 'regression' ? 'Regressors' : 'Classifiers'} to Train:
                  </span>
                  {effectiveTask === 'regression' && (
                    <label className="text-xs text-slate-300 flex items-center gap-2">
                      <span>Polynomial Degree:</span>
                      <select
                        value={polyDegree}
                        onChange={(e) => setPolyDegree(Number(e.target.value))}
                        className="px-2 py-1 rounded bg-[#121216] border border-white/15 text-white"
                      >
                        <option value={2}>2 (Quadratic)</option>
                        <option value={3}>3 (Cubic)</option>
                      </select>
                    </label>
                  )}
                </div>
                <div className="flex flex-wrap gap-2">
                  {(effectiveTask === 'regression' ? DEFAULT_REGRESSION_ALGOS : DEFAULT_CLASSIFICATION_ALGOS).map((algo) => {
                    const checked =
                      effectiveTask === 'regression'
                        ? selectedRegAlgos.includes(algo)
                        : selectedClsAlgos.includes(algo);
                    return (
                      <label
                        key={algo}
                        className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg border text-xs cursor-pointer ${
                          checked
                            ? 'bg-[#F2542D]/15 border-[#F2542D]/60 text-white'
                            : 'bg-[#121216] border-white/10 text-slate-400'
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleAlgoSelection(algo)}
                          className="accent-[#F2542D]"
                        />
                        <span>{algo}</span>
                      </label>
                    );
                  })}
                </div>
              </div>
            ) : (
              <label className="block text-xs text-slate-300 max-w-xs space-y-1">
                <span>K-Means Clusters K = {kmeansK}</span>
                <input type="range" min="2" max="5" step="1" value={kmeansK} onChange={(e) => setKmeansK(Number(e.target.value))} className="w-full accent-[#F2542D]" />
              </label>
            )}

            {trainedResults.length > 0 && (
              <div className="overflow-x-auto rounded-xl border border-white/10 bg-[#08080A]">
                <table className="w-full text-left text-xs font-mono tabular-nums">
                  <thead>
                    <tr className="border-b border-white/10 text-sky-300">
                      <th className="px-4 py-3">Model</th>
                      <th className="px-4 py-3">Time</th>
                      {effectiveTask === 'regression' && (
                        <>
                          <th className="px-4 py-3">MAE</th>
                          <th className="px-4 py-3">MSE</th>
                          <th className="px-4 py-3">RMSE</th>
                          <th className="px-4 py-3">R²</th>
                        </>
                      )}
                      {effectiveTask === 'classification' && (
                        <>
                          <th className="px-4 py-3">Accuracy</th>
                          <th className="px-4 py-3">Precision</th>
                          <th className="px-4 py-3">Recall</th>
                          <th className="px-4 py-3">F1</th>
                          <th className="px-4 py-3">Log Loss</th>
                        </>
                      )}
                      {effectiveTask === 'clustering' && (
                        <>
                          <th className="px-4 py-3">Inertia</th>
                          <th className="px-4 py-3">Silhouette</th>
                          <th className="px-4 py-3">Davies-Bouldin</th>
                        </>
                      )}
                      <th className="px-4 py-3">Inspect</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5">
                    {trainedResults.map((res, idx) => (
                      <tr key={res.name} className="text-slate-200">
                        <td className="px-4 py-3 font-sans font-semibold text-white">{res.name}</td>
                        <td className="px-4 py-3">{res.timeMs} ms</td>
                        {res.regMetrics && (
                          <>
                            <td className="px-4 py-3">{res.regMetrics.mae.toFixed(3)}</td>
                            <td className="px-4 py-3">{res.regMetrics.mse.toFixed(3)}</td>
                            <td className="px-4 py-3">{res.regMetrics.rmse.toFixed(3)}</td>
                            <td className="px-4 py-3 text-emerald-300 font-semibold">{res.regMetrics.r2.toFixed(4)}</td>
                          </>
                        )}
                        {res.clsMetrics && (
                          <>
                            <td className="px-4 py-3 text-emerald-300 font-semibold">{(res.clsMetrics.accuracy * 100).toFixed(1)}%</td>
                            <td className="px-4 py-3">{(res.clsMetrics.precision * 100).toFixed(1)}%</td>
                            <td className="px-4 py-3">{(res.clsMetrics.recall * 100).toFixed(1)}%</td>
                            <td className="px-4 py-3">{(res.clsMetrics.f1 * 100).toFixed(1)}%</td>
                            <td className="px-4 py-3 text-sky-300">{res.clsMetrics.logLoss?.toFixed(4) ?? '—'}</td>
                          </>
                        )}
                        {res.clustMetrics && (
                          <>
                            <td className="px-4 py-3">{res.clustMetrics.inertia.toFixed(2)}</td>
                            <td className="px-4 py-3 text-emerald-300 font-semibold">{res.clustMetrics.silhouette.toFixed(4)}</td>
                            <td className="px-4 py-3">{res.clustMetrics.daviesBouldin.toFixed(4)}</td>
                          </>
                        )}
                        <td className="px-4 py-3">
                          <button
                            type="button"
                            onClick={() => {
                              setActiveEvalModelIdx(idx);
                              setStepIdx(10);
                            }}
                            className="inline-flex items-center gap-1 text-[#F2542D] hover:underline font-sans font-medium cursor-pointer"
                          >
                            <Play className="w-3 h-3" />
                            Error Lab →
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {/* STAGE 11: REGRESSION ERROR CALCULATION LAB & CLASSIFICATION EVALUATION LAB */}
        {stepIdx === 10 && (
          <ErrorAndEvalLabs session={session} />
        )}

        {/* STAGE 12: FINAL SUMMARY & REPRODUCIBLE PYTHON */}
        {stepIdx === 11 && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-display text-xl font-bold text-white">Stage 12: Complete Learning Summary &amp; Python Pipeline</h2>
                <p className="text-xs text-slate-300">Summary of every decision applied to &ldquo;{dataset.fileName}&rdquo;.</p>
              </div>
              <button
                type="button"
                onClick={onOpenDashboard}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white text-xs font-semibold cursor-pointer"
              >
                <LayoutDashboard className="w-4 h-4" />
                Open Final ML Dashboard →
              </button>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs text-slate-200">
              <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-2">
                <div className="inline-flex items-center gap-1.5 font-semibold text-emerald-400">
                  <ShieldCheck className="w-4 h-4" />
                  <span>1. Data, Features &amp; Leakage Protection</span>
                </div>
                <ul className="space-y-1 list-disc list-inside text-slate-300">
                  <li>Rows: {dataset.rows.length} → Cleaned: {cleanedResult.cleanedRows.length}</li>
                  <li>Input Features (X): {selectedFeatureCols.join(', ') || 'None'}</li>
                  <li>Target Column (y): {targetCol ?? 'None (Unsupervised)'}</li>
                  <li>Split: {splitResult.trainRows.length} Train / {splitResult.testRows.length} Test ({canStratify ? 'Stratified' : 'Random'})</li>
                  <li>Encoding: {encodingMethod} | Scaling: {scalingMethod} (fit on Train only)</li>
                </ul>
              </div>

              <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-2">
                <div className="font-semibold text-sky-400">2. Model Performance Summary</div>
                <ul className="space-y-1 list-disc list-inside text-slate-300">
                  <li>Task executed: <strong className="text-white uppercase">{effectiveTask}</strong></li>
                  <li>Models trained: {trainedResults.length}</li>
                  {trainedResults[0]?.regMetrics && (
                    <li>
                      Top R²:{' '}
                      <strong className="text-emerald-300">
                        {Math.max(...trainedResults.map((r) => r.regMetrics?.r2 ?? -Infinity)).toFixed(4)}
                      </strong>
                    </li>
                  )}
                  {trainedResults[0]?.clsMetrics && (
                    <li>
                      Top Accuracy:{' '}
                      <strong className="text-emerald-300">
                        {(Math.max(...trainedResults.map((r) => r.clsMetrics?.accuracy ?? 0)) * 100).toFixed(1)}%
                      </strong>
                    </li>
                  )}
                </ul>
              </div>
            </div>

            <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 overflow-x-auto">
              <div className="text-xs font-semibold text-amber-400 mb-2">Exact Reproducible Leakage-Free Python Script (Explicit Train Fit → Test Transform)</div>
              <pre className="text-xs font-mono text-slate-200 leading-relaxed whitespace-pre-wrap">{`import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import ${scalingMethod === 'minmax' ? 'MinMaxScaler' : scalingMethod === 'robust' ? 'RobustScaler' : 'StandardScaler'}

df = pd.read_csv("${dataset.fileName}")${cleanOpts.dropDuplicates ? '.drop_duplicates()' : ''}${excludedCols.length > 0 ? `\ndf = df.drop(columns=${JSON.stringify(excludedCols)}, errors="ignore")` : ''}
X = df[${JSON.stringify(selectedFeatureCols)}]
${targetCol ? `y = df["${targetCol}"]\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=${testRatio}, random_state=${randomState}${canStratify ? ', stratify=y' : ''})` : `X_train, X_test = train_test_split(X, test_size=${testRatio}, random_state=${randomState})`}

# Fit numeric imputer & scaler STRICTLY on X_train before transforming X_test (zero leakage)
num_cols = X_train.select_dtypes(include="number").columns
imputer = SimpleImputer(strategy="${cleanOpts.numericImputation === 'mean' ? 'mean' : 'median'}")
X_train[num_cols] = imputer.fit_transform(X_train[num_cols])
X_test[num_cols] = imputer.transform(X_test[num_cols])
${scalingMethod !== 'none' ? `scaler = ${scalingMethod === 'minmax' ? 'MinMaxScaler' : scalingMethod === 'robust' ? 'RobustScaler' : 'StandardScaler'}()\nX_train[num_cols] = scaler.fit_transform(X_train[num_cols])\nX_test[num_cols] = scaler.transform(X_test[num_cols])` : '# Scaling disabled (raw feature magnitudes preserved)'}`}</pre>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
