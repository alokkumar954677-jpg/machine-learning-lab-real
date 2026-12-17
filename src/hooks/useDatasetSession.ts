import React, { useMemo, useState } from 'react';
import {
  analyzeClassImbalance,
  analyzeOutliers,
  applyConfirmedTargetBinning,
  applyPreSplitRowDeduplication,
  auditDatasetQuality,
  BoxPlotStats,
  ClassImbalanceReport,
  CleaningOptions,
  computeBoxPlotStats,
  computeCorrelationMatrix,
  CorrelationMethod,
  countDuplicateRows,
  DatasetQualityAudit,
  detectTaskCompatibility,
  EncodingMethod,
  EngineeredFeature,
  evaluateFeatureSelectionOnTrain,
  FeatureSelectionMethod,
  FeatureSelectionResult,
  fitCleanOnTrainAndTransform,
  fitFeatureEngineeringOnTrainAndTransform,
  fitTransformFeatures,
  OutlierAnalysisSummary,
  ParsedDataset,
  parseUploadedFile,
  profileDataset,
  ScalingMethod,
  splitTrainTest,
  STARTER_DATASETS,
  TargetBinningConfig,
} from '../utils/datasetEngine';
import {
  ClassificationMetrics,
  ClusteringMetrics,
  computeClassificationMetrics,
  computeClusteringMetrics,
  computeFeatureImportances,
  computeLearningCurve,
  computeRegressionMetrics,
  computeROCAndPRCurves,
  CurvePoint,
  FeatureImportanceItem,
  fitAdaBoostClassifier,
  fitDecisionTreeClassifier,
  fitDecisionTreeRegressor,
  fitElasticNet,
  fitGaussianNaiveBayes,
  fitGradientBoostingRegressor,
  fitLasso,
  fitLDA,
  fitLinearOrRidge,
  fitLinearSVM,
  fitLogisticRegression,
  fitPolynomialRegression,
  fitRandomForestClassifier,
  fitRandomForestRegressor,
  fitSVR,
  knnPredictClassificationProba,
  knnPredictRegression,
  LearningCurvePoint,
  LossPoint,
  RegressionMetrics,
  runKMeans,
  runPCA,
} from '../utils/mlAlgorithms';

export const DEFAULT_REGRESSION_ALGOS = [
  'Linear Regression (OLS)',
  'Polynomial Regression',
  'Ridge Regression (L2)',
  'Lasso Regression (L1)',
  'Elastic Net Regression',
  'KNN Regressor (K=3)',
  'Decision Tree Regressor',
  'Random Forest Regressor',
  'SVR (Epsilon-Support Vector)',
  'Gradient Boosting Regressor',
];

export const DEFAULT_CLASSIFICATION_ALGOS = [
  'Logistic Regression',
  'KNN Classifier (K=3)',
  'Decision Tree Classifier',
  'Random Forest Classifier',
  'Gaussian Naive Bayes',
  'Linear SVM (SGD Hinge)',
  'LDA (Discriminant Analysis)',
  'AdaBoost Classifier',
];

export interface TrainedModelResult {
  name: string;
  task: 'regression' | 'classification' | 'clustering';
  timeMs: number;
  regMetrics?: RegressionMetrics;
  clsMetrics?: ClassificationMetrics;
  clustMetrics?: ClusteringMetrics;
  predictions: (string | number)[];
  yTrueNumeric?: number[];
  yTrueLabels?: string[];
  lossHistory?: LossPoint[];
  rocCurve?: CurvePoint[];
  prCurve?: CurvePoint[];
  aucRoc?: number;
  prAuc?: number;
  positiveClass?: string;
  clusterAssignments?: number[];
  centroids?: number[][];
  elbowCurve?: { k: number; inertia: number }[];
  supportVectorCount?: number;
}

export interface ScalingComparisonRow {
  method: ScalingMethod;
  label: string;
  metricName: string;
  metricValue: number;
  secondaryName: string;
  secondaryValue: number;
}

export function useDatasetSession() {
  const initialStarter = STARTER_DATASETS[0];
  const [stepIdx, setStepIdx] = useState(0);
  const [dataset, setDataset] = useState<ParsedDataset>(initialStarter.data);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadWarning, setUploadWarning] = useState<string | null>(null);
  const [isLoadingUpload, setIsLoadingUpload] = useState(false);
  const [isCustomUpload, setIsCustomUpload] = useState(false);

  // Explicit user-confirmed column exclusions (never auto-dropped silently)
  const [excludedCols, setExcludedCols] = useState<string[]>([]);

  // Strict manual selection of Target (y) and Input Features (X)
  const [targetCol, setTargetColState] = useState<string | null>(initialStarter.recommendedTarget);
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>(
    initialStarter.data.headers.filter((h) => h !== initialStarter.recommendedTarget),
  );
  const [confirmedBinning, setConfirmedBinning] = useState<TargetBinningConfig | null>(null);

  const [cleanOpts, setCleanOpts] = useState<CleaningOptions>({
    dropDuplicates: true,
    numericImputation: 'median',
    categoricalImputation: 'mode',
    outlierStrategy: 'none',
  });

  const [engineeredSpecs, setEngineeredSpecs] = useState<EngineeredFeature[]>([]);
  const [newFeatKind, setNewFeatKind] = useState<EngineeredFeature['kind']>('ratio');
  const [newFeatColA, setNewFeatColA] = useState<string>('');
  const [newFeatColB, setNewFeatColB] = useState<string>('');

  // Train-only Feature Selection controls
  const [fsMethod, setFsMethod] = useState<FeatureSelectionMethod | 'none'>('none');
  const [fsTopK, setFsTopK] = useState<number>(5);
  const [fsVarianceThresh, setFsVarianceThresh] = useState<number>(0.01);

  const [testRatio, setTestRatio] = useState(0.25);
  const [randomState, setRandomState] = useState(42);
  const [useStratify, setUseStratify] = useState(true);

  const [encodingMethod, setEncodingMethod] = useState<EncodingMethod>('onehot');
  const [scalingMethod, setScalingMethod] = useState<ScalingMethod>('standard');

  const [edaHistCol, setEdaHistCol] = useState<string>('');
  const [edaBarCol, setEdaBarCol] = useState<string>('');
  const [edaScatterX, setEdaScatterX] = useState<string>('');
  const [edaScatterY, setEdaScatterY] = useState<string>('');
  const [correlationMethod, setCorrelationMethod] = useState<CorrelationMethod>('pearson');

  const [chosenTask, setChosenTask] = useState<'regression' | 'classification' | 'clustering'>('regression');
  const [selectedRegAlgos, setSelectedRegAlgos] = useState<string[]>(DEFAULT_REGRESSION_ALGOS);
  const [selectedClsAlgos, setSelectedClsAlgos] = useState<string[]>(DEFAULT_CLASSIFICATION_ALGOS);
  const [polyDegree, setPolyDegree] = useState<number>(2);
  const [kmeansK, setKmeansK] = useState(3);
  const [activeEvalModelIdx, setActiveEvalModelIdx] = useState(0);

  const setTargetCol = (nextTarget: string | null) => {
    setTargetColState(nextTarget);
    if (nextTarget) {
      setExcludedCols((prev) => prev.filter((c) => c !== nextTarget));
      setSelectedFeatures((prev) => prev.filter((f) => f !== nextTarget));
    }
    setActiveEvalModelIdx(0);
  };

  const toggleExcludeCol = (col: string) => {
    if (col === targetCol) return;
    setExcludedCols((prev) => {
      const next = prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col];
      if (next.includes(col)) {
        setSelectedFeatures((sf) => sf.filter((f) => f !== col));
      }
      return next;
    });
  };

  const applyRemovalSuggestions = (cols: string[]) => {
    const allowed = cols.filter((c) => c !== targetCol);
    setExcludedCols((prev) => Array.from(new Set([...prev, ...allowed])));
    setSelectedFeatures((prev) => prev.filter((f) => !allowed.includes(f)));
  };

  const clearExcludedCols = () => {
    setExcludedCols([]);
  };

  const toggleFeature = (col: string) => {
    if (col === targetCol || excludedCols.includes(col)) return;
    setSelectedFeatures((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col],
    );
  };

  // Active columns (raw excluding explicitly excluded cols, plus engineered + binned target)
  const activeBaseHeaders = useMemo(
    () => dataset.headers.filter((h) => !excludedCols.includes(h)),
    [dataset.headers, excludedCols],
  );

  // Raw profiling + full data quality audit + duplicate & outlier detection + class imbalance
  const rawProfiles = useMemo(() => profileDataset(dataset.headers, dataset.rows), [dataset]);
  const dupCount = useMemo(() => countDuplicateRows(dataset.headers, dataset.rows), [dataset]);
  const qualityAudit: DatasetQualityAudit = useMemo(
    () => auditDatasetQuality(dataset.headers, dataset.rows, rawProfiles),
    [dataset, rawProfiles],
  );
  const classImbalance: ClassImbalanceReport | null = useMemo(
    () => analyzeClassImbalance(targetCol, dataset.rows, rawProfiles),
    [targetCol, dataset.rows, rawProfiles],
  );
  const outlierSummary: OutlierAnalysisSummary = useMemo(
    () => analyzeOutliers(activeBaseHeaders, dataset.rows, rawProfiles),
    [activeBaseHeaders, dataset.rows, rawProfiles],
  );

  // STEP A: Pre-split row-level deduplication & optional explicit numeric target binning (ZERO distribution statistics computed!)
  const preSplitRows = useMemo(() => {
    const deduped = applyPreSplitRowDeduplication(activeBaseHeaders, dataset.rows, cleanOpts, targetCol);
    const binnedRows = confirmedBinning
      ? applyConfirmedTargetBinning(deduped.rows, confirmedBinning)
      : deduped.rows;
    return { rows: binnedRows, log: deduped.log };
  }, [activeBaseHeaders, dataset.rows, cleanOpts, targetCol, confirmedBinning]);

  const rawTargetProfile = rawProfiles.find((p) => p.name === targetCol);
  const canStratify = Boolean(
    useStratify &&
      targetCol &&
      (confirmedBinning?.derivedCol === targetCol ||
        (rawTargetProfile && rawTargetProfile.type !== 'numeric' && rawTargetProfile.uniqueCount <= 10)),
  );

  // STEP B: Leakage-free Train/Test Split BEFORE any statistical fitting
  const rawSplit = useMemo(
    () => splitTrainTest(preSplitRows.rows, testRatio, canStratify ? targetCol : null, randomState),
    [preSplitRows.rows, testRatio, canStratify, targetCol, randomState],
  );

  // STEP C: Fit imputation & outlier bounds STRICTLY on Train rows, then transform Train & Test
  const splitCleanHeaders = useMemo(() => {
    const cols = [...activeBaseHeaders];
    if (confirmedBinning && !cols.includes(confirmedBinning.derivedCol)) {
      cols.push(confirmedBinning.derivedCol);
    }
    return cols;
  }, [activeBaseHeaders, confirmedBinning]);

  const splitCleaned = useMemo(
    () => fitCleanOnTrainAndTransform(splitCleanHeaders, rawSplit.trainRows, rawSplit.testRows, cleanOpts, targetCol),
    [splitCleanHeaders, rawSplit, cleanOpts, targetCol],
  );

  // STEP D: Fit feature engineering (quantile binning edges etc.) STRICTLY on Train rows, transform Train & Test
  const splitEngineered = useMemo(
    () => fitFeatureEngineeringOnTrainAndTransform(splitCleaned.trainRows, splitCleaned.testRows, engineeredSpecs),
    [splitCleaned.trainRows, splitCleaned.testRows, engineeredSpecs],
  );

  const splitResult = useMemo(
    () => ({
      trainRows: splitEngineered.trainRows,
      testRows: splitEngineered.testRows,
    }),
    [splitEngineered],
  );

  // Unified summary for Stage 4 & KPIs
  const cleanedResult = useMemo(
    () => ({
      cleanedRows: [...splitCleaned.trainRows, ...splitCleaned.testRows],
      log: [...preSplitRows.log, ...splitCleaned.log],
      fittedParams: splitCleaned.fittedParams,
    }),
    [splitCleaned, preSplitRows.log],
  );

  const engineeredResult = useMemo(
    () => ({
      headersAdded: splitEngineered.headersAdded,
      rows: [...splitEngineered.trainRows, ...splitEngineered.testRows],
    }),
    [splitEngineered],
  );

  const workingRows = useMemo(
    () => [...splitEngineered.trainRows, ...splitEngineered.testRows],
    [splitEngineered],
  );

  const allActiveHeaders = useMemo(() => {
    const base = [...activeBaseHeaders, ...splitEngineered.headersAdded];
    if (confirmedBinning && !base.includes(confirmedBinning.derivedCol)) {
      base.push(confirmedBinning.derivedCol);
    }
    return base;
  }, [activeBaseHeaders, splitEngineered.headersAdded, confirmedBinning]);

  // Train-only profiles & unified active profiles
  const trainProfiles = useMemo(
    () => profileDataset(allActiveHeaders, splitResult.trainRows),
    [allActiveHeaders, splitResult.trainRows],
  );

  const activeProfiles = useMemo(
    () => profileDataset(allActiveHeaders, workingRows),
    [allActiveHeaders, workingRows],
  );

  const numericCols = useMemo(
    () => activeProfiles.filter((p) => p.type === 'numeric' && !p.isEmpty).map((p) => p.name),
    [activeProfiles],
  );

  const categoricalCols = useMemo(
    () => activeProfiles.filter((p) => p.type !== 'numeric' && !p.isEmpty).map((p) => p.name),
    [activeProfiles],
  );

  const selectAllFeaturesExceptTarget = () => {
    setSelectedFeatures(
      allActiveHeaders.filter((h) => {
        if (h === targetCol) return false;
        const prof = activeProfiles.find((p) => p.name === h);
        return !prof?.isEmpty && !prof?.isConstant;
      }),
    );
  };

  const clearSelectedFeatures = () => {
    setSelectedFeatures([]);
  };

  const histCol = numericCols.includes(edaHistCol) ? edaHistCol : numericCols[0] ?? '';
  const barCol = categoricalCols.includes(edaBarCol)
    ? edaBarCol
    : categoricalCols[0] ?? numericCols[0] ?? '';
  const scatterX = numericCols.includes(edaScatterX) ? edaScatterX : numericCols[0] ?? '';
  const scatterY = numericCols.includes(edaScatterY)
    ? edaScatterY
    : targetCol && numericCols.includes(targetCol)
    ? targetCol
    : numericCols[1] ?? numericCols[0] ?? '';

  // Strictly user-selected features (filtered to valid active columns, never targetCol or excluded)
  const selectedFeatureCols = useMemo(
    () => selectedFeatures.filter((h) => allActiveHeaders.includes(h) && h !== targetCol),
    [selectedFeatures, allActiveHeaders, targetCol],
  );

  // Train-only Feature Selection Evaluation
  const featureSelectionResult: FeatureSelectionResult | null = useMemo(() => {
    if (fsMethod === 'none') return null;
    const pool = selectedFeatureCols.length > 0 ? selectedFeatureCols : numericCols.filter((c) => c !== targetCol);
    return evaluateFeatureSelectionOnTrain(
      fsMethod,
      pool,
      splitResult.trainRows,
      targetCol,
      trainProfiles,
      fsTopK,
      fsVarianceThresh,
    );
  }, [fsMethod, selectedFeatureCols, numericCols, targetCol, splitResult.trainRows, trainProfiles, fsTopK, fsVarianceThresh]);

  const applySelectedFeaturesFromFS = () => {
    if (featureSelectionResult && featureSelectionResult.valid && featureSelectionResult.recommendedCols.length > 0) {
      setSelectedFeatures(featureSelectionResult.recommendedCols);
    }
  };

  // STEP E: Leakage-free Encoding & Scaling fit strictly on Train split
  const matrices = useMemo(
    () =>
      fitTransformFeatures(
        splitResult.trainRows,
        splitResult.testRows,
        selectedFeatureCols,
        trainProfiles,
        encodingMethod,
        scalingMethod,
      ),
    [splitResult, selectedFeatureCols, trainProfiles, encodingMethod, scalingMethod],
  );

  const pcaPreview = useMemo(() => {
    if (matrices.XTrain.length < 3 || (matrices.XTrain[0]?.length ?? 0) < 2) return null;
    return runPCA(matrices.XTrain, 2);
  }, [matrices.XTrain]);

  const compatibility = useMemo(
    () => detectTaskCompatibility(targetCol, activeProfiles, matrices.featureNames.length),
    [targetCol, activeProfiles, matrices.featureNames.length],
  );

  const effectiveTask: 'regression' | 'classification' | 'clustering' = useMemo(() => {
    if (chosenTask === 'regression' && compatibility.regression.supported) return 'regression';
    if (chosenTask === 'classification' && compatibility.classification.supported) return 'classification';
    if (chosenTask === 'clustering' && compatibility.clustering.supported) return 'clustering';
    if (compatibility.classification.supported) return 'classification';
    if (compatibility.regression.supported) return 'regression';
    return 'clustering';
  }, [chosenTask, compatibility]);

  // Empirical Feature Scaling Comparison across None / Standard / MinMax / Robust
  const scalingComparison: ScalingComparisonRow[] = useMemo(() => {
    if (
      splitResult.trainRows.length < 4 ||
      splitResult.testRows.length < 1 ||
      selectedFeatureCols.length === 0 ||
      effectiveTask === 'clustering' ||
      !targetCol
    ) {
      return [];
    }
    const methods: { method: ScalingMethod; label: string }[] = [
      { method: 'none', label: 'None (Raw)' },
      { method: 'standard', label: 'StandardScaler' },
      { method: 'minmax', label: 'MinMaxScaler' },
      { method: 'robust', label: 'RobustScaler' },
    ];
    return methods.map(({ method, label }) => {
      const m = fitTransformFeatures(
        splitResult.trainRows,
        splitResult.testRows,
        selectedFeatureCols,
        trainProfiles,
        encodingMethod,
        method,
      );
      if (effectiveTask === 'regression') {
        const ytr = splitResult.trainRows.map((r) => Number(r[targetCol]) || 0);
        const yte = splitResult.testRows.map((r) => Number(r[targetCol]) || 0);
        const fit = fitLinearOrRidge(m.XTrain, ytr, 1.0);
        const metrics = computeRegressionMetrics(yte, fit.predict(m.XTest), m.featureNames.length);
        return {
          method,
          label,
          metricName: 'Ridge RMSE',
          metricValue: Number(metrics.rmse.toFixed(4)),
          secondaryName: 'Ridge R²',
          secondaryValue: Number(metrics.r2.toFixed(4)),
        };
      }
      const ytr = splitResult.trainRows.map((r) => String(r[targetCol] ?? ''));
      const yte = splitResult.testRows.map((r) => String(r[targetCol] ?? ''));
      const fit = fitLogisticRegression(m.XTrain, ytr);
      const metrics = computeClassificationMetrics(yte, fit.predict(m.XTest), fit.predictProba(m.XTest));
      return {
        method,
        label,
        metricName: 'LogReg Acc',
        metricValue: Number((metrics.accuracy * 100).toFixed(2)),
        secondaryName: 'LogReg F1',
        secondaryValue: Number((metrics.f1 * 100).toFixed(2)),
      };
    });
  }, [splitResult, selectedFeatureCols, trainProfiles, encodingMethod, effectiveTask, targetCol]);

  // Helper runner so both Model Training and Learning Curve / Feature Importance share identical model behavior
  const getRegressionRunner = (name: string) => {
    const runners: Record<
      string,
      (Xtr: number[][], ytr: number[]) => { predict: (rows: number[][]) => number[]; lossHistory?: LossPoint[]; svCount?: number }
    > = {
      'Linear Regression (OLS)': (Xtr, ytr) => fitLinearOrRidge(Xtr, ytr, 1e-5),
      'Polynomial Regression': (Xtr, ytr) => fitPolynomialRegression(Xtr, ytr, polyDegree, 1e-2, matrices.featureNames),
      'Ridge Regression (L2)': (Xtr, ytr) => fitLinearOrRidge(Xtr, ytr, 1.0),
      'Lasso Regression (L1)': (Xtr, ytr) => fitLasso(Xtr, ytr, 0.1),
      'Elastic Net Regression': (Xtr, ytr) => fitElasticNet(Xtr, ytr, 0.1, 0.5),
      'KNN Regressor (K=3)': (Xtr, ytr) => ({ predict: (rows) => knnPredictRegression(Xtr, ytr, rows, 3) }),
      'Decision Tree Regressor': (Xtr, ytr) => fitDecisionTreeRegressor(Xtr, ytr, 4, 3),
      'Random Forest Regressor': (Xtr, ytr) => fitRandomForestRegressor(Xtr, ytr, 12, 4),
      'SVR (Epsilon-Support Vector)': (Xtr, ytr) => {
        const s = fitSVR(Xtr, ytr, 1.0, 0.1, 140);
        return { predict: s.predict, lossHistory: s.lossHistory, svCount: s.supportVectorCount };
      },
      'Gradient Boosting Regressor': (Xtr, ytr) => fitGradientBoostingRegressor(Xtr, ytr, 15, 0.15),
    };
    return runners[name] ?? runners['Linear Regression (OLS)'];
  };

  const getClassificationRunner = (name: string) => {
    const runners: Record<
      string,
      (Xtr: number[][], ytr: string[]) => {
        predict: (rows: number[][]) => string[];
        predictProba: (rows: number[][]) => Record<string, number>[];
        lossHistory?: LossPoint[];
      }
    > = {
      'Logistic Regression': (Xtr, ytr) => fitLogisticRegression(Xtr, ytr),
      'KNN Classifier (K=3)': (Xtr, ytr) => ({
        predictProba: (rows) => knnPredictClassificationProba(Xtr, ytr, rows, 3),
        predict: (rows) =>
          knnPredictClassificationProba(Xtr, ytr, rows, 3).map(
            (pm) => Object.entries(pm).sort((a, b) => b[1] - a[1])[0]?.[0] ?? ytr[0] ?? '',
          ),
      }),
      'Decision Tree Classifier': (Xtr, ytr) => fitDecisionTreeClassifier(Xtr, ytr, 4, 3),
      'Random Forest Classifier': (Xtr, ytr) => fitRandomForestClassifier(Xtr, ytr, 12, 4),
      'Gaussian Naive Bayes': (Xtr, ytr) => fitGaussianNaiveBayes(Xtr, ytr),
      'Linear SVM (SGD Hinge)': (Xtr, ytr) => fitLinearSVM(Xtr, ytr),
      'LDA (Discriminant Analysis)': (Xtr, ytr) => fitLDA(Xtr, ytr),
      'AdaBoost Classifier': (Xtr, ytr) => fitAdaBoostClassifier(Xtr, ytr, 12),
    };
    return runners[name] ?? runners['Logistic Regression'];
  };

  const trainedResults: TrainedModelResult[] = useMemo(() => {
    const Xtr = matrices.XTrain;
    const Xte = matrices.XTest;
    if (Xtr.length < 3 || (Xtr[0]?.length ?? 0) === 0 || selectedFeatureCols.length === 0) return [];

    if (effectiveTask === 'regression' && targetCol) {
      const ytr = splitResult.trainRows.map((r) => Number(r[targetCol]) || 0);
      const yte = splitResult.testRows.map((r) => Number(r[targetCol]) || 0);
      const numFeats = matrices.featureNames.length;
      const activeList =
        selectedRegAlgos.length > 0
          ? DEFAULT_REGRESSION_ALGOS.filter((n) => selectedRegAlgos.includes(n))
          : [DEFAULT_REGRESSION_ALGOS[0]];

      return activeList.map((name) => {
        const t0 = performance.now();
        const fit = getRegressionRunner(name)(Xtr, ytr);
        const preds = fit.predict(Xte);
        const t1 = performance.now();
        return {
          name,
          task: 'regression' as const,
          timeMs: Math.max(0.2, Number((t1 - t0).toFixed(2))),
          regMetrics: computeRegressionMetrics(yte, preds, numFeats),
          predictions: preds.map((v) => Number(v.toFixed(3))),
          yTrueNumeric: yte,
          lossHistory: fit.lossHistory,
          supportVectorCount: fit.svCount,
        };
      });
    }

    if (effectiveTask === 'classification' && targetCol) {
      const ytr = splitResult.trainRows.map((r) => String(r[targetCol] ?? ''));
      const yte = splitResult.testRows.map((r) => String(r[targetCol] ?? ''));
      const activeList =
        selectedClsAlgos.length > 0
          ? DEFAULT_CLASSIFICATION_ALGOS.filter((n) => selectedClsAlgos.includes(n))
          : [DEFAULT_CLASSIFICATION_ALGOS[0]];

      return activeList.map((name) => {
        const t0 = performance.now();
        const fit = getClassificationRunner(name)(Xtr, ytr);
        const preds = fit.predict(Xte);
        const probas = fit.predictProba(Xte);
        const t1 = performance.now();
        const clsMetrics = computeClassificationMetrics(yte, preds, probas);
        const curves = computeROCAndPRCurves(yte, probas);
        return {
          name,
          task: 'classification' as const,
          timeMs: Math.max(0.2, Number((t1 - t0).toFixed(2))),
          clsMetrics,
          predictions: preds,
          yTrueLabels: yte,
          lossHistory: fit.lossHistory,
          rocCurve: curves.rocCurve,
          prCurve: curves.prCurve,
          aucRoc: curves.aucRoc,
          prAuc: curves.prAuc,
          positiveClass: curves.positiveClass,
        };
      });
    }

    // Clustering (uses XTrain + computes real Elbow Inertia Curve for K=1..6)
    const t0 = performance.now();
    const km = runKMeans(Xtr, kmeansK, 20);
    const t1 = performance.now();
    const cm = computeClusteringMetrics(Xtr, km.assignments);
    const maxK = Math.min(6, Xtr.length);
    const elbowCurve = Array.from({ length: maxK }, (_, idx) => {
      const kVal = idx + 1;
      const run = runKMeans(Xtr, kVal, 15);
      return { k: kVal, inertia: Number(run.inertia.toFixed(2)) };
    });

    return [
      {
        name: `K-Means Clustering (K=${kmeansK})`,
        task: 'clustering' as const,
        timeMs: Math.max(0.2, Number((t1 - t0).toFixed(2))),
        clustMetrics: cm,
        predictions: km.assignments.map((a) => `Cluster ${a}`),
        clusterAssignments: km.assignments,
        centroids: km.centroids,
        elbowCurve,
        lossHistory: km.history.map((h, i) => ({ iter: i + 1, cost: Number(h.inertia.toFixed(3)) })),
      },
    ];
  }, [
    matrices,
    selectedFeatureCols.length,
    effectiveTask,
    targetCol,
    splitResult,
    selectedRegAlgos,
    selectedClsAlgos,
    polyDegree,
    kmeansK,
  ]);

  const evalModel = trainedResults[Math.min(activeEvalModelIdx, Math.max(0, trainedResults.length - 1))];

  // Permutation Feature Importance + Real Learning Curve for the active inspected model
  const evalModelDiagnostics: {
    featureImportances: FeatureImportanceItem[];
    learningCurve: LearningCurvePoint[];
  } = useMemo(() => {
    if (!evalModel || matrices.XTest.length < 3 || matrices.featureNames.length === 0 || !targetCol || effectiveTask === 'clustering') {
      return { featureImportances: [], learningCurve: [] };
    }
    if (effectiveTask === 'regression') {
      const ytr = splitResult.trainRows.map((r) => Number(r[targetCol]) || 0);
      const yte = splitResult.testRows.map((r) => Number(r[targetCol]) || 0);
      const runner = getRegressionRunner(evalModel.name);
      const fitted = runner(matrices.XTrain, ytr);
      const featureImportances = computeFeatureImportances(
        matrices.featureNames,
        matrices.XTest,
        'regression',
        fitted.predict,
        yte,
        null,
        null,
      );
      const learningCurve = computeLearningCurve(
        [0.25, 0.5, 0.75, 1.0],
        matrices.XTrain,
        matrices.XTest,
        'regression',
        ytr,
        yte,
        null,
        null,
        (Xs, ys) => runner(Xs, ys).predict,
      );
      return { featureImportances, learningCurve };
    }
    const ytr = splitResult.trainRows.map((r) => String(r[targetCol] ?? ''));
    const yte = splitResult.testRows.map((r) => String(r[targetCol] ?? ''));
    const runner = getClassificationRunner(evalModel.name);
    const fitted = runner(matrices.XTrain, ytr);
    const featureImportances = computeFeatureImportances(
      matrices.featureNames,
      matrices.XTest,
      'classification',
      null,
      null,
      fitted.predict,
      yte,
    );
    const learningCurve = computeLearningCurve(
      [0.25, 0.5, 0.75, 1.0],
      matrices.XTrain,
      matrices.XTest,
      'classification',
      null,
      null,
      ytr,
      yte,
      undefined,
      (Xs, ys) => runner(Xs, ys).predict,
    );
    return { featureImportances, learningCurve };
  }, [evalModel?.name, matrices, splitResult, targetCol, effectiveTask, polyDegree]);

  const corrNumericCols = useMemo(() => numericCols.slice(0, 10), [numericCols]);
  const corrMatrix = useMemo(
    () => computeCorrelationMatrix(corrNumericCols, workingRows, correlationMethod),
    [corrNumericCols, workingRows, correlationMethod],
  );

  const boxPlots: BoxPlotStats[] = useMemo(() => {
    const selectedNumCols = selectedFeatureCols.filter((c) => numericCols.includes(c));
    const colsToPlot = selectedNumCols.length > 0 ? selectedNumCols : numericCols;
    return colsToPlot
      .slice(0, 6)
      .map((col) => computeBoxPlotStats(col, workingRows))
      .filter((b): b is BoxPlotStats => b !== null);
  }, [selectedFeatureCols, numericCols, workingRows]);

  const histBins = useMemo(() => {
    if (!histCol) return [];
    const vals = workingRows.map((r) => Number(r[histCol])).filter((v) => Number.isFinite(v));
    if (vals.length === 0) return [];
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const bins = 10;
    const width = (max - min || 1) / bins;
    const counts = Array(bins).fill(0);
    vals.forEach((v) => {
      const idx = Math.min(bins - 1, Math.floor((v - min) / width));
      counts[idx]++;
    });
    const maxCount = Math.max(...counts, 1);
    return counts.map((count, i) => ({
      xStart: min + i * width,
      xEnd: min + (i + 1) * width,
      xMid: min + (i + 0.5) * width,
      range: `${(min + i * width).toFixed(1)}–${(min + (i + 1) * width).toFixed(1)}`,
      count,
      pct: (count / maxCount) * 100,
    }));
  }, [histCol, workingRows]);

  const barStats = useMemo(() => {
    if (!barCol) return [];
    const counts: Record<string, number> = {};
    workingRows.forEach((r) => {
      const k = r[barCol] === null || r[barCol] === undefined ? 'Missing' : String(r[barCol]);
      counts[k] = (counts[k] || 0) + 1;
    });
    const entries = Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 10);
    const maxC = Math.max(...entries.map((e) => e[1]), 1);
    return entries.map(([label, count]) => ({
      label,
      count,
      pct: (count / maxC) * 100,
    }));
  }, [barCol, workingRows]);

  const applyTargetBinning = (threshold: number, positiveLabel = 'High', negativeLabel = 'Low') => {
    if (!targetCol) return;
    const derivedCol = `binned_${targetCol}`;
    setConfirmedBinning({
      sourceCol: targetCol,
      threshold,
      positiveLabel,
      negativeLabel,
      derivedCol,
    });
    setTargetColState(derivedCol);
    setSelectedFeatures((prev) => prev.filter((f) => f !== targetCol && f !== derivedCol));
    setChosenTask('classification');
    setActiveEvalModelIdx(0);
  };

  const clearTargetBinning = () => {
    const prevSource = confirmedBinning?.sourceCol ?? null;
    setConfirmedBinning(null);
    if (prevSource && dataset.headers.includes(prevSource)) {
      setTargetColState(prevSource);
    }
  };

  // STRICT: On custom CSV/XLSX upload, NEVER auto-select first or last column as target,
  // and NEVER silently drop columns or assume X features automatically!
  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadError(null);
    setUploadWarning(null);
    setIsLoadingUpload(true);
    try {
      const parsed = await parseUploadedFile(file);
      const profs = profileDataset(parsed.headers, parsed.rows);
      const warnings: string[] = [];
      if (parsed.truncated && parsed.totalRowsInFile) {
        warnings.push(`Loaded first 10,000 of ${parsed.totalRowsInFile.toLocaleString()} rows for responsive in-browser training.`);
      }
      if ((parsed.unnamedHeaderCount ?? 0) > 0) {
        warnings.push(`Detected ${parsed.unnamedHeaderCount} blank header column(s) (named Unnamed_*) — inspect Stage 2 Quality Audit to confirm exclusion.`);
      }
      setUploadWarning(warnings.length > 0 ? warnings.join(' ') : null);
      setDataset(parsed);
      setIsCustomUpload(true);
      setExcludedCols([]);
      setTargetColState(null);
      setSelectedFeatures([]);
      setConfirmedBinning(null);
      setEngineeredSpecs([]);
      setFsMethod('none');
      setEdaHistCol(profs.find((p) => p.type === 'numeric' && !p.isEmpty)?.name ?? '');
      setActiveEvalModelIdx(0);
      setStepIdx(1);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Unable to load dataset.');
    } finally {
      setIsLoadingUpload(false);
    }
  };

  const loadStarter = (id: string) => {
    const found = STARTER_DATASETS.find((s) => s.id === id);
    if (!found) return;
    setUploadError(null);
    setUploadWarning(null);
    setIsCustomUpload(false);
    setExcludedCols([]);
    setDataset(found.data);
    setConfirmedBinning(null);
    setTargetColState(found.recommendedTarget);
    setSelectedFeatures(found.data.headers.filter((h) => h !== found.recommendedTarget));
    setEngineeredSpecs([]);
    setFsMethod('none');
    setActiveEvalModelIdx(0);
    if (found.recommendedTarget === null) setChosenTask('clustering');
    else if (found.id === 'student-placement') setChosenTask('classification');
    else setChosenTask('regression');
    setStepIdx(1);
  };

  const handleAddFeature = () => {
    const colA = newFeatColA || numericCols[0];
    const colB = newFeatColB || numericCols[1] || numericCols[0];
    if (!colA) return;
    const name =
      newFeatKind === 'log1p'
        ? `log1p_${colA}`
        : newFeatKind === 'poly2'
        ? `${colA}_sq`
        : newFeatKind === 'binning'
        ? `${colA}_qbin4`
        : `${colA}_${newFeatKind}_${colB}`;
    if (allActiveHeaders.includes(name)) return;
    setEngineeredSpecs((prev) => [
      ...prev,
      {
        id: `${Date.now()}`,
        name,
        kind: newFeatKind,
        colA,
        colB: newFeatKind === 'log1p' || newFeatKind === 'poly2' || newFeatKind === 'binning' ? undefined : colB,
        bins: newFeatKind === 'binning' ? 4 : undefined,
      },
    ]);
    setSelectedFeatures((prev) => (prev.includes(name) ? prev : [...prev, name]));
  };

  const handleAddPoly2ForTopFeatures = () => {
    const candidates = (selectedFeatureCols.filter((c) => numericCols.includes(c)).length > 0
      ? selectedFeatureCols.filter((c) => numericCols.includes(c))
      : numericCols
    ).slice(0, 4);
    const additions: EngineeredFeature[] = [];
    candidates.forEach((colA, idx) => {
      const name = `${colA}_sq`;
      if (!allActiveHeaders.includes(name) && !engineeredSpecs.some((s) => s.name === name)) {
        additions.push({ id: `${Date.now()}-${idx}`, name, kind: 'poly2', colA });
      }
    });
    if (additions.length > 0) {
      setEngineeredSpecs((prev) => [...prev, ...additions]);
      setSelectedFeatures((prev) => Array.from(new Set([...prev, ...additions.map((a) => a.name)])));
    }
  };

  const toggleAlgoSelection = (name: string) => {
    if (effectiveTask === 'regression') {
      setSelectedRegAlgos((prev) =>
        prev.includes(name) ? (prev.length > 1 ? prev.filter((x) => x !== name) : prev) : [...prev, name],
      );
    } else if (effectiveTask === 'classification') {
      setSelectedClsAlgos((prev) =>
        prev.includes(name) ? (prev.length > 1 ? prev.filter((x) => x !== name) : prev) : [...prev, name],
      );
    }
  };

  return {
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
    edaHistCol,
    setEdaHistCol,
    edaBarCol,
    setEdaBarCol,
    edaScatterX,
    setEdaScatterX,
    edaScatterY,
    setEdaScatterY,
    correlationMethod,
    setCorrelationMethod,
    chosenTask,
    setChosenTask,
    selectedRegAlgos,
    selectedClsAlgos,
    toggleAlgoSelection,
    polyDegree,
    setPolyDegree,
    kmeansK,
    setKmeansK,
    activeEvalModelIdx,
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
    trainProfiles,
    activeProfiles,
    numericCols,
    categoricalCols,
    histCol,
    barCol,
    scatterX,
    scatterY,
    selectedFeatureCols,
    canStratify,
    splitResult,
    matrices,
    pcaPreview,
    compatibility,
    effectiveTask,
    trainedResults,
    evalModel,
    evalModelDiagnostics,
    corrNumericCols,
    corrMatrix,
    boxPlots,
    histBins,
    barStats,
    handleFileUpload,
    loadStarter,
    handleAddFeature,
    handleAddPoly2ForTopFeatures,
  };
}

export type DatasetSession = ReturnType<typeof useDatasetSession>;
