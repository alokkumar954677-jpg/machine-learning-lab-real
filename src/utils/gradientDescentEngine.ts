export type GDAlgorithmId = 'bgd' | 'sgd' | 'mbgd';

export type GDStabilityStatus =
  | 'converged'
  | 'converging'
  | 'slow'
  | 'oscillating'
  | 'diverged';

export interface GDValidationResult {
  valid: boolean;
  errors: string[];
  warnings: string[];
  nTrain: number;
  nTest: number;
  nFeatures: number;
  missingTargetTrain: number;
  missingTargetTest: number;
  nonNumericFeatures: string[];
  maxAbsFeatureValue: number;
  recommendedMaxLr: number;
}

export interface GDSampleTrace {
  batchLabel: string;
  batchSizeUsed: number;
  sampleFeatureVal: number;
  sampleTargetVal: number;
  predBefore: number;
  errorBefore: number;
  gradPrimary: number;
  gradBias: number;
  weightPrimaryBefore: number;
  weightPrimaryAfter: number;
  biasBefore: number;
  biasAfter: number;
}

export interface GDEpochSnapshot {
  epoch: number;
  updatesCumulative: number;
  trainCost: number; // 1/(2N) * sum((yHat - y)^2)
  testCost: number;
  trainMse: number;
  testMse: number;
  trainRmse: number;
  testRmse: number;
  trainMae: number;
  testMae: number;
  trainR2: number;
  testR2: number;
  weights: number[];
  bias: number;
  gradW: number[];
  gradB: number;
  gradNorm: number;
  stepDeltaW: number[];
  stepDeltaB: number;
  diverged: boolean;
  sampleTrace: GDSampleTrace;
}

export interface GDRunConfig {
  algorithm: GDAlgorithmId;
  learningRate: number;
  epochs: number;
  batchSize: number;
  primaryFeatureIdx: number;
  seed: number;
}

export interface GDRunResult {
  algorithm: GDAlgorithmId;
  algorithmName: string;
  config: GDRunConfig;
  featureNames: string[];
  history: GDEpochSnapshot[];
  finalSnapshot: GDEpochSnapshot;
  diverged: boolean;
  divergedAtEpoch: number | null;
  stabilityStatus: GDStabilityStatus;
  stabilityMessage: string;
  totalUpdates: number;
  updatesPerEpoch: number;
  wallTimeMs: number;
  recommendedMaxLr: number;
}

export interface GDLearningRateRun {
  lr: number;
  label: string;
  role: 'too_small' | 'good' | 'active' | 'aggressive' | 'diverging';
  color: string;
  result: GDRunResult;
}

export interface GDOptimizerComparisonRow {
  algorithm: GDAlgorithmId;
  algorithmName: string;
  shortLabel: string;
  color: string;
  result: GDRunResult;
}

export interface CostCurvePoint {
  w: number;
  cost: number;
}

const MAX_MAGNITUDE = 1e8;

function createSeededRng(seedInput: number): () => number {
  let state = (Math.abs(Math.floor(seedInput)) || 42) % 2147483647;
  if (state <= 0) state = 42;
  return () => {
    state = (state * 16807) % 2147483647;
    return (state - 1) / 2147483646;
  };
}

function shuffleIndices(n: number, seed: number): number[] {
  const arr = Array.from({ length: n }, (_, i) => i);
  const rand = createSeededRng(seed);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

export function getGDAlgorithmLabel(algo: GDAlgorithmId): string {
  if (algo === 'bgd') return 'Batch Gradient Descent (BGD)';
  if (algo === 'sgd') return 'Stochastic Gradient Descent (SGD)';
  return 'Mini-Batch Gradient Descent (MBGD)';
}

export function getGDAlgorithmShort(algo: GDAlgorithmId): string {
  if (algo === 'bgd') return 'BGD';
  if (algo === 'sgd') return 'SGD';
  return 'MBGD';
}

export function predictLinearVector(X: number[][], weights: number[], bias: number): number[] {
  return X.map((row) => {
    let sum = bias;
    for (let j = 0; j < weights.length; j++) {
      sum += (row[j] ?? 0) * weights[j];
    }
    return sum;
  });
}

function computeSplitErrors(
  X: number[][],
  y: number[],
  weights: number[],
  bias: number,
): {
  cost: number;
  mse: number;
  rmse: number;
  mae: number;
  r2: number;
  finite: boolean;
} {
  const n = X.length;
  if (n === 0 || y.length === 0) {
    return { cost: 0, mse: 0, rmse: 0, mae: 0, r2: 0, finite: true };
  }
  let sqSum = 0;
  let absSum = 0;
  let ySum = 0;
  for (let i = 0; i < n; i++) {
    let pred = bias;
    const row = X[i];
    for (let j = 0; j < weights.length; j++) {
      pred += (row[j] ?? 0) * weights[j];
    }
    if (!Number.isFinite(pred)) {
      return {
        cost: Infinity,
        mse: Infinity,
        rmse: Infinity,
        mae: Infinity,
        r2: -Infinity,
        finite: false,
      };
    }
    const err = pred - y[i];
    sqSum += err * err;
    absSum += Math.abs(err);
    ySum += y[i];
  }
  const mse = sqSum / n;
  const cost = mse * 0.5;
  const rmse = Math.sqrt(mse);
  const mae = absSum / n;
  const yMean = ySum / n;
  let sst = 0;
  for (let i = 0; i < n; i++) {
    const d = y[i] - yMean;
    sst += d * d;
  }
  const r2 = sst > 1e-12 ? 1 - sqSum / sst : mse < 1e-12 ? 1 : 0;
  const finite = Number.isFinite(cost) && cost <= 1e16;
  return { cost, mse, rmse, mae, r2, finite };
}

/**
 * Estimates largest eigenvalue of Hessian H = (1/N) * X_aug^T X_aug using power iteration,
 * giving the theoretical quadratic stability bound lr_max = 2 / lambda_max.
 */
export function estimateRecommendedMaxLr(XTrain: number[][]): number {
  const n = XTrain.length;
  const d = XTrain[0]?.length ?? 0;
  if (n === 0 || d === 0) return 0.5;
  const dim = d + 1; // +1 for bias column (1)
  let v: number[] = Array.from({ length: dim }, (_, idx) => (idx === 0 ? 1 : 0.5));
  const norm = Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1;
  v = v.map((x) => x / norm);

  let lambdaMax = 1;
  for (let iter = 0; iter < 18; iter++) {
    const Xv = new Array<number>(n).fill(0);
    for (let i = 0; i < n; i++) {
      let s = v[d]; // bias
      const row = XTrain[i];
      for (let j = 0; j < d; j++) s += (row[j] ?? 0) * v[j];
      Xv[i] = s;
    }
    const hv = new Array<number>(dim).fill(0);
    for (let i = 0; i < n; i++) {
      const r = Xv[i];
      const row = XTrain[i];
      for (let j = 0; j < d; j++) hv[j] += (row[j] ?? 0) * r;
      hv[d] += r;
    }
    for (let j = 0; j < dim; j++) hv[j] /= n;
    const hvNorm = Math.sqrt(hv.reduce((s, x) => s + x * x, 0));
    if (!Number.isFinite(hvNorm) || hvNorm < 1e-12) break;
    lambdaMax = hvNorm;
    v = hv.map((x) => x / hvNorm);
  }
  const maxSafe = 1.9 / Math.max(lambdaMax, 1e-6);
  return Math.max(1e-7, Math.min(2.0, maxSafe));
}

export function validateGradientDescentInputs(params: {
  task: 'regression' | 'classification' | 'clustering';
  targetCol: string | null;
  selectedFeatureCols: string[];
  featureNames: string[];
  XTrain: number[][];
  XTest: number[][];
  yTrainRaw: (string | number | null | undefined)[];
  yTestRaw: (string | number | null | undefined)[];
  scalingMethod: string;
  nonNumericRawFeatures?: string[];
}): GDValidationResult {
  const errors: string[] = [];
  const warnings: string[] = [];

  if (params.task !== 'regression') {
    errors.push(
      `Active task is "${params.task}". Gradient Descent Visual Lab requires a Regression task with a continuous numeric target column (select a numeric target in Stage 6 or Stage 9).`,
    );
  }
  if (!params.targetCol) {
    errors.push('No target column (y) selected. Select a numeric target column in Stage 6.');
  }
  if (params.selectedFeatureCols.length === 0 || params.featureNames.length === 0) {
    errors.push('No input features (X) selected. Select at least one feature column in Stage 6.');
  }
  if (params.XTrain.length < 3) {
    errors.push(`Training split has only ${params.XTrain.length} row(s). At least 3 training rows are required.`);
  }
  if (params.XTest.length < 1) {
    warnings.push('Held-out Test split has 0 rows — test generalization metrics are unavailable.');
  }

  let missingTargetTrain = 0;
  params.yTrainRaw.forEach((v) => {
    const num = v === null || v === undefined || v === '' ? NaN : Number(v);
    if (!Number.isFinite(num)) missingTargetTrain++;
  });
  let missingTargetTest = 0;
  params.yTestRaw.forEach((v) => {
    const num = v === null || v === undefined || v === '' ? NaN : Number(v);
    if (!Number.isFinite(num)) missingTargetTest++;
  });

  if (missingTargetTrain > 0) {
    errors.push(
      `Target column "${params.targetCol}" contains ${missingTargetTrain} missing or non-numeric value(s) in the Training split. Clean or impute missing target values in Stage 4 without silently deleting rows.`,
    );
  }
  if (missingTargetTest > 0) {
    warnings.push(
      `Target column "${params.targetCol}" contains ${missingTargetTest} missing/non-numeric value(s) in the Test split.`,
    );
  }

  let nonFiniteFeatureCellCount = 0;
  let maxAbsFeatureValue = 0;
  for (const row of params.XTrain) {
    for (const val of row) {
      if (!Number.isFinite(val)) {
        nonFiniteFeatureCellCount++;
      } else {
        const av = Math.abs(val);
        if (av > maxAbsFeatureValue) maxAbsFeatureValue = av;
      }
    }
  }
  for (const row of params.XTest) {
    for (const val of row) {
      if (!Number.isFinite(val)) nonFiniteFeatureCellCount++;
    }
  }

  if (nonFiniteFeatureCellCount > 0) {
    errors.push(
      `Feature matrix contains ${nonFiniteFeatureCellCount} NaN/Infinity entry(s). Inspect Stage 2 & Stage 4 before running Gradient Descent.`,
    );
  }

  const nonNumericFeatures = params.nonNumericRawFeatures ?? [];
  if (nonNumericFeatures.length > 0) {
    warnings.push(
      `Categorical feature(s) [${nonNumericFeatures.join(', ')}] were encoded strictly on the Training split before building X matrices.`,
    );
  }

  const recommendedMaxLr = estimateRecommendedMaxLr(params.XTrain);
  if (params.scalingMethod === 'none' && maxAbsFeatureValue > 25) {
    warnings.push(
      `Feature scaling is set to "None (Raw scale)" with values up to ${maxAbsFeatureValue.toFixed(1)}. Unscaled large features require very small learning rates (<= ${recommendedMaxLr.toExponential(2)}) or StandardScaler in Stage 7 to prevent gradient explosion.`,
    );
  }

  return {
    valid: errors.length === 0,
    errors,
    warnings,
    nTrain: params.XTrain.length,
    nTest: params.XTest.length,
    nFeatures: params.featureNames.length,
    missingTargetTrain,
    missingTargetTest,
    nonNumericFeatures,
    maxAbsFeatureValue,
    recommendedMaxLr,
  };
}

export function runGradientDescentOptimizer(
  XTrain: number[][],
  yTrain: number[],
  XTest: number[][],
  yTest: number[],
  featureNames: string[],
  config: GDRunConfig,
): GDRunResult {
  const t0 = performance.now();
  const nTrain = XTrain.length;
  const d = XTrain[0]?.length ?? 0;
  const primaryIdx = Math.max(0, Math.min(config.primaryFeatureIdx, Math.max(0, d - 1)));
  const epochs = Math.max(1, Math.min(300, Math.round(config.epochs)));
  const lr = Math.max(1e-7, config.learningRate);
  const batchSize =
    config.algorithm === 'bgd'
      ? nTrain
      : config.algorithm === 'sgd'
      ? 1
      : Math.max(2, Math.min(nTrain, Math.round(config.batchSize)));

  const recommendedMaxLr = estimateRecommendedMaxLr(XTrain);

  const weights = new Array<number>(d).fill(0);
  let bias = 0;

  const initTrainErr = computeSplitErrors(XTrain, yTrain, weights, bias);
  const initTestErr = computeSplitErrors(XTest, yTest, weights, bias);

  const firstSampleX = XTrain[0]?.[primaryIdx] ?? 0;
  const firstSampleY = yTrain[0] ?? 0;

  const initialSnapshot: GDEpochSnapshot = {
    epoch: 0,
    updatesCumulative: 0,
    trainCost: initTrainErr.cost,
    testCost: initTestErr.cost,
    trainMse: initTrainErr.mse,
    testMse: initTestErr.mse,
    trainRmse: initTrainErr.rmse,
    testRmse: initTestErr.rmse,
    trainMae: initTrainErr.mae,
    testMae: initTestErr.mae,
    trainR2: initTrainErr.r2,
    testR2: initTestErr.r2,
    weights: [...weights],
    bias,
    gradW: new Array<number>(d).fill(0),
    gradB: 0,
    gradNorm: 0,
    stepDeltaW: new Array<number>(d).fill(0),
    stepDeltaB: 0,
    diverged: false,
    sampleTrace: {
      batchLabel: 'Initial State (w = 0, b = 0)',
      batchSizeUsed: 0,
      sampleFeatureVal: firstSampleX,
      sampleTargetVal: firstSampleY,
      predBefore: 0,
      errorBefore: -firstSampleY,
      gradPrimary: 0,
      gradBias: 0,
      weightPrimaryBefore: 0,
      weightPrimaryAfter: 0,
      biasBefore: 0,
      biasAfter: 0,
    },
  };

  const history: GDEpochSnapshot[] = [initialSnapshot];
  let totalUpdates = 0;
  let diverged = false;
  let divergedAtEpoch: number | null = null;
  const divergenceCeiling = Math.max((initTrainErr.cost || 1) * 18, 1e8);

  const updatesPerEpoch =
    config.algorithm === 'bgd'
      ? 1
      : config.algorithm === 'sgd'
      ? nTrain
      : Math.ceil(nTrain / batchSize);

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const indices =
      config.algorithm === 'bgd'
        ? Array.from({ length: nTrain }, (_, i) => i)
        : shuffleIndices(nTrain, config.seed + epoch * 7919);

    let lastGradW = new Array<number>(d).fill(0);
    let lastGradB = 0;
    let lastStepDeltaW = new Array<number>(d).fill(0);
    let lastStepDeltaB = 0;
    let lastTrace: GDSampleTrace = initialSnapshot.sampleTrace;
    let epochDiverged = false;

    for (let start = 0; start < nTrain; start += batchSize) {
      const end = Math.min(nTrain, start + batchSize);
      const m = end - start;
      const gradW = new Array<number>(d).fill(0);
      let gradB = 0;

      const repIdx = indices[start];
      let repPredBefore = bias;
      for (let j = 0; j < d; j++) {
        repPredBefore += (XTrain[repIdx]?.[j] ?? 0) * weights[j];
      }
      const repY = yTrain[repIdx] ?? 0;

      for (let pos = start; pos < end; pos++) {
        const idx = indices[pos];
        const row = XTrain[idx];
        let pred = bias;
        for (let j = 0; j < d; j++) {
          pred += (row[j] ?? 0) * weights[j];
        }
        const err = pred - yTrain[idx];
        gradB += err;
        for (let j = 0; j < d; j++) {
          gradW[j] += err * (row[j] ?? 0);
        }
      }

      gradB /= m;
      for (let j = 0; j < d; j++) gradW[j] /= m;

      const wPrimaryBefore = weights[primaryIdx] ?? 0;
      const bBefore = bias;

      const candidateW = weights.map((w, j) => w - lr * gradW[j]);
      const candidateB = bias - lr * gradB;
      totalUpdates++;

      const nonFiniteParam =
        !Number.isFinite(candidateB) ||
        Math.abs(candidateB) > MAX_MAGNITUDE ||
        candidateW.some((w) => !Number.isFinite(w) || Math.abs(w) > MAX_MAGNITUDE);

      if (nonFiniteParam) {
        epochDiverged = true;
        diverged = true;
        divergedAtEpoch = divergedAtEpoch ?? epoch;
        lastGradW = gradW.map((g) => (Number.isFinite(g) ? g : 0));
        lastGradB = Number.isFinite(gradB) ? gradB : 0;
        break;
      }

      for (let j = 0; j < d; j++) weights[j] = candidateW[j];
      bias = candidateB;

      lastGradW = gradW;
      lastGradB = gradB;
      lastStepDeltaW = gradW.map((g) => -lr * g);
      lastStepDeltaB = -lr * gradB;

      lastTrace = {
        batchLabel:
          config.algorithm === 'bgd'
            ? `Full Batch (m = ${m})`
            : config.algorithm === 'sgd'
            ? `Last Sample #${repIdx + 1} (m = 1)`
            : `Last Mini-Batch (${m} rows)`,
        batchSizeUsed: m,
        sampleFeatureVal: XTrain[repIdx]?.[primaryIdx] ?? 0,
        sampleTargetVal: repY,
        predBefore: repPredBefore,
        errorBefore: repPredBefore - repY,
        gradPrimary: gradW[primaryIdx] ?? 0,
        gradBias: gradB,
        weightPrimaryBefore: wPrimaryBefore,
        weightPrimaryAfter: weights[primaryIdx] ?? 0,
        biasBefore: bBefore,
        biasAfter: bias,
      };
    }

    const trainErr = computeSplitErrors(XTrain, yTrain, weights, bias);
    const testErr = computeSplitErrors(XTest, yTest, weights, bias);

    if (!trainErr.finite || trainErr.cost > divergenceCeiling) {
      epochDiverged = true;
      diverged = true;
      divergedAtEpoch = divergedAtEpoch ?? epoch;
    }

    const gradNorm = Math.sqrt(
      lastGradW.reduce((s, g) => s + g * g, 0) + lastGradB * lastGradB,
    );

    const prevSnap = history[history.length - 1];
    const snapshot: GDEpochSnapshot = {
      epoch,
      updatesCumulative: totalUpdates,
      trainCost: trainErr.finite ? trainErr.cost : prevSnap.trainCost,
      testCost: testErr.finite ? testErr.cost : prevSnap.testCost,
      trainMse: trainErr.finite ? trainErr.mse : prevSnap.trainMse,
      testMse: testErr.finite ? testErr.mse : prevSnap.testMse,
      trainRmse: trainErr.finite ? trainErr.rmse : prevSnap.trainRmse,
      testRmse: testErr.finite ? testErr.rmse : prevSnap.testRmse,
      trainMae: trainErr.finite ? trainErr.mae : prevSnap.trainMae,
      testMae: testErr.finite ? testErr.mae : prevSnap.testMae,
      trainR2: Number.isFinite(trainErr.r2) ? trainErr.r2 : prevSnap.trainR2,
      testR2: Number.isFinite(testErr.r2) ? testErr.r2 : prevSnap.testR2,
      weights: [...weights],
      bias,
      gradW: lastGradW,
      gradB: lastGradB,
      gradNorm: Number.isFinite(gradNorm) ? gradNorm : 0,
      stepDeltaW: lastStepDeltaW,
      stepDeltaB: lastStepDeltaB,
      diverged: epochDiverged,
      sampleTrace: lastTrace,
    };
    history.push(snapshot);

    if (epochDiverged) break;
  }

  const t1 = performance.now();
  const finalSnapshot = history[history.length - 1];

  // Classify stability behavior
  let stabilityStatus: GDStabilityStatus = 'converging';
  let stabilityMessage = 'Loss decreased steadily across epochs.';
  const startCost = initialSnapshot.trainCost || 1;
  const endCost = finalSnapshot.trainCost;

  if (diverged) {
    stabilityStatus = 'diverged';
    stabilityMessage = `Learning rate η=${lr} diverged at epoch ${divergedAtEpoch} (exceeded stability threshold ~${recommendedMaxLr.toFixed(4)}). Reduce η or enable StandardScaler in Stage 7.`;
  } else {
    let increases = 0;
    for (let i = 1; i < history.length; i++) {
      if (history[i].trainCost > history[i - 1].trainCost * 1.005) increases++;
    }
    const lastFive = history.slice(-Math.min(5, history.length));
    const relSpan =
      lastFive.length >= 2
        ? Math.abs(lastFive[lastFive.length - 1].trainCost - lastFive[0].trainCost) /
          Math.max(lastFive[0].trainCost, 1e-12)
        : 0;
    const totalReduction = (startCost - endCost) / Math.max(startCost, 1e-12);

    if (endCost > startCost * 1.05) {
      stabilityStatus = 'oscillating';
      stabilityMessage = `Loss ended higher than initial cost (${endCost.toFixed(3)} vs ${startCost.toFixed(3)}). Try lowering η below ${recommendedMaxLr.toFixed(4)}.`;
    } else if (increases > Math.max(3, history.length * 0.25) && config.algorithm === 'bgd') {
      stabilityStatus = 'oscillating';
      stabilityMessage = `BGD oscillated across ${increases} epochs because step size η=${lr} overshoots the valley.`;
    } else if (totalReduction < 0.12 && relSpan < 0.05) {
      stabilityStatus = 'slow';
      stabilityMessage = `Very slow progress (${(totalReduction * 100).toFixed(1)}% cost reduction). Increase learning rate η or epochs.`;
    } else if (relSpan < 0.02 || finalSnapshot.gradNorm < 0.01) {
      stabilityStatus = 'converged';
      stabilityMessage =
        config.algorithm === 'sgd'
          ? 'Converged near minimum with expected stochastic mini-step noise.'
          : 'Converged smoothly to stable minimum.';
    } else {
      stabilityStatus = 'converging';
      stabilityMessage = 'Actively descending — add more epochs or slightly higher η to flatten further.';
    }
  }

  return {
    algorithm: config.algorithm,
    algorithmName: getGDAlgorithmLabel(config.algorithm),
    config,
    featureNames,
    history,
    finalSnapshot,
    diverged,
    divergedAtEpoch,
    stabilityStatus,
    stabilityMessage,
    totalUpdates,
    updatesPerEpoch,
    wallTimeMs: Math.max(0.05, Number((t1 - t0).toFixed(2))),
    recommendedMaxLr,
  };
}

/**
 * Generates real 1D cost parabola J(w_k) by sweeping the selected primary weight
 * around [minTrailW, maxTrailW] while holding other weights & bias at the active epoch's values.
 */
export function computeCostCurveAlongPrimaryWeight(
  XTrain: number[][],
  yTrain: number[],
  weights: number[],
  bias: number,
  primaryIdx: number,
  trajectoryWeights: number[],
  points = 56,
): { curve: CostCurvePoint[]; exactWOptOnSlice: number } {
  const n = XTrain.length;
  if (n === 0 || weights.length === 0) {
    return { curve: [], exactWOptOnSlice: 0 };
  }
  // Exact 1D convex quadratic coefficients for w_k:
  // J(w_k) = 1/(2N) * sum_i ( x_{i,k} * w_k + r_i )^2
  let sumX2 = 0;
  let sumXR = 0;
  let sumR2 = 0;
  for (let i = 0; i < n; i++) {
    const row = XTrain[i];
    const xk = row[primaryIdx] ?? 0;
    let r = bias - yTrain[i];
    for (let j = 0; j < weights.length; j++) {
      if (j !== primaryIdx) r += (row[j] ?? 0) * weights[j];
    }
    sumX2 += xk * xk;
    sumXR += xk * r;
    sumR2 += r * r;
  }

  const exactWOptOnSlice = sumX2 > 1e-12 ? -sumXR / sumX2 : 0;
  const finiteTrail = trajectoryWeights.filter((w) => Number.isFinite(w) && Math.abs(w) < 1e6);
  const allVals = [exactWOptOnSlice, weights[primaryIdx] ?? 0, 0, ...finiteTrail];
  let minW = Math.min(...allVals);
  let maxW = Math.max(...allVals);
  const span = Math.max(maxW - minW, Math.abs(exactWOptOnSlice) * 0.8, 2);
  minW -= span * 0.25;
  maxW += span * 0.25;

  const curve: CostCurvePoint[] = [];
  for (let s = 0; s < points; s++) {
    const wVal = minW + (s / (points - 1)) * (maxW - minW);
    const cost = (wVal * wVal * sumX2 + 2 * wVal * sumXR + sumR2) / (2 * n);
    curve.push({ w: wVal, cost });
  }
  return { curve, exactWOptOnSlice };
}

/**
 * Runs the active optimizer across 5 real learning rates (including active LR and an intentional instability test)
 * strictly on the active train/test dataset split.
 */
export function runLearningRateComparison(
  XTrain: number[][],
  yTrain: number[],
  XTest: number[][],
  yTest: number[],
  featureNames: string[],
  baseConfig: GDRunConfig,
): GDLearningRateRun[] {
  const recMax = estimateRecommendedMaxLr(XTrain);
  const safeBase = Math.min(recMax * 0.45, Math.max(1e-5, baseConfig.learningRate));
  const candidates: { lr: number; label: string; role: GDLearningRateRun['role']; color: string }[] = [
    {
      lr: Number(Math.max(1e-6, safeBase * 0.1).toPrecision(2)),
      label: `Slow (${Math.max(1e-6, safeBase * 0.1).toPrecision(2)})`,
      role: 'too_small',
      color: '#94a3b8',
    },
    {
      lr: Number(Math.max(1e-6, recMax * 0.25).toPrecision(2)),
      label: `Balanced (${Math.max(1e-6, recMax * 0.25).toPrecision(2)})`,
      role: 'good',
      color: '#10b981',
    },
    {
      lr: Number(baseConfig.learningRate.toPrecision(3)),
      label: `Active η (${baseConfig.learningRate})`,
      role: 'active',
      color: '#38bdf8',
    },
    {
      lr: Number((recMax * 0.85).toPrecision(2)),
      label: `Aggressive (${(recMax * 0.85).toPrecision(2)})`,
      role: 'aggressive',
      color: '#f59e0b',
    },
    {
      lr: Number((recMax * 1.25).toPrecision(2)),
      label: `Unstable (${(recMax * 1.25).toPrecision(2)})`,
      role: 'diverging',
      color: '#F2542D',
    },
  ];

  // Deduplicate nearly identical LRs while always keeping the Active η entry
  const unique: typeof candidates = [];
  for (const item of candidates) {
    const dup = unique.find((u) => Math.abs(u.lr - item.lr) / Math.max(item.lr, 1e-9) < 0.08);
    if (!dup) {
      unique.push(item);
    } else if (item.role === 'active') {
      const idx = unique.indexOf(dup);
      unique[idx] = item;
    }
  }

  return unique.map((item) => ({
    ...item,
    result: runGradientDescentOptimizer(XTrain, yTrain, XTest, yTest, featureNames, {
      ...baseConfig,
      learningRate: item.lr,
    }),
  }));
}

/**
 * Fair side-by-side comparison of BGD, SGD, and MBGD on the identical dataset split & hyperparameters.
 */
export function runOptimizerComparisonSuite(
  XTrain: number[][],
  yTrain: number[],
  XTest: number[][],
  yTest: number[],
  featureNames: string[],
  baseConfig: GDRunConfig,
): GDOptimizerComparisonRow[] {
  const specs: { algo: GDAlgorithmId; color: string }[] = [
    { algo: 'bgd', color: '#38bdf8' },
    { algo: 'sgd', color: '#F2542D' },
    { algo: 'mbgd', color: '#10b981' },
  ];

  return specs.map(({ algo, color }) => ({
    algorithm: algo,
    algorithmName: getGDAlgorithmLabel(algo),
    shortLabel: getGDAlgorithmShort(algo),
    color,
    result: runGradientDescentOptimizer(XTrain, yTrain, XTest, yTest, featureNames, {
      ...baseConfig,
      algorithm: algo,
    }),
  }));
}
