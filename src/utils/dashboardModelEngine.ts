import {
  GDAlgorithmId,
  getGDAlgorithmLabel,
  runGradientDescentOptimizer,
  GDRunResult,
} from './gradientDescentEngine';
import {
  ClassificationMetrics,
  computeClassificationMetrics,
  computeClusteringMetrics,
  computeRegressionMetrics,
  computeROCAndPRCurves,
  CurvePoint,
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
  RegressionMetrics,
} from './mlAlgorithms';

export interface ClassificationSampleTrace {
  batchLabel: string;
  sampleLabel: string;
  sampleLogitBefore: number;
  sampleProbBefore: number;
  gradPrimary: number;
  gradBias: number;
  weightPrimaryBefore: number;
  weightPrimaryAfter: number;
  biasBefore: number;
  biasAfter: number;
}

export interface ClassificationEpochSnapshot {
  epoch: number;
  updatesCumulative: number;
  weights: number[]; // for positiveClass (binary) or primary target class (OvR)
  bias: number;
  allClassWeights: Record<string, number[]>;
  allClassBiases: Record<string, number>;
  gradW: number[];
  gradB: number;
  gradNorm: number;
  stepDeltaW: number[];
  stepDeltaB: number;
  trainLogLoss: number;
  testLogLoss: number;
  trainMetrics: ClassificationMetrics;
  testMetrics: ClassificationMetrics;
  trainProba: Record<string, number>[];
  testProba: Record<string, number>[];
  trainPreds: string[];
  testPreds: string[];
  rocCurve: CurvePoint[];
  prCurve: CurvePoint[];
  aucRoc: number;
  prAuc: number;
  positiveClass: string;
  sampleTrace: ClassificationSampleTrace;
}

export interface ClassificationGDRunResult {
  algorithm: GDAlgorithmId;
  algorithmName: string;
  classes: string[];
  positiveClass: string;
  negativeClass: string;
  featureNames: string[];
  learningRate: number;
  epochs: number;
  batchSize: number;
  history: ClassificationEpochSnapshot[];
  finalSnapshot: ClassificationEpochSnapshot;
  totalUpdates: number;
  updatesPerEpoch: number;
  wallTimeMs: number;
}

export interface TrainTestLeaderboardEntry {
  name: string;
  trainRegMetrics?: RegressionMetrics;
  testRegMetrics?: RegressionMetrics;
  trainClsMetrics?: ClassificationMetrics;
  testClsMetrics?: ClassificationMetrics;
  trainAccuracy?: number;
  testAccuracy?: number;
  trainPredictions?: (number | string)[];
  testPredictions?: (number | string)[];
}

function createRng(seedInput: number): () => number {
  let state = (Math.abs(Math.floor(seedInput)) || 42) % 2147483647;
  if (state <= 0) state = 42;
  return () => {
    state = (state * 16807) % 2147483647;
    return (state - 1) / 2147483646;
  };
}

function shuffleIdx(n: number, seed: number): number[] {
  const arr = Array.from({ length: n }, (_, i) => i);
  const rand = createRng(seed);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function sigmoid(z: number): number {
  const clamped = Math.max(-28, Math.min(28, z));
  return 1 / (1 + Math.exp(-clamped));
}

/**
 * Iterative Logistic Regression trainer supporting BGD, SGD, and MBGD
 * strictly on XTrain / yTrain while recording Epoch 0..T snapshots and evaluating XTest / yTest without leakage.
 */
export function runClassificationTrainingHistory(
  XTrain: number[][],
  yTrain: string[],
  XTest: number[][],
  yTest: string[],
  featureNames: string[],
  config: {
    algorithm: GDAlgorithmId;
    learningRate: number;
    epochs: number;
    batchSize: number;
    primaryFeatureIdx: number;
    seed: number;
  },
): ClassificationGDRunResult | null {
  const nTrain = XTrain.length;
  const d = XTrain[0]?.length ?? 0;
  const classes = Array.from(new Set(yTrain)).sort();
  if (nTrain < 3 || d === 0 || classes.length < 2) return null;

  const t0 = performance.now();
  const isBinary = classes.length === 2;
  const negativeClass = classes[0];
  const positiveClass = classes[classes.length - 1];
  const primaryIdx = Math.max(0, Math.min(config.primaryFeatureIdx, d - 1));
  const epochs = Math.max(1, Math.min(180, Math.round(config.epochs)));
  const lr = Math.max(1e-5, Math.min(3.0, config.learningRate));
  const batchSize =
    config.algorithm === 'bgd'
      ? nTrain
      : config.algorithm === 'sgd'
      ? 1
      : Math.max(2, Math.min(nTrain, Math.round(config.batchSize)));

  const updatesPerEpoch =
    config.algorithm === 'bgd'
      ? 1
      : config.algorithm === 'sgd'
      ? nTrain
      : Math.ceil(nTrain / batchSize);

  // Track binary weights directly when 2 classes, or One-vs-Rest weights when >2 classes
  const modelClasses = isBinary ? [positiveClass] : classes;
  const weightsMap: Record<string, number[]> = {};
  const biasesMap: Record<string, number> = {};
  modelClasses.forEach((cls) => {
    weightsMap[cls] = new Array<number>(d).fill(0);
    biasesMap[cls] = 0;
  });

  const evaluateAtCurrentParams = (
    epoch: number,
    updatesCumulative: number,
    gradW: number[],
    gradB: number,
    stepDeltaW: number[],
    stepDeltaB: number,
    sampleTrace: ClassificationSampleTrace,
  ): ClassificationEpochSnapshot => {
    const predictProbaMatrix = (rows: number[][]): Record<string, number>[] =>
      rows.map((row) => {
        if (isBinary) {
          const w = weightsMap[positiveClass];
          const b = biasesMap[positiveClass];
          let z = b;
          for (let j = 0; j < d; j++) z += w[j] * (row[j] ?? 0);
          const pPos = sigmoid(z);
          return { [negativeClass]: 1 - pPos, [positiveClass]: pPos };
        }
        const raw: Record<string, number> = {};
        let sum = 0;
        classes.forEach((cls) => {
          const w = weightsMap[cls];
          const b = biasesMap[cls];
          let z = b;
          for (let j = 0; j < d; j++) z += w[j] * (row[j] ?? 0);
          const p = sigmoid(z);
          raw[cls] = p;
          sum += p;
        });
        if (sum > 0) classes.forEach((cls) => (raw[cls] /= sum));
        return raw;
      });

    const probaToPreds = (probas: Record<string, number>[]) =>
      probas.map((pm) =>
        isBinary
          ? (pm[positiveClass] ?? 0) >= 0.5
            ? positiveClass
            : negativeClass
          : Object.entries(pm).sort((a, b) => b[1] - a[1])[0]?.[0] ?? classes[0],
      );

    const trainProba = predictProbaMatrix(XTrain);
    const testProba = predictProbaMatrix(XTest);
    const trainPreds = probaToPreds(trainProba);
    const testPreds = probaToPreds(testProba);

    const trainMetrics = computeClassificationMetrics(yTrain, trainPreds, trainProba);
    const testMetrics = computeClassificationMetrics(yTest, testPreds, testProba);
    const curves =
      XTest.length > 0 && new Set(yTest).size >= 2
        ? computeROCAndPRCurves(yTest, testProba, positiveClass)
        : computeROCAndPRCurves(yTrain, trainProba, positiveClass);

    const gradNorm = Math.sqrt(gradW.reduce((s, g) => s + g * g, 0) + gradB * gradB);

    const copyAllW: Record<string, number[]> = {};
    const copyAllB: Record<string, number> = {};
    modelClasses.forEach((c) => {
      copyAllW[c] = [...weightsMap[c]];
      copyAllB[c] = biasesMap[c];
    });

    return {
      epoch,
      updatesCumulative,
      weights: [...weightsMap[positiveClass]],
      bias: biasesMap[positiveClass],
      allClassWeights: copyAllW,
      allClassBiases: copyAllB,
      gradW: [...gradW],
      gradB,
      gradNorm,
      stepDeltaW: [...stepDeltaW],
      stepDeltaB,
      trainLogLoss: trainMetrics.logLoss ?? 0.6931,
      testLogLoss: testMetrics.logLoss ?? 0.6931,
      trainMetrics,
      testMetrics,
      trainProba,
      testProba,
      trainPreds,
      testPreds,
      rocCurve: curves.rocCurve,
      prCurve: curves.prCurve,
      aucRoc: curves.aucRoc,
      prAuc: curves.prAuc,
      positiveClass: curves.positiveClass,
      sampleTrace,
    };
  };

  const initialSnapshot = evaluateAtCurrentParams(
    0,
    0,
    new Array<number>(d).fill(0),
    0,
    new Array<number>(d).fill(0),
    0,
    {
      batchLabel: 'Initial State (w = 0, b = 0)',
      sampleLabel: yTrain[0] ?? '',
      sampleLogitBefore: 0,
      sampleProbBefore: 0.5,
      gradPrimary: 0,
      gradBias: 0,
      weightPrimaryBefore: 0,
      weightPrimaryAfter: 0,
      biasBefore: 0,
      biasAfter: 0,
    },
  );

  const history: ClassificationEpochSnapshot[] = [initialSnapshot];
  let totalUpdates = 0;

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const indices =
      config.algorithm === 'bgd'
        ? Array.from({ length: nTrain }, (_, i) => i)
        : shuffleIdx(nTrain, config.seed + epoch * 7919);

    let lastGradW = new Array<number>(d).fill(0);
    let lastGradB = 0;
    let lastDeltaW = new Array<number>(d).fill(0);
    let lastDeltaB = 0;
    let lastTrace = initialSnapshot.sampleTrace;

    for (let start = 0; start < nTrain; start += batchSize) {
      const end = Math.min(nTrain, start + batchSize);
      const m = end - start;
      totalUpdates++;

      for (const cls of modelClasses) {
        const w = weightsMap[cls];
        const b = biasesMap[cls];
        const gW = new Array<number>(d).fill(0);
        let gB = 0;

        const repIdx = indices[start];
        let repZ = b;
        for (let j = 0; j < d; j++) repZ += w[j] * (XTrain[repIdx]?.[j] ?? 0);
        const repProbBefore = sigmoid(repZ);

        for (let pos = start; pos < end; pos++) {
          const i = indices[pos];
          const row = XTrain[i];
          let z = b;
          for (let j = 0; j < d; j++) z += w[j] * (row[j] ?? 0);
          const p = sigmoid(z);
          const targetBin = yTrain[i] === cls ? 1 : 0;
          const err = p - targetBin;
          gB += err;
          for (let j = 0; j < d; j++) gW[j] += err * (row[j] ?? 0);
        }

        gB /= m;
        for (let j = 0; j < d; j++) gW[j] /= m;

        const wPrimBefore = w[primaryIdx] ?? 0;
        const bBefore = b;

        for (let j = 0; j < d; j++) {
          w[j] = w[j] - lr * (gW[j] + 0.0005 * w[j]);
        }
        biasesMap[cls] = b - lr * gB;

        if (cls === positiveClass) {
          lastGradW = gW;
          lastGradB = gB;
          lastDeltaW = gW.map((g) => -lr * g);
          lastDeltaB = -lr * gB;
          lastTrace = {
            batchLabel:
              config.algorithm === 'bgd'
                ? `Full Batch (m = ${m})`
                : config.algorithm === 'sgd'
                ? `Sample #${repIdx + 1} (m = 1)`
                : `Mini-Batch (${m} rows)`,
            sampleLabel: yTrain[repIdx] ?? '',
            sampleLogitBefore: repZ,
            sampleProbBefore: repProbBefore,
            gradPrimary: gW[primaryIdx] ?? 0,
            gradBias: gB,
            weightPrimaryBefore: wPrimBefore,
            weightPrimaryAfter: w[primaryIdx] ?? 0,
            biasBefore: bBefore,
            biasAfter: biasesMap[cls],
          };
        }
      }
    }

    history.push(
      evaluateAtCurrentParams(
        epoch,
        totalUpdates,
        lastGradW,
        lastGradB,
        lastDeltaW,
        lastDeltaB,
        lastTrace,
      ),
    );
  }

  const t1 = performance.now();
  return {
    algorithm: config.algorithm,
    algorithmName: `Logistic Regression (${getGDAlgorithmLabel(config.algorithm)})`,
    classes,
    positiveClass,
    negativeClass,
    featureNames,
    learningRate: lr,
    epochs,
    batchSize,
    history,
    finalSnapshot: history[history.length - 1],
    totalUpdates,
    updatesPerEpoch,
    wallTimeMs: Math.max(0.05, Number((t1 - t0).toFixed(2))),
  };
}

/**
 * Computes separate Train and Held-out Test metrics strictly without test leakage
 * for every active model on the leaderboard.
 */
export function evaluateTrainAndTestModels(params: {
  task: 'regression' | 'classification' | 'clustering';
  XTrain: number[][];
  XTest: number[][];
  yTrainNum: number[];
  yTestNum: number[];
  yTrainCls: string[];
  yTestCls: string[];
  featureNames: string[];
  modelNames: string[];
  polyDegree: number;
}): TrainTestLeaderboardEntry[] {
  const { task, XTrain, XTest, yTrainNum, yTestNum, yTrainCls, yTestCls, featureNames, modelNames, polyDegree } =
    params;
  if (XTrain.length < 3 || featureNames.length === 0 || task === 'clustering') return [];

  if (task === 'regression') {
    const runners: Record<string, () => { predict: (rows: number[][]) => number[] }> = {
      'Linear Regression (OLS)': () => fitLinearOrRidge(XTrain, yTrainNum, 1e-5),
      'Polynomial Regression': () => fitPolynomialRegression(XTrain, yTrainNum, polyDegree, 1e-2, featureNames),
      'Ridge Regression (L2)': () => fitLinearOrRidge(XTrain, yTrainNum, 1.0),
      'Lasso Regression (L1)': () => fitLasso(XTrain, yTrainNum, 0.1),
      'Elastic Net Regression': () => fitElasticNet(XTrain, yTrainNum, 0.1, 0.5),
      'KNN Regressor (K=3)': () => ({ predict: (rows) => knnPredictRegression(XTrain, yTrainNum, rows, 3) }),
      'Decision Tree Regressor': () => fitDecisionTreeRegressor(XTrain, yTrainNum, 4, 3),
      'Random Forest Regressor': () => fitRandomForestRegressor(XTrain, yTrainNum, 12, 4),
      'SVR (Epsilon-Support Vector)': () => fitSVR(XTrain, yTrainNum, 1.0, 0.1, 140),
      'Gradient Boosting Regressor': () => fitGradientBoostingRegressor(XTrain, yTrainNum, 15, 0.15),
    };
    return modelNames.map((name) => {
      const runner = runners[name] ?? runners['Linear Regression (OLS)'];
      const fitted = runner();
      const trPreds = fitted.predict(XTrain);
      const tePreds = fitted.predict(XTest);
      return {
        name,
        trainRegMetrics: computeRegressionMetrics(yTrainNum, trPreds, featureNames.length),
        testRegMetrics: computeRegressionMetrics(yTestNum, tePreds, featureNames.length),
        trainPredictions: trPreds,
        testPredictions: tePreds,
      };
    });
  }

  const clsRunners: Record<
    string,
    () => {
      predict: (rows: number[][]) => string[];
      predictProba: (rows: number[][]) => Record<string, number>[];
    }
  > = {
    'Logistic Regression': () => fitLogisticRegression(XTrain, yTrainCls),
    'KNN Classifier (K=3)': () => ({
      predictProba: (rows) => knnPredictClassificationProba(XTrain, yTrainCls, rows, 3),
      predict: (rows) =>
        knnPredictClassificationProba(XTrain, yTrainCls, rows, 3).map(
          (pm) => Object.entries(pm).sort((a, b) => b[1] - a[1])[0]?.[0] ?? yTrainCls[0] ?? '',
        ),
    }),
    'Decision Tree Classifier': () => fitDecisionTreeClassifier(XTrain, yTrainCls, 4, 3),
    'Random Forest Classifier': () => fitRandomForestClassifier(XTrain, yTrainCls, 12, 4),
    'Gaussian Naive Bayes': () => fitGaussianNaiveBayes(XTrain, yTrainCls),
    'Linear SVM (SGD Hinge)': () => fitLinearSVM(XTrain, yTrainCls),
    'LDA (Discriminant Analysis)': () => fitLDA(XTrain, yTrainCls),
    'AdaBoost Classifier': () => fitAdaBoostClassifier(XTrain, yTrainCls, 12),
  };

  return modelNames.map((name) => {
    const runner = clsRunners[name] ?? clsRunners['Logistic Regression'];
    const fitted = runner();
    const trPreds = fitted.predict(XTrain);
    const trProba = fitted.predictProba(XTrain);
    const tePreds = fitted.predict(XTest);
    const teProba = fitted.predictProba(XTest);
    const trainClsMetrics = computeClassificationMetrics(yTrainCls, trPreds, trProba);
    const testClsMetrics = computeClassificationMetrics(yTestCls, tePreds, teProba);
    return {
      name,
      trainClsMetrics,
      testClsMetrics,
      trainAccuracy: trainClsMetrics.accuracy,
      testAccuracy: testClsMetrics.accuracy,
      trainPredictions: trPreds,
      testPredictions: tePreds,
    };
  });
}

export function buildResidualHistogram(
  residuals: number[],
  bins = 7,
): { range: string; center: number; count: number; pct: number }[] {
  if (residuals.length === 0) return [];
  const finite = residuals.filter(Number.isFinite);
  if (finite.length === 0) return [];
  const min = Math.min(...finite);
  const max = Math.max(...finite);
  const span = max - min || 1;
  const width = span / bins;
  const counts = Array(bins).fill(0);
  finite.forEach((v) => {
    const idx = Math.min(bins - 1, Math.floor((v - min) / width));
    counts[idx]++;
  });
  const maxC = Math.max(...counts, 1);
  return counts.map((count, i) => {
    const a = min + i * width;
    const b = min + (i + 1) * width;
    return {
      range: `${a.toFixed(1)}..${b.toFixed(1)}`,
      center: (a + b) / 2,
      count,
      pct: (count / maxC) * 100,
    };
  });
}

export function buildRegressionTrainingRun(
  XTrain: number[][],
  yTrain: number[],
  XTest: number[][],
  yTest: number[],
  featureNames: string[],
  config: {
    algorithm: GDAlgorithmId;
    learningRate: number;
    epochs: number;
    batchSize: number;
    primaryFeatureIdx: number;
    seed: number;
  },
): GDRunResult {
  return runGradientDescentOptimizer(XTrain, yTrain, XTest, yTest, featureNames, config);
}

export { computeClusteringMetrics };
