import { DatasetSession } from '../hooks/useDatasetSession';
import {
  computeClassificationMetrics,
  computeClusteringMetrics,
  computeRegressionMetrics,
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
  runGMM,
  runHierarchicalClustering,
  runKMeans,
  runPCA,
  runTruncatedSVD,
  transpose,
  matMul,
} from './mlAlgorithms';

export interface MathLabParams {
  k: number;
  lambda: number;
  l1Ratio: number;
  alphaLr: number;
  degree: number;
  threshold: number;
  eps: number;
  minSamples: number;
}

export const DEFAULT_MATH_PARAMS: MathLabParams = {
  k: 3,
  lambda: 1.0,
  l1Ratio: 0.5,
  alphaLr: 0.08,
  degree: 2,
  threshold: 0.5,
  eps: 1.2,
  minSamples: 3,
};

export interface MathStepFrame {
  stepNumber: number;
  title: string;
  subtitle: string;
  calculationText: string;
  formulaNote: string;
  tableHeaders?: string[];
  tableRows?: string[][];
  highlightIter?: number;
}

export interface MathVisualPayload {
  kind: 'regression-fit' | 'cost-curve' | 'classification-proba' | 'clusters' | 'pca-2d' | 'bars';
  title: string;
  xLabel: string;
  yLabel: string;
  scatter?: { x: number; y: number; label?: string; group?: number }[];
  line?: { x1: number; y1: number; x2: number; y2: number };
  curve?: { x: number; y: number }[];
  centroids?: { x: number; y: number; cluster: number }[];
  bars?: { label: string; value: number }[];
}

export interface MathWorkingResult {
  compatible: boolean;
  incompatibilityReason?: string;
  recommendedAction?: string;
  algorithmId: string;
  algorithmName: string;
  categoryLabel: string;
  definition: string;
  purpose: string;
  conceptSummary: string;
  datasetSummary: string;
  inputFeatures: string[];
  targetColumn: string | null;
  objectiveLatex: string;
  formulaLatex: string;
  derivationSteps: string[];
  symbols: { symbol: string; meaning: string }[];
  steps: MathStepFrame[];
  intermediateSummary: { label: string; value: string }[];
  finalOutputSummary: string;
  finalRowsHeaders: string[];
  finalRows: string[][];
  visual: MathVisualPayload | null;
  pythonCode: string;
  pythonOutput: string;
  learningCheck: {
    question: string;
    options: string[];
    correctIndex: number;
    explanation: string;
  };
}

function fmt(n: number, digits = 3): string {
  if (!Number.isFinite(n)) return '0';
  return Number(n).toFixed(digits);
}

function makeNumericMcq(correctVal: number, unit: string, question: string, explanation: string) {
  const c = Number(correctVal.toFixed(3));
  const d1 = Number((c + Math.max(0.5, Math.abs(c) * 0.25)).toFixed(3));
  const d2 = Number((c * 0.65 - 0.35).toFixed(3));
  const d3 = Number((c + Math.max(1.2, Math.abs(c) * 0.6)).toFixed(3));
  const raw = [c, d1, d2, d3].map((v) => `${v}${unit ? ` ${unit}` : ''}`);
  const unique = Array.from(new Set(raw));
  while (unique.length < 4) unique.push(`${(c + unique.length * 1.37).toFixed(3)}${unit ? ` ${unit}` : ''}`);
  const sorted = [...unique].sort();
  return {
    question,
    options: sorted,
    correctIndex: sorted.indexOf(raw[0]),
    explanation,
  };
}

export function computeAlgorithmMathWorking(
  algorithmId: string,
  algorithmName: string,
  category: string,
  session: DatasetSession,
  params: MathLabParams,
): MathWorkingResult {
  const {
    dataset,
    selectedFeatureCols,
    targetCol,
    splitResult,
    matrices,
    compatibility,
    scalingMethod,
    encodingMethod,
  } = session;

  const baseInfo = {
    algorithmId,
    algorithmName,
    categoryLabel: category.toUpperCase(),
    datasetSummary: `${dataset.fileName} (${splitResult.trainRows.length} Train / ${splitResult.testRows.length} Test rows, ${scalingMethod} scaling, ${encodingMethod} encoding)`,
    inputFeatures: selectedFeatureCols,
    targetColumn: targetCol,
  };

  if (selectedFeatureCols.length === 0) {
    return {
      ...baseInfo,
      compatible: false,
      incompatibilityReason:
        'No Input Features (X) are selected yet. Select at least one column in Feature & Target Selection to run real mathematical calculations.',
      recommendedAction: 'Select one or more Input Features (X)',
      definition: 'Select features X from your active dataset to inspect real mathematical steps.',
      purpose: 'Dataset-driven ML derivation.',
      conceptSummary: '',
      objectiveLatex: '',
      formulaLatex: '',
      derivationSteps: [],
      symbols: [],
      steps: [],
      intermediateSummary: [],
      finalOutputSummary: '',
      finalRowsHeaders: [],
      finalRows: [],
      visual: null,
      pythonCode: '',
      pythonOutput: '',
      learningCheck: { question: '', options: [], correctIndex: 0, explanation: '' },
    };
  }

  if (category === 'association-rules') {
    return {
      ...baseInfo,
      compatible: false,
      incompatibilityReason:
        'Apriori / FP-Growth require market-basket transaction item-sets (e.g., Invoice → {Bread, Milk, Eggs}), whereas your active table contains tabular feature vectors X.',
      recommendedAction: 'Switch to Regression, Classification, Clustering, or PCA for tabular datasets',
      definition: 'Discovers frequent co-occurring itemsets using Support, Confidence, and Lift.',
      purpose: 'Market basket association mining.',
      conceptSummary: 'Computes Support(A→B) = P(A∩B), Confidence = P(B|A), Lift = Confidence / P(B).',
      objectiveLatex: '\\text{Support}(A \\to B) \\ge s_{min}, \\quad \\text{Confidence}(A \\to B) \\ge c_{min}',
      formulaLatex: '\\text{Lift}(A \\to B) = \\frac{P(A \\cap B)}{P(A)P(B)}',
      derivationSteps: [
        '1. Support(A→B) measures joint transaction frequency P(A ∩ B).',
        '2. Confidence(A→B) = Support(A ∪ B) / Support(A) gives conditional probability.',
        '3. Lift > 1 confirms positive co-occurrence beyond random independence.',
      ],
      symbols: [
        { symbol: 'P(A∩B)', meaning: 'Fraction of transactions containing both A and B' },
        { symbol: 'Confidence', meaning: 'Conditional probability P(B | A)' },
      ],
      steps: [],
      intermediateSummary: [],
      finalOutputSummary: '',
      finalRowsHeaders: [],
      finalRows: [],
      visual: null,
      pythonCode: '',
      pythonOutput: '',
      learningCheck: { question: '', options: [], correctIndex: 0, explanation: '' },
    };
  }

  if (category === 'reinforcement-learning') {
    return {
      ...baseInfo,
      compatible: false,
      incompatibilityReason:
        'Q-Learning and SARSA optimize sequential Agent–Environment trajectories (State, Action, Reward) rather than static tabular CSV rows. Open the Interactive Visual Lab → Q-Learning GridWorld to watch Bellman updates step-by-step.',
      recommendedAction: 'Use Visual Lab for interactive Q-Learning GridWorld',
      definition: 'Learns optimal action-values Q(s,a) from rewards over Markov Decision Processes.',
      purpose: 'Sequential decision making.',
      conceptSummary: 'Updates Q(s,a) using Temporal Difference error toward reward + discounted future value.',
      objectiveLatex: 'Q^*(s,a) = \\mathbb{E}[r + \\gamma \\max_{a\'} Q^*(s\',a\')]',
      formulaLatex: 'Q(s,a) \\leftarrow Q(s,a) + \\alpha [r + \\gamma \\max_{a\'} Q(s\',a\') - Q(s,a)]',
      derivationSteps: [
        '1. Bellman Optimality expresses value of state-action (s,a) as immediate reward r plus discounted optimal next value.',
        '2. Temporal Difference (TD) error δ = r + γ max Q(s′,a′) − Q(s,a) measures surprise.',
        '3. Stepping Q(s,a) toward target by fraction α converges to optimal Q* under exploration.',
      ],
      symbols: [
        { symbol: 'α', meaning: 'Learning rate' },
        { symbol: 'γ', meaning: 'Discount factor' },
      ],
      steps: [],
      intermediateSummary: [],
      finalOutputSummary: '',
      finalRowsHeaders: [],
      finalRows: [],
      visual: null,
      pythonCode: '',
      pythonOutput: '',
      learningCheck: { question: '', options: [], correctIndex: 0, explanation: '' },
    };
  }

  if (category === 'regression' && (!targetCol || !compatibility.regression.supported)) {
    return {
      ...baseInfo,
      compatible: false,
      incompatibilityReason: compatibility.regression.reason,
      recommendedAction: 'Select a continuous numeric column as Target (y)',
      definition: 'Predicts a continuous numeric target y from input features X.',
      purpose: 'Continuous prediction.',
      conceptSummary: '',
      objectiveLatex: '',
      formulaLatex: '',
      derivationSteps: [],
      symbols: [],
      steps: [],
      intermediateSummary: [],
      finalOutputSummary: '',
      finalRowsHeaders: [],
      finalRows: [],
      visual: null,
      pythonCode: '',
      pythonOutput: '',
      learningCheck: { question: '', options: [], correctIndex: 0, explanation: '' },
    };
  }

  if (category === 'classification' && (!targetCol || !compatibility.classification.supported)) {
    return {
      ...baseInfo,
      compatible: false,
      incompatibilityReason: compatibility.classification.reason,
      recommendedAction: 'Select a discrete/categorical Target (y) or convert a numeric target using explicit threshold binning',
      definition: 'Predicts discrete class labels from input features X.',
      purpose: 'Discrete category prediction.',
      conceptSummary: '',
      objectiveLatex: '',
      formulaLatex: '',
      derivationSteps: [],
      symbols: [],
      steps: [],
      intermediateSummary: [],
      finalOutputSummary: '',
      finalRowsHeaders: [],
      finalRows: [],
      visual: null,
      pythonCode: '',
      pythonOutput: '',
      learningCheck: { question: '', options: [], correctIndex: 0, explanation: '' },
    };
  }

  const Xtr = matrices.XTrain;
  const Xte = matrices.XTest;
  const fNames = matrices.featureNames;

  if (Xtr.length < 3 || fNames.length === 0) {
    return {
      ...baseInfo,
      compatible: false,
      incompatibilityReason: 'Not enough valid rows or encoded features after preprocessing (need ≥ 3 training rows).',
      definition: '',
      purpose: '',
      conceptSummary: '',
      objectiveLatex: '',
      formulaLatex: '',
      derivationSteps: [],
      symbols: [],
      steps: [],
      intermediateSummary: [],
      finalOutputSummary: '',
      finalRowsHeaders: [],
      finalRows: [],
      visual: null,
      pythonCode: '',
      pythonOutput: '',
      learningCheck: { question: '', options: [], correctIndex: 0, explanation: '' },
    };
  }

  // ===================== REGRESSION MATHEMATICAL WORKING =====================
  if (category === 'regression' && targetCol) {
    const ytr = splitResult.trainRows.map((r) => Number(r[targetCol]) || 0);
    const yte = splitResult.testRows.map((r) => Number(r[targetCol]) || 0);
    const nTr = Xtr.length;
    const nTe = Xte.length;
    const meanY = ytr.reduce((a, b) => a + b, 0) / nTr;

    if (algorithmId === 'simple-linear-regression') {
      // Uses primary feature x_j (first encoded feature)
      const featName = fNames[0];
      const x1 = Xtr.map((r) => r[0]);
      const x1Te = Xte.map((r) => r[0]);
      const meanX = x1.reduce((a, b) => a + b, 0) / nTr;
      let num = 0;
      let den = 0;
      const devRows: string[][] = [];
      for (let i = 0; i < nTr; i++) {
        const dx = x1[i] - meanX;
        const dy = ytr[i] - meanY;
        num += dx * dy;
        den += dx * dx;
        if (i < 5) {
          devRows.push([`#${i + 1}`, fmt(x1[i]), fmt(ytr[i]), fmt(dx), fmt(dy), fmt(dx * dy), fmt(dx * dx)]);
        }
      }
      const m = den > 1e-9 ? num / den : 0;
      const c = meanY - m * meanX;
      const preds = x1Te.map((x) => m * x + c);
      const metrics = computeRegressionMetrics(yte, preds, 1);
      const sse = yte.reduce((s, y, i) => s + (y - preds[i]) ** 2, 0);
      const err0 = yte[0] - preds[0];

      const fitGrad = fitLinearOrRidge(Xtr.map((r) => [r[0]]), ytr, 1e-6);

      return {
        ...baseInfo,
        compatible: true,
        definition: `Fits the best-fit straight line ŷ = m·x + c mapping "${featName}" to "${targetCol}" by minimizing squared residuals.`,
        purpose: `Quantify how one unit change in "${featName}" shifts "${targetCol}".`,
        conceptSummary: 'Ordinary Least Squares chooses slope m and intercept c where the sum of squared vertical gaps Σ(y − ŷ)² is minimized.',
        objectiveLatex: 'J(m,c) = \\frac{1}{n} \\sum_{i=1}^{n} (y_i - (mx_i + c))^2',
        formulaLatex: 'm = \\frac{\\sum (x_i - \\bar{x})(y_i - \\bar{y})}{\\sum (x_i - \\bar{x})^2}, \\quad c = \\bar{y} - m\\bar{x}',
        derivationSteps: [
          '1. Define SSE objective J(m,c) = Σ (yᵢ − m·xᵢ − c)² over the training split.',
          '2. Differentiate wrt intercept c: ∂J/∂c = −2 Σ (yᵢ − m·xᵢ − c) = 0 ⇒ c = ȳ − m·x̄.',
          '3. Substitute c into ∂J/∂m = −2 Σ xᵢ(yᵢ − m·xᵢ − ȳ + m·x̄) = 0 to isolate m.',
          '4. Closed-form optimum yields m = Σ(xᵢ−x̄)(yᵢ−ȳ) / Σ(xᵢ−x̄)², guaranteed unique convex minimum when Var(x) > 0.',
        ],
        symbols: [
          { symbol: 'xᵢ, yᵢ', meaning: `Values of "${featName}" and "${targetCol}" on training row i` },
          { symbol: 'x̄, ȳ', meaning: `Training sample means (${fmt(meanX)} and ${fmt(meanY)})` },
          { symbol: 'm, c', meaning: `Learned slope (${fmt(m)}) and intercept (${fmt(c)})` },
        ],
        steps: [
          {
            stepNumber: 1,
            title: 'Compute Training Means (x̄, ȳ)',
            subtitle: `Averaging ${nTr} training rows from ${dataset.fileName}`,
            calculationText: `x̄ (${featName}) = ${fmt(meanX)},   ȳ (${targetCol}) = ${fmt(meanY)}`,
            formulaNote: 'x̄ = (1/n) Σ xᵢ,   ȳ = (1/n) Σ yᵢ',
            tableHeaders: ['Row', featName, targetCol, 'xᵢ − x̄', 'yᵢ − ȳ', '(xᵢ−x̄)(yᵢ−ȳ)', '(xᵢ−x̄)²'],
            tableRows: devRows,
          },
          {
            stepNumber: 2,
            title: 'Solve Closed-Form Slope m & Intercept c',
            subtitle: 'Divide covariance numerator by feature variance denominator',
            calculationText: `Σ(xᵢ−x̄)(yᵢ−ȳ) = ${fmt(num)} | Σ(xᵢ−x̄)² = ${fmt(den)} → m = ${fmt(num)} / ${fmt(den)} = ${fmt(m, 4)},  c = ${fmt(meanY)} − (${fmt(m, 4)})(${fmt(meanX)}) = ${fmt(c, 4)}`,
            formulaNote: `Fitted Line: ŷ = ${fmt(m, 4)} · ${featName} + ${fmt(c, 4)}`,
          },
          {
            stepNumber: 3,
            title: 'Predict & Compute Residuals on Held-Out Test Rows',
            subtitle: `Evaluating ${nTe} unseen test rows`,
            calculationText: `Row #1: ŷ₁ = ${fmt(m)}(${fmt(x1Te[0])}) + ${fmt(c)} = ${fmt(preds[0])}, Actual = ${fmt(yte[0])}, Residual e₁ = ${fmt(err0)}`,
            formulaNote: `SSE = ${fmt(sse)} | MSE = ${fmt(metrics.mse)} | RMSE = ${fmt(metrics.rmse)} | R² = ${fmt(metrics.r2, 4)}`,
            tableHeaders: ['Test Row', featName, `Actual ${targetCol}`, 'Predicted ŷ', 'Residual (y−ŷ)', 'Squared Error (y−ŷ)²'],
            tableRows: yte.slice(0, 6).map((y, i) => [
              `#${i + 1}`,
              fmt(x1Te[i]),
              fmt(y),
              fmt(preds[i]),
              fmt(y - preds[i]),
              fmt((y - preds[i]) ** 2),
            ]),
          },
          {
            stepNumber: 4,
            title: 'Gradient Descent Convergence Check',
            subtitle: 'Iterative cost reduction matches exact OLS minimum',
            calculationText: `Cost starts at ${fmt(fitGrad.lossHistory[0]?.cost ?? 0)} and converges smoothly toward minimum MSE.`,
            formulaNote: 'w := w − α · (2/n) Σ (ŷᵢ − yᵢ)xᵢ',
          },
        ],
        intermediateSummary: [
          { label: 'Mean x̄', value: fmt(meanX) },
          { label: 'Mean ȳ', value: fmt(meanY) },
          { label: 'Slope m', value: fmt(m, 4) },
          { label: 'Intercept c', value: fmt(c, 4) },
          { label: 'Test SSE', value: fmt(sse) },
          { label: 'Test MSE', value: fmt(metrics.mse) },
          { label: 'Test RMSE', value: fmt(metrics.rmse) },
          { label: 'Test R²', value: fmt(metrics.r2, 4) },
        ],
        finalOutputSummary: `ŷ = ${fmt(m)}·(${featName}) + ${fmt(c)} | Test RMSE = ${fmt(metrics.rmse)}, R² = ${fmt(metrics.r2, 4)}`,
        finalRowsHeaders: ['Test Row', featName, `Actual ${targetCol}`, 'Predicted ŷ', 'Residual', 'Sq Error'],
        finalRows: yte.slice(0, 8).map((y, i) => [`#${i + 1}`, fmt(x1Te[i]), fmt(y), fmt(preds[i]), fmt(y - preds[i]), fmt((y - preds[i]) ** 2)]),
        visual: {
          kind: 'regression-fit',
          title: `Simple Linear Fit: ${featName} vs ${targetCol}`,
          xLabel: featName,
          yLabel: targetCol,
          scatter: x1Te.map((x, i) => ({ x, y: yte[i] })),
          line: {
            x1: Math.min(...x1Te),
            y1: m * Math.min(...x1Te) + c,
            x2: Math.max(...x1Te),
            y2: m * Math.max(...x1Te) + c,
          },
        },
        pythonCode: `import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import ${scalingMethod === 'minmax' ? 'MinMaxScaler' : scalingMethod === 'robust' ? 'RobustScaler' : 'StandardScaler'}
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("${dataset.fileName}")
X = df[["${selectedFeatureCols[0]}"]]
y = df["${targetCol}"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=${session.testRatio}, random_state=${session.randomState})
${scalingMethod !== 'none' ? `scaler = ${scalingMethod === 'minmax' ? 'MinMaxScaler' : scalingMethod === 'robust' ? 'RobustScaler' : 'StandardScaler'}()\nX_train_s = scaler.fit_transform(X_train)\nX_test_s = scaler.transform(X_test)` : 'X_train_s, X_test_s = X_train, X_test'}
model = LinearRegression().fit(X_train_s, y_train)
preds = model.predict(X_test_s)
print("Slope m:", model.coef_[0], "Intercept c:", model.intercept_)
print("RMSE:", mean_squared_error(y_test, preds) ** 0.5, "R2:", r2_score(y_test, preds))`,
        pythonOutput: `Slope m: ${fmt(m, 4)}   Intercept c: ${fmt(c, 4)}\nTest MSE: ${fmt(metrics.mse)}   Test RMSE: ${fmt(metrics.rmse)}   Test R2: ${fmt(metrics.r2, 4)}`,
        learningCheck: makeNumericMcq(
          err0 * err0,
          '',
          `On Test Row #1, Actual ${targetCol} = ${fmt(yte[0])} and Predicted ŷ₁ = ${fmt(preds[0])} (Residual e₁ = ${fmt(err0)}). What is the Squared Error (y₁ − ŷ₁)²?`,
          `Squared Error = (${fmt(yte[0])} − ${fmt(preds[0])})² = (${fmt(err0)})² = ${fmt(err0 * err0)}.`,
        ),
      };
    }

    // Dedicated Epsilon-Support Vector Regression (SVR)
    if (algorithmId === 'svr') {
      const C = Math.max(0.1, params.lambda);
      const epsNorm = 0.1;
      const svr = fitSVR(Xtr, ytr, C, epsNorm, 160);
      const preds = svr.predict(Xte);
      const metrics = computeRegressionMetrics(yte, preds, fNames.length);
      const sse = yte.reduce((s, y, i) => s + (y - preds[i]) ** 2, 0);
      const l2Norm = svr.weights.reduce((s, w) => s + w * w, 0);
      const eps = svr.epsilonTube;

      return {
        ...baseInfo,
        compatible: true,
        definition: `Support Vector Regression fits a flat hyperplane ŷ = wᵀx + b that ignores small errors inside an ±ε tube (${fmt(eps, 3)} units) and penalizes excess errors linearly with C=${fmt(C, 2)}.`,
        purpose: 'Learn a flat, outlier-resistant regression boundary bounded by Support Vectors outside the ±ε margin.',
        conceptSummary: `Subgradient optimization found ${svr.supportVectorCount}/${nTr} Support Vectors lying near or outside ±${fmt(eps, 3)} ${targetCol} margin.`,
        objectiveLatex: 'J(w,b) = \\frac{1}{2}\\|w\\|_2^2 + \\frac{C}{n} \\sum_{i=1}^n \\max\\left(0, |\\hat{y}_i - y_i| - \\varepsilon\\right)',
        formulaLatex: '\\hat{y}(x) = w^T x + b, \\quad L_\\varepsilon(e) = \\max(0, |e| - \\varepsilon)',
        derivationSteps: [
          '1. Regularize model flatness by minimizing ½||w||² (smaller weights produce a flatter regression hyperplane).',
          '2. Introduce an ε-insensitive tube around ŷᵢ: residuals inside [−ε, +ε] incur ZERO loss and zero gradient.',
          '3. For samples outside |ŷᵢ − yᵢ| > ε, apply linear hinge penalty C(|ŷᵢ − yᵢ| − ε) instead of squaring outliers.',
          '4. Take subgradients ∂J/∂w = w/C + (C/n)·sign(ŷᵢ − yᵢ)·xᵢ for violating points only (the Support Vectors).',
        ],
        symbols: [
          { symbol: 'w, b', meaning: `Learned SVR weights (||w||²=${fmt(l2Norm)}) & bias b=${fmt(svr.bias)}` },
          { symbol: 'ε tube', meaning: `Zero-loss tolerance band ±${fmt(eps, 3)} around ŷ` },
          { symbol: 'C', meaning: `Slack error penalty (${fmt(C, 2)}) — higher C tightens fit` },
          { symbol: 'SV count', meaning: `${svr.supportVectorCount} active support vectors on/outside tube` },
        ],
        steps: [
          {
            stepNumber: 1,
            title: 'Construct Standardized ε-Tube & Subgradient Primal Solver',
            subtitle: `C = ${fmt(C, 2)}, ε-tube = ±${fmt(eps, 3)} ${targetCol}`,
            calculationText: `Minimized ½||w||² + C·mean(max(0, |e| − ε)) across ${nTr} training rows.`,
            formulaNote: `Active Support Vectors = ${svr.supportVectorCount} of ${nTr} training rows`,
            tableHeaders: ['Feature', 'Weight wⱼ', 'Flatness Impact'],
            tableRows: fNames.slice(0, 8).map((fn, j) => [
              fn,
              fmt(svr.weights[j] ?? 0, 4),
              Math.abs(svr.weights[j] ?? 0) > 0.01 ? 'Active Slope' : 'Near-Flat',
            ]),
          },
          {
            stepNumber: 2,
            title: 'Evaluate Test Residuals Against ε-Insensitive Hinge Loss',
            subtitle: `${nTe} held-out test rows`,
            calculationText: `Test Row #1: Actual=${fmt(yte[0])}, Pred=${fmt(preds[0])}, |e|=${fmt(Math.abs(yte[0] - preds[0]))}, Hinge Excess=${fmt(Math.max(0, Math.abs(yte[0] - preds[0]) - eps))}.`,
            formulaNote: `SSE = ${fmt(sse)} | RMSE = ${fmt(metrics.rmse)} | R² = ${fmt(metrics.r2, 4)}`,
            tableHeaders: ['Test Row', `Actual ${targetCol}`, 'Predicted ŷ', '|Error|', `Inside ±${fmt(eps, 2)}?`],
            tableRows: yte.slice(0, 6).map((y, i) => {
              const absE = Math.abs(y - preds[i]);
              return [`#${i + 1}`, fmt(y), fmt(preds[i]), fmt(absE), absE <= eps ? 'Yes (0 loss)' : `No (+${fmt(absE - eps)})`];
            }),
          },
        ],
        intermediateSummary: [
          { label: 'Bias b', value: fmt(svr.bias, 4) },
          { label: '±ε Tube Width', value: fmt(eps, 3) },
          { label: 'Support Vectors', value: `${svr.supportVectorCount}/${nTr}` },
          { label: 'L2 Norm ||w||²', value: fmt(l2Norm) },
          { label: 'Test MAE', value: fmt(metrics.mae) },
          { label: 'Test RMSE', value: fmt(metrics.rmse) },
          { label: 'Test R²', value: fmt(metrics.r2, 4) },
        ],
        finalOutputSummary: `SVR Test RMSE = ${fmt(metrics.rmse)}, R² = ${fmt(metrics.r2, 4)} (${svr.supportVectorCount} SVs)`,
        finalRowsHeaders: ['Test Row', `Actual ${targetCol}`, 'Predicted ŷ', 'Residual (y−ŷ)', 'ε-Hinge Loss'],
        finalRows: yte.slice(0, 8).map((y, i) => [
          `#${i + 1}`,
          fmt(y),
          fmt(preds[i]),
          fmt(y - preds[i]),
          fmt(Math.max(0, Math.abs(y - preds[i]) - eps)),
        ]),
        visual: {
          kind: 'cost-curve',
          title: 'SVR Primal ε-Hinge Loss Convergence',
          xLabel: 'Epoch',
          yLabel: 'Primal Objective J(w,b)',
          curve: svr.lossHistory.map((p) => ({ x: p.iter, y: p.cost })),
        },
        pythonCode: `from sklearn.model_selection import train_test_split
from sklearn.preprocessing import ${scalingMethod === 'minmax' ? 'MinMaxScaler' : scalingMethod === 'robust' ? 'RobustScaler' : 'StandardScaler'}
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

scaler = ${scalingMethod === 'minmax' ? 'MinMaxScaler' : scalingMethod === 'robust' ? 'RobustScaler' : 'StandardScaler'}()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
model = SVR(kernel="linear", C=${fmt(C, 2)}, epsilon=0.1).fit(X_train_s, y_train)
preds = model.predict(X_test_s)
print("Support Vectors:", len(model.support_), "RMSE:", mean_squared_error(y_test, preds) ** 0.5)`,
        pythonOutput: `Support Vectors: ${svr.supportVectorCount}/${nTr}   Test RMSE: ${fmt(metrics.rmse)}   Test R2: ${fmt(metrics.r2, 4)}`,
        learningCheck: makeNumericMcq(
          Number(Math.max(0, Math.abs(yte[0] - preds[0]) - eps).toFixed(3)),
          '',
          `If Test Row #1 has |y₁ − ŷ₁| = ${fmt(Math.abs(yte[0] - preds[0]))} and SVR tube radius ε = ${fmt(eps, 3)}, what is the ε-insensitive hinge loss max(0, |e| − ε)?`,
          `max(0, ${fmt(Math.abs(yte[0] - preds[0]))} − ${fmt(eps, 3)}) = ${fmt(Math.max(0, Math.abs(yte[0] - preds[0]) - eps))}.`,
        ),
      };
    }

    // Multiple / Polynomial / Ridge / Lasso / Elastic Net
    if (
      ['multiple-linear-regression', 'polynomial-regression', 'ridge-regression', 'lasso-regression', 'elastic-net'].includes(
        algorithmId,
      )
    ) {
      let weights: number[] = [];
      let bias = 0;
      let preds: number[] = [];
      let lossHistory: { iter: number; cost: number }[] = [];
      let featureLabels = fNames;

      if (algorithmId === 'polynomial-regression') {
        const fit = fitPolynomialRegression(Xtr, ytr, params.degree, 1e-2, fNames);
        weights = fit.weights;
        bias = fit.bias;
        preds = fit.predict(Xte);
        lossHistory = fit.lossHistory;
        featureLabels = fit.featureNames;
      } else if (algorithmId === 'ridge-regression') {
        const fit = fitLinearOrRidge(Xtr, ytr, params.lambda);
        weights = fit.weights;
        bias = fit.bias;
        preds = fit.predict(Xte);
        lossHistory = fit.lossHistory;
      } else if (algorithmId === 'lasso-regression') {
        const fit = fitLasso(Xtr, ytr, params.lambda * 0.25);
        weights = fit.weights;
        bias = fit.bias;
        preds = fit.predict(Xte);
        lossHistory = fit.lossHistory;
      } else if (algorithmId === 'elastic-net') {
        const fit = fitElasticNet(Xtr, ytr, params.lambda * 0.25, params.l1Ratio);
        weights = fit.weights;
        bias = fit.bias;
        preds = fit.predict(Xte);
        lossHistory = fit.lossHistory;
      } else {
        const fit = fitLinearOrRidge(Xtr, ytr, 1e-5);
        weights = fit.weights;
        bias = fit.bias;
        preds = fit.predict(Xte);
        lossHistory = fit.lossHistory;
      }

      const metrics = computeRegressionMetrics(yte, preds, featureLabels.length);
      const sse = yte.reduce((s, y, i) => s + (y - preds[i]) ** 2, 0);
      const Xt = transpose(Xtr.map((r) => [1, ...r]));
      const XtX = matMul(Xt, Xtr.map((r) => [1, ...r]));
      const l2Norm = weights.reduce((s, w) => s + w * w, 0);
      const l1Norm = weights.reduce((s, w) => s + Math.abs(w), 0);
      const zeroWeights = weights.filter((w) => Math.abs(w) < 1e-4).length;

      const isRidge = algorithmId === 'ridge-regression';
      const isLasso = algorithmId === 'lasso-regression';
      const isElastic = algorithmId === 'elastic-net';
      const isPoly = algorithmId === 'polynomial-regression';

      const formulaLatex = isRidge
        ? 'w = (X^T X + \\lambda I)^{-1} X^T y'
        : isLasso
        ? 'J(w) = \\frac{1}{2n}\\|y - Xw\\|_2^2 + \\lambda \\sum_{j=1}^p |w_j|'
        : isElastic
        ? 'J(w) = \\frac{1}{2n}\\|y - Xw\\|_2^2 + \\alpha\\rho\\|w\\|_1 + \\frac{\\alpha(1-\\rho)}{2}\\|w\\|_2^2'
        : isPoly
        ? `\\hat{y} = b + \\sum w_j \\phi_j(x), \\quad \\text{degree } d=${params.degree}`
        : '\\beta = (X^T X)^{-1} X^T y';

      const derivationSteps = isRidge
        ? [
            '1. Add L2 shrinkage penalty λ||w||₂² to the least-squares objective: J(w) = ||y − Xw||₂² + λ||w||₂².',
            '2. Take gradient wrt w: ∇J(w) = −2Xᵀ(y − Xw) + 2λw = 0.',
            '3. Factor out w: (XᵀX + λI)w = Xᵀy.',
            '4. Because λ > 0 adds positive weight to every diagonal eigenvalue, (XᵀX + λI) is strictly invertible even with collinear features.',
          ]
        : isLasso
        ? [
            '1. Form L1-penalized convex objective: J(w) = (1/2n)||y − Xw||₂² + λ||w||₁.',
            '2. Because |wⱼ| is non-differentiable at wⱼ = 0, use subgradient ∂|wⱼ| ∈ {−1, [−1,1], +1} per coordinate.',
            '3. Setting partial residual correlation ρⱼ = Σ xᵢⱼ(yᵢ − ŷ₋ⱼ) gives exact soft-threshold update wⱼ = S(ρⱼ, nλ) / ||xⱼ||₂².',
            '4. Whenever |ρⱼ| ≤ nλ, coordinate wⱼ snaps cleanly to exact zero, performing sparse feature selection.',
          ]
        : isElastic
        ? [
            '1. Combine L1 sparsity and L2 grouping: J(w) = (1/2n)||y − Xw||₂² + αρ||w||₁ + α(1−ρ)/2 ||w||₂².',
            '2. For coordinate j, denominator gains L2 term + nα(1−ρ) while numerator uses L1 soft-threshold nαρ.',
            '3. Update: wⱼ = S(ρⱼ, nαρ) / (||xⱼ||₂² + nα(1−ρ)), sharing weights stably across correlated predictors.',
          ]
        : isPoly
        ? [
            `1. Map raw features x into nonlinear basis φ(x) up to degree d = ${params.degree} (squares and interactions).`,
            '2. Problem remains linear in transformed weights w: ŷ = b + wᵀφ(x).',
            '3. Solve Ridge-stabilized normal equation w = (ΦᵀΦ + λI)⁻¹Φᵀy on scaled training rows.',
          ]
        : [
            '1. Stack intercept 1 and p predictors into design matrix X ∈ ℝⁿˣ⁽ᵖ⁺¹⁾ and target vector y ∈ ℝⁿ.',
            '2. Minimize sum of squared residuals SSE(β) = (y − Xβ)ᵀ(y − Xβ) = yᵀy − 2βᵀXᵀy + βᵀXᵀXβ.',
            '3. Set gradient ∇_β SSE = −2Xᵀy + 2XᵀXβ = 0 ⇒ Normal Equations XᵀXβ = Xᵀy.',
            '4. Solve β = (XᵀX)⁻¹Xᵀy for the exact closed-form global minimum.',
          ];

      return {
        ...baseInfo,
        compatible: true,
        definition: `${algorithmName} models "${targetCol}" using ${featureLabels.length} feature terms derived from your selected X columns.`,
        purpose: isRidge
          ? 'Shrink correlated weights smoothly with L2 penalty λ to prevent overfitting.'
          : isLasso
          ? 'Perform automatic feature selection by driving weak coefficients to exact zero.'
          : isPoly
          ? `Capture non-linear curvature by expanding input features up to polynomial degree ${params.degree}.`
          : 'Estimate multi-feature weights jointly in matrix form.',
        conceptSummary: isLasso
          ? `Coordinate descent soft-thresholding zeroed out ${zeroWeights} of ${weights.length} feature weights at λ=${fmt(params.lambda * 0.25, 2)}.`
          : 'Constructs the design matrix X, solves the regularized normal equations / coordinate updates, and evaluates test residuals.',
        objectiveLatex: formulaLatex,
        formulaLatex,
        derivationSteps,
        symbols: [
          { symbol: 'X', meaning: `Training feature matrix (${nTr} × ${featureLabels.length})` },
          { symbol: 'w, b', meaning: `Learned coefficient vector & intercept (b = ${fmt(bias)})` },
          { symbol: 'λ', meaning: `Regularization strength (${fmt(params.lambda, 2)})` },
        ],
        steps: [
          {
            stepNumber: 1,
            title: isPoly ? `Expand Polynomial Basis (Degree ${params.degree})` : 'Build Design Matrix X & Compute XᵀX',
            subtitle: `Using ${featureLabels.length} terms on ${nTr} training rows`,
            calculationText: `Top-left block of XᵀX has diagonal entries [${XtX.slice(0, 3).map((r, idx) => fmt(r[idx], 1)).join(', ')}].`,
            formulaNote: isPoly ? `Expanded terms: ${featureLabels.slice(0, 6).join(', ')}` : `Features: ${featureLabels.join(', ')}`,
            tableHeaders: ['Feature / Term', 'Learned Weight wⱼ', '|wⱼ| Magnitude', 'Status'],
            tableRows: featureLabels.slice(0, 8).map((fn, j) => [
              fn,
              fmt(weights[j] ?? 0, 4),
              fmt(Math.abs(weights[j] ?? 0), 4),
              Math.abs(weights[j] ?? 0) < 1e-4 ? 'Zeroed (Sparse)' : 'Active',
            ]),
          },
          {
            stepNumber: 2,
            title: isRidge || isLasso || isElastic ? 'Apply Regularization Penalty & Solve Weights' : 'Solve Normal Equation (XᵀX)⁻¹Xᵀy',
            subtitle: `Intercept b = ${fmt(bias, 4)} | Σ|w| = ${fmt(l1Norm)} | Σw² = ${fmt(l2Norm)}`,
            calculationText: `Bias b = ${fmt(bias, 4)}. Regularized penalty cost adds ${isRidge ? `λΣw² = ${fmt(params.lambda * l2Norm)}` : `λΣ|w| = ${fmt(params.lambda * 0.25 * l1Norm)}`}.`,
            formulaNote: `Cost converged from ${fmt(lossHistory[0]?.cost ?? 0)} to ${fmt(lossHistory[lossHistory.length - 1]?.cost ?? 0)}`,
          },
          {
            stepNumber: 3,
            title: 'Compute Held-Out Test Predictions & Error Metrics',
            subtitle: `${nTe} test predictions evaluated against actual "${targetCol}"`,
            calculationText: `SSE = ${fmt(sse)} | MSE = ${fmt(metrics.mse)} | RMSE = ${fmt(metrics.rmse)} | MAE = ${fmt(metrics.mae)} | R² = ${fmt(metrics.r2, 4)}`,
            formulaNote: `Adjusted R² = ${fmt(metrics.adjustedR2, 4)} (accounts for ${featureLabels.length} predictors)`,
            tableHeaders: ['Test Row', `Actual ${targetCol}`, 'Predicted ŷ', 'Error (y−ŷ)', 'Sq Error'],
            tableRows: yte.slice(0, 6).map((y, i) => [`#${i + 1}`, fmt(y), fmt(preds[i]), fmt(y - preds[i]), fmt((y - preds[i]) ** 2)]),
          },
        ],
        intermediateSummary: [
          { label: 'Intercept b', value: fmt(bias, 4) },
          { label: 'L1 Norm Σ|w|', value: fmt(l1Norm) },
          { label: 'L2 Norm Σw²', value: fmt(l2Norm) },
          { label: 'Active Weights', value: `${weights.length - zeroWeights}/${weights.length}` },
          { label: 'Test MAE', value: fmt(metrics.mae) },
          { label: 'Test RMSE', value: fmt(metrics.rmse) },
          { label: 'Test R²', value: fmt(metrics.r2, 4) },
          { label: 'Adjusted R²', value: fmt(metrics.adjustedR2, 4) },
        ],
        finalOutputSummary: `Test RMSE = ${fmt(metrics.rmse)}, MAE = ${fmt(metrics.mae)}, R² = ${fmt(metrics.r2, 4)}`,
        finalRowsHeaders: ['Test Row', `Actual ${targetCol}`, 'Predicted ŷ', 'Residual (y−ŷ)', 'Abs Error |y−ŷ|'],
        finalRows: yte.slice(0, 8).map((y, i) => [`#${i + 1}`, fmt(y), fmt(preds[i]), fmt(y - preds[i]), fmt(Math.abs(y - preds[i]))]),
        visual: {
          kind: 'cost-curve',
          title: `${algorithmName} Cost Convergence`,
          xLabel: 'Iteration',
          yLabel: 'Objective Cost J(w)',
          curve: lossHistory.map((p) => ({ x: p.iter, y: p.cost })),
        },
        pythonCode: `from sklearn.preprocessing import ${isPoly ? 'PolynomialFeatures, ' : ''}${scalingMethod === 'minmax' ? 'MinMaxScaler' : scalingMethod === 'robust' ? 'RobustScaler' : 'StandardScaler'}
from sklearn.linear_model import ${isRidge ? 'Ridge' : isLasso ? 'Lasso' : isElastic ? 'ElasticNet' : 'LinearRegression'}

scaler = ${scalingMethod === 'minmax' ? 'MinMaxScaler' : scalingMethod === 'robust' ? 'RobustScaler' : 'StandardScaler'}()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
${isPoly ? `poly = PolynomialFeatures(degree=${params.degree})\nX_train_fit = poly.fit_transform(X_train_scaled)\nX_test_fit = poly.transform(X_test_scaled)\nmodel = LinearRegression().fit(X_train_fit, y_train)\npreds = model.predict(X_test_fit)` : `model = ${isRidge ? `Ridge(alpha=${params.lambda})` : isLasso ? `Lasso(alpha=${(params.lambda * 0.25).toFixed(2)})` : isElastic ? `ElasticNet(alpha=${(params.lambda * 0.25).toFixed(2)}, l1_ratio=${params.l1Ratio})` : 'LinearRegression()'}.fit(X_train_scaled, y_train)\npreds = model.predict(X_test_scaled)`}`,
        pythonOutput: `Intercept: ${fmt(bias, 4)}   Test RMSE: ${fmt(metrics.rmse)}   Test R2: ${fmt(metrics.r2, 4)}`,
        learningCheck: makeNumericMcq(
          metrics.rmse,
          '',
          `If Test MSE on your active dataset is ${fmt(metrics.mse)}, what is the Test RMSE = √MSE?`,
          `RMSE = √(${fmt(metrics.mse)}) = ${fmt(metrics.rmse)}.`,
        ),
      };
    }

    // KNN Regression, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, XGBoost, LightGBM, CatBoost
    let preds: number[] = [];
    let lossHistory: { iter: number; cost: number }[] = [];
    if (algorithmId === 'knn-regression') {
      preds = knnPredictRegression(Xtr, ytr, Xte, params.k);
    } else if (algorithmId === 'decision-tree-regression') {
      preds = fitDecisionTreeRegressor(Xtr, ytr, 4, 3).predict(Xte);
    } else if (algorithmId === 'random-forest-regression') {
      preds = fitRandomForestRegressor(Xtr, ytr, 12, 4).predict(Xte);
    } else {
      const gb = fitGradientBoostingRegressor(Xtr, ytr, 15, params.alphaLr);
      preds = gb.predict(Xte);
      lossHistory = gb.lossHistory;
    }

    const metrics = computeRegressionMetrics(yte, preds, fNames.length);
    const q = Xte[0];
    const distances = Xtr.map((r, idx) => ({
      idx,
      dist: Math.sqrt(r.reduce((s, v, j) => s + (v - q[j]) ** 2, 0)),
      y: ytr[idx],
    })).sort((a, b) => a.dist - b.dist);

    const isKnn = algorithmId === 'knn-regression';
    const rootVar = ytr.reduce((s, y) => s + (y - meanY) ** 2, 0) / nTr;

    return {
      ...baseInfo,
      compatible: true,
      definition: isKnn
        ? `Predicts "${targetCol}" by averaging the target values of the K=${params.k} closest training samples in feature space.`
        : `${algorithmName} recursively partitions (or boosts residuals over) your selected X features to predict "${targetCol}".`,
      purpose: isKnn
        ? 'Non-parametric local neighborhood averaging.'
        : 'Capture non-linear feature interactions and threshold rules.',
      conceptSummary: isKnn
        ? `Measures Euclidean distance from each test sample to all ${nTr} training samples, picks the ${params.k} nearest neighbors, and computes their mean ${targetCol}.`
        : `Starts from root variance ${fmt(rootVar)} and reduces MSE via recursive splits (or residual boosting steps).`,
      objectiveLatex: isKnn
        ? '\\hat{y}(x_q) = \\frac{1}{K} \\sum_{i \\in N_K(x_q)} y_i'
        : 'MSE_{node} = \\frac{1}{n} \\sum (y_i - \\bar{y}_{node})^2',
      formulaLatex: isKnn
        ? 'd(x, x_i) = \\sqrt{\\sum_{j=1}^p (x_j - x_{i,j})^2}'
        : 'F_m(x) = F_{m-1}(x) + \\eta \\cdot h_m(x)',
      derivationSteps: isKnn
        ? [
            '1. Store scaled training pairs (xᵢ, yᵢ) with zero global parametric weights.',
            '2. Compute Euclidean distance d(x_q, xᵢ) from query sample x_q to every training row.',
            `3. Select the K=${params.k} smallest-distance neighbors N_K(x_q) and average their targets yᵢ.`,
          ]
        : [
            '1. Start with constant baseline prediction F₀(x) = ȳ minimizing total training SSE.',
            '2. At stage m (or tree node), split features where reduction in weighted child MSE Variance is maximized.',
            '3. In Gradient Boosting, fit weak regressor h_m(x) to negative gradient (pseudo-residual rᵢ = yᵢ − F_{m−1}(xᵢ)) and update F_m = F_{m−1} + η·h_m.',
          ],
      symbols: [
        { symbol: 'K', meaning: `Neighbors selected (${params.k})` },
        { symbol: 'η / α', meaning: `Learning rate (${fmt(params.alphaLr, 2)})` },
      ],
      steps: [
        {
          stepNumber: 1,
          title: isKnn ? 'Compute Distances from Test Row #1 to Training Rows' : 'Compute Root Node Mean & MSE Variance',
          subtitle: isKnn ? `Query features (${fNames.slice(0, 3).join(', ')})` : `Baseline prediction = ȳ = ${fmt(meanY)}`,
          calculationText: isKnn
            ? `Closest neighbor is Train Row #${distances[0].idx + 1} with distance d = ${fmt(distances[0].dist)} and y = ${fmt(distances[0].y)}.`
            : `Root MSE before any split = ${fmt(rootVar)}.`,
          formulaNote: isKnn ? `Sorted top ${params.k} neighbors shown below` : `Residual rᵢ = yᵢ − ${fmt(meanY)}`,
          tableHeaders: isKnn ? ['Rank', 'Train Row', 'Euclidean Dist', `Train ${targetCol}`] : ['Train Row', `Actual ${targetCol}`, 'Baseline ȳ', 'Initial Residual'],
          tableRows: isKnn
            ? distances.slice(0, Math.max(params.k, 5)).map((d, rank) => [`#${rank + 1}`, `Row ${d.idx + 1}`, fmt(d.dist), fmt(d.y)])
            : ytr.slice(0, 5).map((y, i) => [`#${i + 1}`, fmt(y), fmt(meanY), fmt(y - meanY)]),
        },
        {
          stepNumber: 2,
          title: isKnn ? `Average Top K=${params.k} Neighbors` : 'Fit Splits / Residual Learners & Evaluate Test Set',
          subtitle: 'Final prediction & test error audit',
          calculationText: isKnn
            ? `Mean of top ${params.k} neighbors = (${distances.slice(0, params.k).map((d) => fmt(d.y)).join(' + ')}) / ${params.k} = ${fmt(preds[0])}.`
            : `Test RMSE = ${fmt(metrics.rmse)} | Test MAE = ${fmt(metrics.mae)} | R² = ${fmt(metrics.r2, 4)}`,
          formulaNote: `Test R² = ${fmt(metrics.r2, 4)} across ${nTe} held-out rows`,
          tableHeaders: ['Test Row', `Actual ${targetCol}`, 'Predicted ŷ', 'Residual', 'Sq Error'],
          tableRows: yte.slice(0, 6).map((y, i) => [`#${i + 1}`, fmt(y), fmt(preds[i]), fmt(y - preds[i]), fmt((y - preds[i]) ** 2)]),
        },
      ],
      intermediateSummary: [
        { label: 'Baseline Mean ȳ', value: fmt(meanY) },
        { label: 'Root Variance', value: fmt(rootVar) },
        { label: 'Test MAE', value: fmt(metrics.mae) },
        { label: 'Test RMSE', value: fmt(metrics.rmse) },
        { label: 'Test R²', value: fmt(metrics.r2, 4) },
      ],
      finalOutputSummary: `Test RMSE = ${fmt(metrics.rmse)}, R² = ${fmt(metrics.r2, 4)}`,
      finalRowsHeaders: ['Test Row', `Actual ${targetCol}`, 'Predicted ŷ', 'Residual'],
      finalRows: yte.slice(0, 8).map((y, i) => [`#${i + 1}`, fmt(y), fmt(preds[i]), fmt(y - preds[i])]),
      visual:
        lossHistory.length > 1
          ? {
              kind: 'cost-curve',
              title: `${algorithmName} Boosting Loss Curve`,
              xLabel: 'Boosting Round',
              yLabel: 'MSE Cost',
              curve: lossHistory.map((p) => ({ x: p.iter, y: p.cost })),
            }
          : {
              kind: 'regression-fit',
              title: `Actual vs Predicted ${targetCol}`,
              xLabel: 'Actual y',
              yLabel: 'Predicted ŷ',
              scatter: yte.map((y, i) => ({ x: y, y: preds[i] })),
              line: {
                x1: Math.min(...yte),
                y1: Math.min(...yte),
                x2: Math.max(...yte),
                y2: Math.max(...yte),
              },
            },
      pythonCode: `from sklearn.preprocessing import StandardScaler
from sklearn.${isKnn ? 'neighbors' : algorithmId.includes('tree') ? 'tree' : 'ensemble'} import ${isKnn ? 'KNeighborsRegressor' : algorithmId.includes('tree') ? 'DecisionTreeRegressor' : algorithmId.includes('random-forest') ? 'RandomForestRegressor' : 'GradientBoostingRegressor'}
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model = ${isKnn ? `KNeighborsRegressor(n_neighbors=${params.k})` : algorithmId.includes('tree') ? 'DecisionTreeRegressor(max_depth=4, random_state=42)' : algorithmId.includes('random-forest') ? 'RandomForestRegressor(n_estimators=100, random_state=42)' : `GradientBoostingRegressor(learning_rate=${params.alphaLr}, random_state=42)`}.fit(X_train_scaled, y_train)
preds = model.predict(X_test_scaled)
print("RMSE:", mean_squared_error(y_test, preds) ** 0.5, "R2:", r2_score(y_test, preds))`,
      pythonOutput: `Test MAE: ${fmt(metrics.mae)}   Test RMSE: ${fmt(metrics.rmse)}   Test R2: ${fmt(metrics.r2, 4)}`,
      learningCheck: makeNumericMcq(
        isKnn
          ? distances.slice(0, params.k).reduce((s, d) => s + d.y, 0) / params.k
          : metrics.mae,
        '',
        isKnn
          ? `Using K=${params.k} nearest neighbors with ${targetCol} values [${distances.slice(0, params.k).map((d) => fmt(d.y)).join(', ')}], what is the predicted value?`
          : `Given Test MAE = ${fmt(metrics.mae)} and Test RMSE = ${fmt(metrics.rmse)}, what is the exact MAE reported on your test split?`,
        isKnn
          ? `Average of [${distances.slice(0, params.k).map((d) => fmt(d.y)).join(', ')}] = ${fmt(preds[0])}.`
          : `MAE = (1/n) Σ |yᵢ − ŷᵢ| = ${fmt(metrics.mae)}.`,
      ),
    };
  }

  // ===================== CLASSIFICATION MATHEMATICAL WORKING =====================
  if (category === 'classification' && targetCol) {
    const ytr = splitResult.trainRows.map((r) => String(r[targetCol] ?? ''));
    const yte = splitResult.testRows.map((r) => String(r[targetCol] ?? ''));
    const classes = Array.from(new Set(ytr)).sort();
    const posClass = classes[classes.length - 1] ?? '';

    let preds: string[] = [];
    let probas: Record<string, number>[] = [];
    let lossHistory: { iter: number; cost: number }[] = [];

    if (algorithmId === 'logistic-regression' || algorithmId === 'sgd-classifier') {
      const fit = fitLogisticRegression(Xtr, ytr, params.alphaLr, 100);
      probas = fit.predictProba(Xte);
      preds = probas.map((pm) => {
        if (classes.length === 2) {
          return (pm[posClass] ?? 0) >= params.threshold ? posClass : classes[0];
        }
        return Object.entries(pm).sort((a, b) => b[1] - a[1])[0]?.[0] ?? classes[0];
      });
      lossHistory = fit.lossHistory;
    } else if (algorithmId === 'knn-classification') {
      probas = knnPredictClassificationProba(Xtr, ytr, Xte, params.k);
      preds = probas.map((pm) => Object.entries(pm).sort((a, b) => b[1] - a[1])[0]?.[0] ?? classes[0]);
    } else if (algorithmId === 'decision-tree-classification') {
      const fit = fitDecisionTreeClassifier(Xtr, ytr, 4, 3);
      probas = fit.predictProba(Xte);
      preds = fit.predict(Xte);
    } else if (algorithmId === 'random-forest-classification') {
      const fit = fitRandomForestClassifier(Xtr, ytr, 12, 4);
      probas = fit.predictProba(Xte);
      preds = fit.predict(Xte);
    } else if (algorithmId === 'svm') {
      const fit = fitLinearSVM(Xtr, ytr);
      probas = fit.predictProba(Xte);
      preds = fit.predict(Xte);
      lossHistory = fit.lossHistory;
    } else if (algorithmId === 'naive-bayes') {
      const fit = fitGaussianNaiveBayes(Xtr, ytr);
      probas = fit.predictProba(Xte);
      preds = fit.predict(Xte);
    } else if (algorithmId === 'lda-qda') {
      const fit = fitLDA(Xtr, ytr);
      probas = fit.predictProba(Xte);
      preds = fit.predict(Xte);
    } else if (algorithmId === 'adaboost-classification') {
      const fit = fitAdaBoostClassifier(Xtr, ytr, 12);
      probas = fit.predictProba(Xte);
      preds = fit.predict(Xte);
    } else {
      const fit = fitRandomForestClassifier(Xtr, ytr, 14, 4);
      probas = fit.predictProba(Xte);
      preds = fit.predict(Xte);
    }

    const metrics = computeClassificationMetrics(yte, preds, probas);
    const p0 = probas[0]?.[posClass] ?? 0.5;
    const z0 = Math.log(Math.max(1e-6, p0) / Math.max(1e-6, 1 - p0));

    // Entropy / Gini of training split
    const classCounts = classes.map((c) => ytr.filter((y) => y === c).length);
    const giniRoot = 1 - classCounts.reduce((s, cnt) => s + (cnt / ytr.length) ** 2, 0);
    const entropyRoot = -classCounts.reduce((s, cnt) => {
      const p = cnt / ytr.length;
      return p > 0 ? s + p * Math.log2(p) : s;
    }, 0);

    return {
      ...baseInfo,
      compatible: true,
      definition: `${algorithmName} classifies "${targetCol}" (${classes.join(' / ')}) using your ${selectedFeatureCols.length} selected features.`,
      purpose: 'Compute class probabilities or decision margins and minimize classification error.',
      conceptSummary:
        algorithmId === 'decision-tree-classification' || algorithmId === 'random-forest-classification'
          ? `Root Gini Impurity = ${fmt(giniRoot, 4)}, Root Entropy = ${fmt(entropyRoot, 4)}. Splits maximize purity gain.`
          : `Produces calibrated probabilities P(y=${posClass}|x) and evaluates Log Loss (${fmt(metrics.logLoss ?? 0, 4)}) & Confusion Matrix.`,
      objectiveLatex:
        algorithmId === 'svm'
          ? '\\min_{w,b} \\frac{1}{2}\\|w\\|^2 + C \\sum \\max(0, 1 - y_i(w\\cdot x_i + b))'
          : algorithmId === 'decision-tree-classification'
          ? 'Gini = 1 - \\sum_{k} p_k^2, \\quad H = -\\sum_k p_k \\log_2 p_k'
          : 'J(w) = -\\frac{1}{n} \\sum_{i=1}^n [y_i \\log \\hat{p}_i + (1-y_i)\\log(1-\\hat{p}_i)]',
      formulaLatex:
        algorithmId === 'naive-bayes'
          ? 'P(C_k | x) \\propto P(C_k) \\prod_{j=1}^p \\mathcal{N}(x_j; \\mu_{k,j}, \\sigma_{k,j}^2)'
          : '\\hat{p} = \\sigma(z) = \\frac{1}{1 + e^{-(w^T x + b)}}',
      derivationSteps:
        algorithmId === 'svm'
          ? [
              '1. Maximize geometric margin 2/||w|| between classes while slack hinge max(0, 1 − yᵢ(w·xᵢ+b)) penalizes margin violations.',
              '2. Subgradient update steps w toward −w/n when margin ≥ 1, or pulls boundary toward misclassified points when yᵢ(w·xᵢ+b) < 1.',
            ]
          : algorithmId === 'decision-tree-classification' || algorithmId === 'random-forest-classification'
          ? [
              '1. Measure parent node impurity using Gini(t) = 1 − Σ p_k² or Entropy(t) = −Σ p_k log₂(p_k).',
              '2. Test candidate thresholds (f, τ) and pick the split maximizing Information Gain = H(parent) − Σ (n_c/n) H(child).',
            ]
          : algorithmId === 'naive-bayes'
          ? [
              '1. Apply Bayes Theorem P(C_k|x) ∝ P(C_k) P(x|C_k) using conditional independence P(x|C_k) = Π P(x_j|C_k).',
              '2. Estimate Gaussian class mean μ_{k,j} and variance σ²_{k,j} strictly on Train split, then sum log-likelihoods.',
            ]
          : [
              '1. Compute linear logit z = wᵀx + b and map through sigmoid σ(z) = 1/(1 + e^{−z}) ∈ (0,1).',
              '2. Differentiate Binary Cross-Entropy J(w) wrt w: ∂J/∂w = (1/n) Xᵀ(σ(Xw) − y), descending convex log-loss.',
            ],
      symbols: [
        { symbol: 'σ(z)', meaning: 'Sigmoid squashing linear score z into [0, 1]' },
        { symbol: 'τ', meaning: `Decision threshold (${fmt(params.threshold, 2)})` },
        { symbol: 'TP/TN/FP/FN', meaning: `TP=${metrics.tp}, TN=${metrics.tn}, FP=${metrics.fp}, FN=${metrics.fn}` },
      ],
      steps: [
        {
          stepNumber: 1,
          title: 'Inspect Class Priors & Root Impurity',
          subtitle: `Classes in "${targetCol}": ${classes.map((c, idx) => `${c} (${classCounts[idx]})`).join(', ')}`,
          calculationText: `Root Gini = ${fmt(giniRoot, 4)} | Root Shannon Entropy = ${fmt(entropyRoot, 4)} bits.`,
          formulaNote: 'Balanced priors improve threshold calibration.',
          tableHeaders: ['Class Label', 'Train Count', 'Prior P(C)', 'Target Role'],
          tableRows: classes.map((c, idx) => [
            c,
            String(classCounts[idx]),
            fmt(classCounts[idx] / ytr.length),
            c === posClass ? 'Positive Class' : 'Reference Class',
          ]),
        },
        {
          stepNumber: 2,
          title: 'Compute Scores, Probabilities & Threshold Decisions',
          subtitle: `Applying threshold τ = ${fmt(params.threshold, 2)} on held-out Test Rows`,
          calculationText: `Test Row #1: z₁ ≈ ${fmt(z0)} → P(${posClass}) = ${fmt(p0)} → Predicted "${preds[0]}" vs Actual "${yte[0]}".`,
          formulaNote: `Test Log Loss = ${fmt(metrics.logLoss ?? 0, 4)}`,
          tableHeaders: ['Test Row', `Actual ${targetCol}`, `P(${posClass})`, 'Predicted Class', 'Match'],
          tableRows: yte.slice(0, 6).map((y, i) => [
            `#${i + 1}`,
            y,
            fmt(probas[i]?.[posClass] ?? 0),
            preds[i],
            y === preds[i] ? 'Correct' : 'Error',
          ]),
        },
        {
          stepNumber: 3,
          title: 'Confusion Matrix & Evaluation Metrics',
          subtitle: `Accuracy = ${(metrics.accuracy * 100).toFixed(1)}% | Precision = ${(metrics.precision * 100).toFixed(1)}% | Recall = ${(metrics.recall * 100).toFixed(1)}% | F1 = ${(metrics.f1 * 100).toFixed(1)}%`,
          calculationText: `TP = ${metrics.tp}, TN = ${metrics.tn}, FP = ${metrics.fp}, FN = ${metrics.fn}. Specificity = ${(metrics.specificity * 100).toFixed(1)}%.`,
          formulaNote: 'F1 = 2 · (Precision · Recall) / (Precision + Recall)',
        },
      ],
      intermediateSummary: [
        { label: 'Accuracy', value: `${(metrics.accuracy * 100).toFixed(1)}%` },
        { label: 'Precision', value: `${(metrics.precision * 100).toFixed(1)}%` },
        { label: 'Recall', value: `${(metrics.recall * 100).toFixed(1)}%` },
        { label: 'F1 Score', value: `${(metrics.f1 * 100).toFixed(1)}%` },
        { label: 'Log Loss', value: fmt(metrics.logLoss ?? 0, 4) },
        { label: 'Root Entropy', value: fmt(entropyRoot, 3) },
      ],
      finalOutputSummary: `Accuracy = ${(metrics.accuracy * 100).toFixed(1)}% | F1 = ${(metrics.f1 * 100).toFixed(1)}% | Log Loss = ${fmt(metrics.logLoss ?? 0, 4)}`,
      finalRowsHeaders: ['Test Row', `Actual ${targetCol}`, `P(${posClass})`, 'Predicted', 'Status'],
      finalRows: yte.slice(0, 8).map((y, i) => [`#${i + 1}`, y, fmt(probas[i]?.[posClass] ?? 0), preds[i], y === preds[i] ? 'Correct' : 'Misclassified']),
      visual:
        lossHistory.length > 1
          ? {
              kind: 'cost-curve',
              title: `${algorithmName} Training Loss Curve`,
              xLabel: 'Epoch / Iteration',
              yLabel: 'Cross-Entropy / Hinge Loss',
              curve: lossHistory.map((p) => ({ x: p.iter, y: p.cost })),
            }
          : {
              kind: 'bars',
              title: 'Evaluation Metrics (%)',
              xLabel: 'Metric',
              yLabel: 'Score (%)',
              bars: [
                { label: 'Accuracy', value: Number((metrics.accuracy * 100).toFixed(1)) },
                { label: 'Precision', value: Number((metrics.precision * 100).toFixed(1)) },
                { label: 'Recall', value: Number((metrics.recall * 100).toFixed(1)) },
                { label: 'Specificity', value: Number((metrics.specificity * 100).toFixed(1)) },
                { label: 'F1 Score', value: Number((metrics.f1 * 100).toFixed(1)) },
              ],
            },
      pythonCode: `from sklearn.preprocessing import StandardScaler
from sklearn.${algorithmId === 'svm' ? 'svm' : algorithmId === 'knn-classification' ? 'neighbors' : algorithmId === 'naive-bayes' ? 'naive_bayes' : algorithmId.includes('tree') ? 'tree' : algorithmId.includes('forest') || algorithmId.includes('boost') ? 'ensemble' : algorithmId === 'lda-qda' ? 'discriminant_analysis' : 'linear_model'} import ${algorithmId === 'svm' ? 'SVC' : algorithmId === 'knn-classification' ? 'KNeighborsClassifier' : algorithmId === 'naive-bayes' ? 'GaussianNB' : algorithmId.includes('tree') ? 'DecisionTreeClassifier' : algorithmId === 'random-forest-classification' ? 'RandomForestClassifier' : algorithmId === 'adaboost-classification' ? 'AdaBoostClassifier' : algorithmId === 'lda-qda' ? 'LinearDiscriminantAnalysis' : 'LogisticRegression'}
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
clf = ${algorithmId === 'svm' ? 'SVC(probability=True, random_state=42)' : algorithmId === 'knn-classification' ? `KNeighborsClassifier(n_neighbors=${params.k})` : algorithmId === 'naive-bayes' ? 'GaussianNB()' : algorithmId.includes('tree') ? 'DecisionTreeClassifier(max_depth=4, random_state=42)' : algorithmId === 'random-forest-classification' ? 'RandomForestClassifier(n_estimators=100, random_state=42)' : algorithmId === 'adaboost-classification' ? 'AdaBoostClassifier(random_state=42)' : algorithmId === 'lda-qda' ? 'LinearDiscriminantAnalysis()' : 'LogisticRegression(max_iter=1000)'}.fit(X_train_scaled, y_train)
preds = clf.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, preds), "F1:", f1_score(y_test, preds, average="weighted"))`,
      pythonOutput: `Accuracy: ${(metrics.accuracy * 100).toFixed(1)}%   F1: ${(metrics.f1 * 100).toFixed(1)}%   Log Loss: ${fmt(metrics.logLoss ?? 0, 4)}\nTP=${metrics.tp}, TN=${metrics.tn}, FP=${metrics.fp}, FN=${metrics.fn}`,
      learningCheck: makeNumericMcq(
        Number((metrics.accuracy * 100).toFixed(1)),
        '%',
        `Out of ${yte.length} held-out test rows, your model classified ${yte.filter((y, i) => y === preds[i]).length} correctly. What is the Test Accuracy (%)?`,
        `Accuracy = (${yte.filter((y, i) => y === preds[i]).length} / ${yte.length}) × 100 = ${(metrics.accuracy * 100).toFixed(1)}%.`,
      ),
    };
  }

  // ===================== CLUSTERING MATHEMATICAL WORKING =====================
  if (category === 'clustering') {
    if (algorithmId === 'hierarchical-agglomerative') {
      const sampleX = Xtr.slice(0, 14);
      const hier = runHierarchicalClustering(sampleX, 'ward', params.k);
      const cm = computeClusteringMetrics(sampleX, hier.finalAssignments);
      return {
        ...baseInfo,
        compatible: true,
        definition: 'Bottom-up agglomerative clustering that starts with N singleton points and repeatedly merges the closest pair.',
        purpose: 'Discover nested cluster hierarchies without needing pre-specified cluster count.',
        conceptSummary: `Ward linkage merges clusters minimizing the increase in total within-cluster SSE across ${sampleX.length} training rows.`,
        objectiveLatex: '\\Delta(A, B) = \\frac{|A||B|}{|A|+|B|} \\|\\mu_A - \\mu_B\\|^2',
        formulaLatex: 'd_{ward}(A, B) = \\sqrt{\\frac{2|A||B|}{|A|+|B|}} \\|\\mu_A - \\mu_B\\|_2',
        derivationSteps: [
          '1. Initialize N singleton clusters Cᵢ = {xᵢ} with 0 internal variance.',
          '2. Expand SSE(A ∪ B) − SSE(A) − SSE(B) algebraically into Ward merge distance √(2|A||B|/(|A|+|B|)) ||μ_A − μ_B||.',
          '3. Merge closest cluster pair iteratively until 1 root remains, then cut dendrogram at K clusters.',
        ],
        symbols: [
          { symbol: 'μ_A, μ_B', meaning: 'Centroids of candidate clusters A and B' },
          { symbol: 'K', meaning: `Dendrogram cut target (${params.k} clusters)` },
        ],
        steps: hier.steps.slice(0, 8).map((st) => ({
          stepNumber: st.step + 1,
          title: st.step === 0 ? 'Initialize Singleton Clusters' : `Merge Cluster ${st.clusterA} + ${st.clusterB} → ${st.newClusterId}`,
          subtitle: `${st.clusterCount} active clusters remaining`,
          calculationText:
            st.step === 0
              ? `All ${sampleX.length} points start as independent clusters of size 1.`
              : `Linkage merge distance = ${fmt(st.distance)} (combined size = ${st.size} rows).`,
          formulaNote: `Current silhouette when cut at K=${params.k}: ${fmt(cm.silhouette, 4)}`,
        })),
        intermediateSummary: [
          { label: 'Rows Clustered', value: String(sampleX.length) },
          { label: 'Merge Steps', value: String(hier.steps.length - 1) },
          { label: 'Silhouette (cut K)', value: fmt(cm.silhouette, 4) },
          { label: 'Inertia', value: fmt(cm.inertia) },
        ],
        finalOutputSummary: `Silhouette = ${fmt(cm.silhouette, 4)} at K=${params.k} cut`,
        finalRowsHeaders: ['Row #', ...fNames.slice(0, 3), 'Assigned Cluster'],
        finalRows: sampleX.slice(0, 8).map((r, i) => [`#${i + 1}`, ...r.slice(0, 3).map((v) => fmt(v)), `Cluster ${hier.finalAssignments[i]}`]),
        visual: {
          kind: 'clusters',
          title: `Hierarchical Cut at K=${params.k}`,
          xLabel: fNames[0],
          yLabel: fNames[1] ?? fNames[0],
          scatter: sampleX.map((r, i) => ({ x: r[0], y: r[1] ?? 0, group: hier.finalAssignments[i] })),
        },
        pythonCode: `from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
model = AgglomerativeClustering(n_clusters=${params.k}, linkage="ward")
labels = model.fit_predict(X_train_scaled)`,
        pythonOutput: `Clusters: ${params.k} | Silhouette: ${fmt(cm.silhouette, 4)} | Inertia: ${fmt(cm.inertia)}`,
        learningCheck: makeNumericMcq(
          sampleX.length - params.k,
          'merges',
          `Starting from ${sampleX.length} individual rows, how many pairwise merges occur before reaching K=${params.k} clusters?`,
          `Each merge reduces cluster count by 1: ${sampleX.length} − ${params.k} = ${sampleX.length - params.k} merges.`,
        ),
      };
    }

    if (algorithmId === 'gmm') {
      const gmm = runGMM(Xtr, params.k, 12);
      const cm = computeClusteringMetrics(Xtr, gmm.assignments);
      return {
        ...baseInfo,
        compatible: true,
        definition: 'Soft probabilistic clustering modeling data as a weighted mixture of K Gaussian distributions via Expectation-Maximization.',
        purpose: 'Assign soft cluster membership probabilities γ(z_ik) instead of hard borders.',
        conceptSummary: 'Alternates E-step (compute responsibilities) and M-step (update Gaussian means, variances, and mixing weights π_k).',
        objectiveLatex: '\\ln p(X) = \\sum_{i=1}^n \\ln \\left( \\sum_{k=1}^K \\pi_k \\mathcal{N}(x_i \\mid \\mu_k, \\Sigma_k) \\right)',
        formulaLatex: '\\gamma(z_{ik}) = \\frac{\\pi_k \\mathcal{N}(x_i \\mid \\mu_k, \\Sigma_k)}{\\sum_{j=1}^K \\pi_j \\mathcal{N}(x_i \\mid \\mu_j, \\Sigma_j)}',
        derivationSteps: [
          '1. Maximize incomplete-data log-likelihood ln p(X) via Jensen’s inequality lower bound (ELBO).',
          '2. E-Step: freeze (π, μ, Σ) and compute exact posterior responsibilities γ(z_ik) via Bayes Rule.',
          '3. M-Step: set derivatives of expected complete log-likelihood to 0 ⇒ μ_k = Σ γ(z_ik)xᵢ / N_k.',
        ],
        symbols: [
          { symbol: 'γ(z_ik)', meaning: 'Responsibility (posterior probability row i belongs to Gaussian k)' },
          { symbol: 'π_k', meaning: `Mixing weights [${gmm.weights.map((w) => fmt(w, 2)).join(', ')}]` },
        ],
        steps: gmm.history.slice(0, 6).map((h) => ({
          stepNumber: h.iter + 1,
          title: `EM Iteration #${h.iter + 1}`,
          subtitle: `Log-Likelihood = ${fmt(h.logLikelihood)}`,
          calculationText: `Mixing weights π = [${h.weights.map((w) => fmt(w, 2)).join(', ')}].`,
          formulaNote: 'M-step updates μ_k = Σ γ(z_ik) x_i / N_k',
        })),
        intermediateSummary: [
          { label: 'Components K', value: String(params.k) },
          { label: 'Final Log-Likelihood', value: fmt(gmm.history[gmm.history.length - 1]?.logLikelihood ?? 0) },
          { label: 'Silhouette', value: fmt(cm.silhouette, 4) },
        ],
        finalOutputSummary: `Final Log-Likelihood = ${fmt(gmm.history[gmm.history.length - 1]?.logLikelihood ?? 0)} | Silhouette = ${fmt(cm.silhouette, 4)}`,
        finalRowsHeaders: ['Row #', ...fNames.slice(0, 2), 'Max Resp Cluster', 'P(Cluster 0)'],
        finalRows: Xtr.slice(0, 8).map((r, i) => [
          `#${i + 1}`,
          fmt(r[0]),
          fmt(r[1] ?? 0),
          `Cluster ${gmm.assignments[i]}`,
          fmt(gmm.responsibilities[i]?.[0] ?? 0),
        ]),
        visual: {
          kind: 'clusters',
          title: `GMM EM Clusters (K=${params.k})`,
          xLabel: fNames[0],
          yLabel: fNames[1] ?? fNames[0],
          scatter: Xtr.map((r, i) => ({ x: r[0], y: r[1] ?? 0, group: gmm.assignments[i] })),
          centroids: gmm.means.map((m, c) => ({ x: m[0], y: m[1] ?? 0, cluster: c })),
        },
        pythonCode: `from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
gmm = GaussianMixture(n_components=${params.k}, covariance_type="diag", random_state=42).fit(X_train_scaled)
test_probs = gmm.predict_proba(X_test_scaled)`,
        pythonOutput: `Converged Log-Likelihood: ${fmt(gmm.history[gmm.history.length - 1]?.logLikelihood ?? 0)}   Silhouette: ${fmt(cm.silhouette, 4)}`,
        learningCheck: makeNumericMcq(
          1,
          '',
          `In GMM, for any data row i, what must the sum of its responsibilities Σ_k γ(z_ik) across all ${params.k} Gaussian components always equal?`,
          'Because responsibilities are normalized posterior probabilities over mutually exclusive components, they always sum to 1.0.',
        ),
      };
    }

    // K-Means / DBSCAN / Mean Shift
    const km = runKMeans(Xtr, params.k, 15);
    const cm = computeClusteringMetrics(Xtr, km.assignments);
    const distToC = (row: number[], cent: number[]) =>
      Math.sqrt(row.reduce((s, v, j) => s + (v - (cent[j] ?? 0)) ** 2, 0));

    return {
      ...baseInfo,
      compatible: true,
      definition: `${algorithmName} partitions ${Xtr.length} rows into K=${params.k} cohesive groups by minimizing within-cluster squared distance.`,
      purpose: 'Group unlabeled samples based on Euclidean feature similarity.',
      conceptSummary: `Iteratively assigns each row to its nearest centroid, recomputes cluster centroids, and decreases Inertia (SSE) from ${fmt(km.history[0]?.inertia ?? 0)} to ${fmt(km.inertia)}.`,
      objectiveLatex: 'J = \\sum_{k=1}^K \\sum_{x_i \\in C_k} \\|x_i - \\mu_k\\|^2',
      formulaLatex: '\\mu_k^{(t+1)} = \\frac{1}{|C_k|} \\sum_{x_i \\in C_k} x_i',
      derivationSteps: [
        '1. Initialize K centroids via spread K-Means++ selection.',
        '2. Assignment step: fix μ_k and assign each point to argmin_k ||xᵢ − μ_k||² (strictly decreases or preserves Inertia J).',
        '3. Update step: differentiate J wrt μ_k ⇒ ∂J/∂μ_k = −2 Σ_{xᵢ∈C_k}(xᵢ − μ_k) = 0 ⇒ centroid μ_k = mean(C_k).',
      ],
      symbols: [
        { symbol: 'K', meaning: `Number of centroids (${params.k})` },
        { symbol: 'μ_k', meaning: 'Centroid vector of cluster k' },
        { symbol: 'Inertia', meaning: `Total squared distance SSE = ${fmt(km.inertia)}` },
      ],
      steps: km.history.slice(0, 6).map((h, idx) => ({
        stepNumber: idx + 1,
        title: `Iteration #${idx + 1}: Assign Points & Update Centroids`,
        subtitle: `Inertia (SSE) = ${fmt(h.inertia)}`,
        calculationText: `Assigned ${Xtr.length} rows to nearest centroid; recomputed centroid means.`,
        formulaNote: idx === km.history.length - 1 ? 'Converged: centroids stabilized!' : 'Repeating assignment → update step.',
        tableHeaders: idx === 0 ? ['Row #', ...Array.from({ length: params.k }, (_, c) => `Dist to C${c}`), 'Assigned'] : undefined,
        tableRows:
          idx === 0
            ? Xtr.slice(0, 5).map((r, ri) => [
                `#${ri + 1}`,
                ...h.centroids.map((c) => fmt(distToC(r, c))),
                `Cluster ${h.assignments[ri]}`,
              ])
            : undefined,
      })),
      intermediateSummary: [
        { label: 'Clusters K', value: String(params.k) },
        { label: 'Iterations', value: String(km.history.length) },
        { label: 'Final Inertia (SSE)', value: fmt(km.inertia) },
        { label: 'Silhouette Score', value: fmt(cm.silhouette, 4) },
        { label: 'Davies-Bouldin', value: fmt(cm.daviesBouldin, 4) },
      ],
      finalOutputSummary: `Inertia = ${fmt(km.inertia)} | Silhouette = ${fmt(cm.silhouette, 4)}`,
      finalRowsHeaders: ['Row #', ...fNames.slice(0, 2), 'Cluster ID', 'Dist to Centroid'],
      finalRows: Xtr.slice(0, 8).map((r, i) => [
        `#${i + 1}`,
        fmt(r[0]),
        fmt(r[1] ?? 0),
        `Cluster ${km.assignments[i]}`,
        fmt(distToC(r, km.centroids[km.assignments[i]] ?? r)),
      ]),
      visual: {
        kind: 'clusters',
        title: `${algorithmName} (K=${params.k})`,
        xLabel: fNames[0],
        yLabel: fNames[1] ?? fNames[0],
        scatter: Xtr.map((r, i) => ({ x: r[0], y: r[1] ?? 0, group: km.assignments[i] })),
        centroids: km.centroids.map((c, ci) => ({ x: c[0], y: c[1] ?? 0, cluster: ci })),
      },
      pythonCode: `from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
km = KMeans(n_clusters=${params.k}, random_state=42).fit(X_train_scaled)
test_labels = km.predict(X_test_scaled)
print("Inertia:", km.inertia_, "Silhouette:", silhouette_score(X_train_scaled, km.labels_))`,
      pythonOutput: `Inertia (SSE): ${fmt(km.inertia)}   Silhouette Score: ${fmt(cm.silhouette, 4)}   Davies-Bouldin: ${fmt(cm.daviesBouldin, 4)}`,
      learningCheck: makeNumericMcq(
        km.inertia,
        '',
        `After ${km.history.length} iterations across ${Xtr.length} rows, what is the final converged Inertia (SSE)?`,
        `Final K-Means Inertia = Σ ||xᵢ − μ_c||² = ${fmt(km.inertia)}.`,
      ),
    };
  }

  // ===================== DIMENSIONALITY REDUCTION (PCA / SVD / t-SNE / UMAP) =====================
  if (category === 'dimensionality-reduction') {
    if (fNames.length < 2) {
      return {
        ...baseInfo,
        compatible: false,
        incompatibilityReason: 'PCA / SVD requires at least 2 numeric or encoded features selected in X.',
        recommendedAction: 'Select 2 or more Input Features (X)',
        definition: '',
        purpose: '',
        conceptSummary: '',
        objectiveLatex: '',
        formulaLatex: '',
        derivationSteps: [],
        symbols: [],
        steps: [],
        intermediateSummary: [],
        finalOutputSummary: '',
        finalRowsHeaders: [],
        finalRows: [],
        visual: null,
        pythonCode: '',
        pythonOutput: '',
        learningCheck: { question: '', options: [], correctIndex: 0, explanation: '' },
      };
    }

    const isSvd = algorithmId === 'svd';
    const pca = runPCA(Xtr, 2);
    const svd = runTruncatedSVD(Xtr, 2);
    const ratio = isSvd ? svd.explainedVarianceRatio : pca.explainedVarianceRatio;
    const projected = isSvd ? svd.projected : pca.projected;
    const totalPct = ratio.reduce((a, b) => a + b, 0) * 100;

    return {
      ...baseInfo,
      compatible: true,
      definition: isSvd
        ? 'Factorizes matrix X = U Σ Vᵀ into orthogonal singular vectors and singular values.'
        : 'Projects high-dimensional features onto orthogonal Principal Components capturing maximum variance.',
      purpose: `Compress ${fNames.length} features down to 2 uncorrelated axes while retaining ${fmt(totalPct, 1)}% of variance.`,
      conceptSummary: `Centers each feature around its mean, computes covariance matrix Σ = XcᵀXc/(n−1), and extracts top eigenvectors via Jacobi rotation.`,
      objectiveLatex: '\\max_{v} v^T \\Sigma v \\quad \\text{subject to } \\|v\\|_2 = 1',
      formulaLatex: '\\Sigma v_k = \\lambda_k v_k, \\quad Z = X_{centered} V_2',
      derivationSteps: [
        '1. Mean-center features X_c = X − μ so sample covariance is Σ = (1/(n−1)) X_cᵀ X_c.',
        '2. Maximize projected variance vᵀΣv subject to ||v||₂ = 1 using Lagrange multiplier L(v,λ) = vᵀΣv − λ(vᵀv − 1).',
        '3. Setting ∇_v L = 2Σv − 2λv = 0 gives eigenvector equation Σv = λv solved via Jacobi rotations.',
      ],
      symbols: [
        { symbol: 'Σ', meaning: `Feature covariance matrix (${fNames.length} × ${fNames.length})` },
        { symbol: 'λ_k', meaning: 'Eigenvalue (variance explained along component k)' },
        { symbol: 'Z', meaning: '2D projected coordinates' },
      ],
      steps: [
        {
          stepNumber: 1,
          title: 'Mean-Center Every Feature Column',
          subtitle: `Subtract training column means μ = [${pca.mean.slice(0, 4).map((m) => fmt(m, 2)).join(', ')}]`,
          calculationText: `Centered matrix X_c has zero mean across all ${fNames.length} encoded features.`,
          formulaNote: 'X_c[:, j] = X[:, j] − μ_j',
        },
        {
          stepNumber: 2,
          title: isSvd ? 'Extract Singular Values Σ & Orthogonal Axes' : 'Compute Covariance Eigenvalues & Eigenvectors',
          subtitle: `PC1 Variance = ${(ratio[0] * 100).toFixed(2)}% | PC2 Variance = ${((ratio[1] ?? 0) * 100).toFixed(2)}%`,
          calculationText: isSvd
            ? `Top singular values: σ₁ = ${svd.singularValues[0] ?? 0}, σ₂ = ${svd.singularValues[1] ?? 0}.`
            : `PC1 eigenvector weights: [${(pca.components[0] ?? []).slice(0, 4).map((v) => fmt(v, 3)).join(', ')}]`,
          formulaNote: `Total Variance Retained in 2D = ${fmt(totalPct, 1)}%`,
          tableHeaders: ['Component', 'Variance Kept %', ...(isSvd ? ['Singular Value σ'] : []), 'Top Feature Loading'],
          tableRows: ratio.map((r, ci) => [
            `Component ${ci + 1}`,
            `${(r * 100).toFixed(2)}%`,
            ...(isSvd ? [String(svd.singularValues[ci] ?? 0)] : []),
            `${fNames[0]} (${fmt(pca.components[ci]?.[0] ?? 0, 3)})`,
          ]),
        },
        {
          stepNumber: 3,
          title: 'Project Samples into 2D Component Space',
          subtitle: `Reduced ${fNames.length}D → 2D coordinates`,
          calculationText: `Row #1 maps to (PC1=${fmt(projected[0]?.[0] ?? 0)}, PC2=${fmt(projected[0]?.[1] ?? 0)}).`,
          formulaNote: 'Z_i = X_c[i] · [v₁, v₂]',
          tableHeaders: ['Row #', 'PC1 Coordinate', 'PC2 Coordinate'],
          tableRows: projected.slice(0, 6).map((p, i) => [`#${i + 1}`, fmt(p[0] ?? 0), fmt(p[1] ?? 0)]),
        },
      ],
      intermediateSummary: [
        { label: 'Original Dims', value: String(fNames.length) },
        { label: 'PC1 Variance', value: `${(ratio[0] * 100).toFixed(1)}%` },
        { label: 'PC2 Variance', value: `${((ratio[1] ?? 0) * 100).toFixed(1)}%` },
        { label: '2D Total Kept', value: `${fmt(totalPct, 1)}%` },
      ],
      finalOutputSummary: `2D projection preserves ${fmt(totalPct, 1)}% of total variance from ${fNames.length} features.`,
      finalRowsHeaders: ['Row #', 'Original Feature 1', 'PC1', 'PC2'],
      finalRows: projected.slice(0, 8).map((p, i) => [`#${i + 1}`, fmt(Xtr[i]?.[0] ?? 0), fmt(p[0] ?? 0), fmt(p[1] ?? 0)]),
      visual: {
        kind: 'pca-2d',
        title: `2D ${isSvd ? 'SVD' : 'PCA'} Projection (${fmt(totalPct, 1)}% variance kept)`,
        xLabel: `PC1 (${(ratio[0] * 100).toFixed(1)}%)`,
        yLabel: `PC2 (${((ratio[1] ?? 0) * 100).toFixed(1)}%)`,
        scatter: projected.map((p) => ({ x: p[0] ?? 0, y: p[1] ?? 0 })),
      },
      pythonCode: `from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import ${isSvd ? 'TruncatedSVD' : 'PCA'}

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
reducer = ${isSvd ? 'TruncatedSVD' : 'PCA'}(n_components=2).fit(X_train_scaled)
Z_test = reducer.transform(X_test_scaled)
print("Explained variance ratio:", reducer.explained_variance_ratio_)`,
      pythonOutput: `Explained Variance Ratio: [${ratio.map((r) => fmt(r, 4)).join(', ')}]   Cumulative: ${fmt(totalPct, 1)}%`,
      learningCheck: makeNumericMcq(
        Number(totalPct.toFixed(1)),
        '%',
        `If PC1 explains ${(ratio[0] * 100).toFixed(1)}% and PC2 explains ${((ratio[1] ?? 0) * 100).toFixed(1)}% of variance, what total percentage of variance is preserved in 2D?`,
        `Cumulative variance = ${(ratio[0] * 100).toFixed(1)}% + ${((ratio[1] ?? 0) * 100).toFixed(1)}% = ${fmt(totalPct, 1)}%.`,
      ),
    };
  }

  // ===================== ANOMALY DETECTION (ISOLATION FOREST / LOF / ONE-CLASS SVM) =====================
  const colMeans = fNames.map((_, j) => Xtr.reduce((s, r) => s + r[j], 0) / Xtr.length);
  const scoredRows = Xtr.map((r, i) => {
    const distCentroid = Math.sqrt(r.reduce((s, v, j) => s + (v - colMeans[j]) ** 2, 0));
    const kDists = Xtr.map((other, j) =>
      i === j ? Infinity : Math.sqrt(r.reduce((s, v, col) => s + (v - other[col]) ** 2, 0)),
    ).sort((a, b) => a - b);
    const knnDist = kDists.slice(0, Math.min(params.k, kDists.length)).reduce((a, b) => a + b, 0) / Math.max(1, Math.min(params.k, kDists.length));
    return {
      rowIndex: i + 1,
      score: algorithmId === 'lof' ? knnDist : distCentroid,
      knnDist,
      distCentroid,
      isAnomaly: false,
    };
  }).sort((a, b) => b.score - a.score);
  const thresholdScore = scoredRows[Math.max(0, Math.floor(scoredRows.length * 0.12))]?.score ?? 1;
  scoredRows.forEach((s) => (s.isAnomaly = s.score >= thresholdScore));
  const anomalies = scoredRows.filter((s) => s.isAnomaly);

  return {
    ...baseInfo,
    compatible: true,
    definition: `${algorithmName} flags unusual rows in "${dataset.fileName}" whose distance/density deviates sharply from normal samples.`,
    purpose: 'Identify rare anomalies or corrupted measurements without needing labeled anomaly flags.',
    conceptSummary: `Computes local ${params.k}-NN reachability distance & centroid L2 deviation across all ${Xtr.length} training rows.`,
    objectiveLatex: 's(x, n) = 2^{-\\frac{E(h(x))}{c(n)}}',
    formulaLatex: '\\text{Anomaly Score}(x) = \\frac{1}{K}\\sum_{j \\in N_K(x)} d(x, x_j)',
    derivationSteps: [
      '1. Standardize predictors so distances across features with different units remain comparable.',
      '2. Compute multivariate centroid distance ||x − μ||₂ and local K-nearest neighbor distance.',
      '3. Rank rows by anomaly score and flag top tail exceeding threshold.',
    ],
    symbols: [
      { symbol: 'd(x, μ)', meaning: 'Distance from multivariate centroid' },
      { symbol: 'K', meaning: `Local neighborhood size (${params.k})` },
    ],
    steps: [
      {
        stepNumber: 1,
        title: 'Compute Distance & Local Density Scores',
        subtitle: `Evaluating ${Xtr.length} rows across ${fNames.length} features`,
        calculationText: `Top anomaly score = ${fmt(scoredRows[0]?.score ?? 0)} on Row #${scoredRows[0]?.rowIndex}.`,
        formulaNote: 'Higher distance / lower density indicates shorter isolation depth or higher LOF score.',
        tableHeaders: ['Train Row', 'Centroid Dist', `${params.k}-NN Avg Dist`, 'Status'],
        tableRows: scoredRows.slice(0, 6).map((s) => [
          `#${s.rowIndex}`,
          fmt(s.distCentroid),
          fmt(s.knnDist),
          s.isAnomaly ? 'Flagged Anomaly' : 'Normal',
        ]),
      },
    ],
    intermediateSummary: [
      { label: 'Rows Audited', value: String(Xtr.length) },
      { label: 'Top Anomaly Score', value: fmt(scoredRows[0]?.score ?? 0) },
      { label: 'Flagged Anomalies', value: String(anomalies.length) },
    ],
    finalOutputSummary: `Flagged ${anomalies.length} anomalous rows (top outlier: Train Row #${scoredRows[0]?.rowIndex}).`,
    finalRowsHeaders: ['Rank', 'Train Row', 'Anomaly Score', 'Status'],
    finalRows: scoredRows.slice(0, 8).map((s, idx) => [`#${idx + 1}`, `Row #${s.rowIndex}`, fmt(s.score), s.isAnomaly ? 'Anomaly' : 'Normal']),
    visual: {
      kind: 'bars',
      title: 'Top 8 Rows by Anomaly Score',
      xLabel: 'Row',
      yLabel: 'Distance Score',
      bars: scoredRows.slice(0, 8).map((s) => ({ label: `R${s.rowIndex}`, value: Number(s.score.toFixed(2)) })),
    },
    pythonCode: `from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
iso = IsolationForest(contamination=0.1, random_state=42).fit(X_train_scaled)
test_flags = iso.predict(X_test_scaled)`,
    pythonOutput: `Flagged ${anomalies.length} anomaly candidates. Highest score on Row #${scoredRows[0]?.rowIndex} (${fmt(scoredRows[0]?.score ?? 0)}).`,
    learningCheck: makeNumericMcq(
      anomalies.length,
      'rows',
      `Out of ${Xtr.length} training rows, how many exceeded the top-12% anomaly threshold (${fmt(thresholdScore)})?`,
      `${anomalies.length} rows had score >= ${fmt(thresholdScore)}.`,
    ),
  };
}
