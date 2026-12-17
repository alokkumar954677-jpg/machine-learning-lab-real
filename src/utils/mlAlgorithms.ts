// Real Classical Machine Learning Implementations in TypeScript
// Used by the Interactive Visual Lab and One Dataset Complete ML Journey.

export interface LossPoint {
  iter: number;
  cost: number;
}

export interface CurvePoint {
  x: number;
  y: number;
}

export interface RegressionMetrics {
  mae: number;
  mse: number;
  rmse: number;
  r2: number;
  adjustedR2: number;
}

export interface ClassificationMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  specificity: number;
  f1: number;
  confusionMatrix: number[][];
  labels: string[];
  tp: number;
  tn: number;
  fp: number;
  fn: number;
  logLoss?: number;
}

export interface ClusteringMetrics {
  inertia: number;
  silhouette: number;
  daviesBouldin: number;
  calinskiHarabasz: number;
}

export interface HierarchicalMergeStep {
  step: number;
  clusterA: number;
  clusterB: number;
  newClusterId: number;
  distance: number;
  size: number;
  assignments: number[];
  clusterCount: number;
}

export interface DendrogramNode {
  id: number;
  left?: DendrogramNode;
  right?: DendrogramNode;
  height: number;
  size: number;
  pointIndices: number[];
}

// Matrix helpers
export function transpose(A: number[][]): number[][] {
  if (A.length === 0) return [];
  const rows = A.length;
  const cols = A[0].length;
  const T: number[][] = Array.from({ length: cols }, () => Array(rows).fill(0));
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      T[j][i] = A[i][j];
    }
  }
  return T;
}

export function matMul(A: number[][], B: number[][]): number[][] {
  const m = A.length;
  const n = A[0]?.length ?? 0;
  const p = B[0]?.length ?? 0;
  const C: number[][] = Array.from({ length: m }, () => Array(p).fill(0));
  for (let i = 0; i < m; i++) {
    for (let k = 0; k < n; k++) {
      const aik = A[i][k];
      if (aik === 0) continue;
      for (let j = 0; j < p; j++) {
        C[i][j] += aik * B[k][j];
      }
    }
  }
  return C;
}

// Gauss-Jordan Matrix Inversion with small ridge stability fallback
export function invertMatrix(M: number[][]): number[][] {
  const n = M.length;
  const aug = M.map((row, i) => [
    ...row.map((v) => v),
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);

  for (let i = 0; i < n; i++) {
    let pivot = i;
    for (let r = i + 1; r < n; r++) {
      if (Math.abs(aug[r][i]) > Math.abs(aug[pivot][i])) pivot = r;
    }
    [aug[i], aug[pivot]] = [aug[pivot], aug[i]];

    let div = aug[i][i];
    if (Math.abs(div) < 1e-10) {
      div = 1e-6;
    }
    for (let j = 0; j < 2 * n; j++) aug[i][j] /= div;
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const factor = aug[r][i];
      for (let j = 0; j < 2 * n; j++) {
        aug[r][j] -= factor * aug[i][j];
      }
    }
  }

  return aug.map((row) => row.slice(n));
}

// 1. Multiple / Ridge Linear Regression (Closed Form Normal Equation + GD Cost Curve Trace)
export function fitLinearOrRidge(
  X: number[][],
  y: number[],
  alpha = 1e-5,
): {
  weights: number[];
  bias: number;
  lossHistory: LossPoint[];
  predict: (rows: number[][]) => number[];
} {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  if (n === 0 || d === 0) {
    return { weights: [], bias: 0, lossHistory: [], predict: (rows) => rows.map(() => 0) };
  }
  const Xb = X.map((row) => [1, ...row]);
  const Xt = transpose(Xb);
  const XtX = matMul(Xt, Xb);
  for (let j = 1; j <= d; j++) {
    XtX[j][j] += alpha;
  }
  XtX[0][0] += 1e-8;
  const XtXInv = invertMatrix(XtX);
  const Xty = matMul(Xt, y.map((v) => [v]));
  const beta = matMul(XtXInv, Xty).map((r) => r[0]);
  const bias = beta[0] ?? 0;
  const weights = beta.slice(1);

  // Standardized gradient descent cost trace for visualization
  const colMeans = Array.from({ length: d }, (_, j) => X.reduce((s, r) => s + r[j], 0) / n);
  const colStds = Array.from({ length: d }, (_, j) => {
    const m = colMeans[j];
    const v = X.reduce((s, r) => s + (r[j] - m) ** 2, 0) / Math.max(1, n);
    return Math.sqrt(v) || 1;
  });
  const Xs = X.map((r) => r.map((v, j) => (v - colMeans[j]) / colStds[j]));
  const wGd = Array(d).fill(0);
  let bGd = 0;
  const lr = 0.08;
  const lossHistory: LossPoint[] = [];
  for (let iter = 0; iter <= 30; iter++) {
    let mse = 0;
    const dw = Array(d).fill(0);
    let db = 0;
    for (let i = 0; i < n; i++) {
      let pred = bGd;
      for (let j = 0; j < d; j++) pred += wGd[j] * Xs[i][j];
      const err = pred - y[i];
      mse += err * err;
      db += (2 / n) * err;
      for (let j = 0; j < d; j++) dw[j] += (2 / n) * err * Xs[i][j];
    }
    const l2Pen = alpha > 1e-3 ? (alpha / n) * wGd.reduce((s, v) => s + v * v, 0) : 0;
    lossHistory.push({ iter, cost: Number((mse / n + l2Pen).toFixed(4)) });
    bGd -= lr * db;
    for (let j = 0; j < d; j++) {
      wGd[j] -= lr * (dw[j] + (alpha > 1e-3 ? (2 * alpha * wGd[j]) / n : 0));
    }
  }

  return {
    weights,
    bias,
    lossHistory,
    predict: (rows: number[][]) =>
      rows.map((r) => bias + r.reduce((s, val, idx) => s + val * (weights[idx] ?? 0), 0)),
  };
}

// 2. Lasso Regression (Coordinate Descent with real objective cost trace)
export function fitLasso(
  X: number[][],
  y: number[],
  alpha = 0.1,
  maxIter = 80,
): {
  weights: number[];
  bias: number;
  lossHistory: LossPoint[];
  predict: (rows: number[][]) => number[];
} {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  if (n === 0 || d === 0) return { weights: [], bias: 0, lossHistory: [], predict: (r) => r.map(() => 0) };
  const meanY = y.reduce((a, b) => a + b, 0) / n;
  const colMeans = Array.from({ length: d }, (_, j) => X.reduce((s, r) => s + r[j], 0) / n);
  const Xc = X.map((r) => r.map((v, j) => v - colMeans[j]));
  const yc = y.map((v) => v - meanY);

  const w = Array(d).fill(0);
  const colSq = Array.from({ length: d }, (_, j) => Xc.reduce((s, r) => s + r[j] * r[j], 0) + 1e-8);
  const lossHistory: LossPoint[] = [];

  for (let iter = 0; iter < maxIter; iter++) {
    for (let j = 0; j < d; j++) {
      let rho = 0;
      for (let i = 0; i < n; i++) {
        let predExceptJ = 0;
        for (let k = 0; k < d; k++) {
          if (k !== j) predExceptJ += Xc[i][k] * w[k];
        }
        rho += Xc[i][j] * (yc[i] - predExceptJ);
      }
      const thresh = n * alpha;
      if (rho < -thresh) w[j] = (rho + thresh) / colSq[j];
      else if (rho > thresh) w[j] = (rho - thresh) / colSq[j];
      else w[j] = 0;
    }
    if (iter % 4 === 0 || iter === maxIter - 1) {
      let sq = 0;
      for (let i = 0; i < n; i++) {
        let p = 0;
        for (let k = 0; k < d; k++) p += Xc[i][k] * w[k];
        sq += (yc[i] - p) ** 2;
      }
      const l1 = w.reduce((s, v) => s + Math.abs(v), 0);
      lossHistory.push({ iter: iter + 1, cost: Number((sq / (2 * n) + alpha * l1).toFixed(4)) });
    }
  }
  const bias = meanY - w.reduce((s, wj, j) => s + wj * colMeans[j], 0);
  return {
    weights: w,
    bias,
    lossHistory,
    predict: (rows: number[][]) =>
      rows.map((r) => bias + r.reduce((s, v, j) => s + v * (w[j] ?? 0), 0)),
  };
}

// 2b. Polynomial Regression (Expands polynomial terms up to degree 3 + ridge-stabilized OLS)
export function expandPolynomialMatrix(
  X: number[][],
  degree = 2,
  baseNames?: string[],
): { expandedX: number[][]; expandedNames: string[] } {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  if (n === 0 || d === 0) return { expandedX: [], expandedNames: [] };
  const names = baseNames && baseNames.length === d ? baseNames : Array.from({ length: d }, (_, j) => `x${j + 1}`);
  const expandedNames: string[] = [];

  for (let j = 0; j < d; j++) expandedNames.push(names[j]);
  if (degree >= 2) {
    for (let j = 0; j < d; j++) expandedNames.push(`${names[j]}^2`);
    if (d <= 4) {
      for (let i = 0; i < d; i++) {
        for (let j = i + 1; j < d; j++) expandedNames.push(`${names[i]}*${names[j]}`);
      }
    }
  }
  if (degree >= 3) {
    for (let j = 0; j < Math.min(d, 3); j++) expandedNames.push(`${names[j]}^3`);
  }

  const expandedX = X.map((row) => {
    const out: number[] = [...row];
    if (degree >= 2) {
      for (let j = 0; j < d; j++) out.push(row[j] * row[j]);
      if (d <= 4) {
        for (let i = 0; i < d; i++) {
          for (let j = i + 1; j < d; j++) out.push(row[i] * row[j]);
        }
      }
    }
    if (degree >= 3) {
      for (let j = 0; j < Math.min(d, 3); j++) out.push(row[j] ** 3);
    }
    return out;
  });

  return { expandedX, expandedNames };
}

export function fitPolynomialRegression(
  X: number[][],
  y: number[],
  degree = 2,
  alpha = 1e-3,
  baseNames?: string[],
): {
  featureNames: string[];
  weights: number[];
  bias: number;
  lossHistory: LossPoint[];
  predict: (rows: number[][]) => number[];
} {
  const { expandedX, expandedNames } = expandPolynomialMatrix(X, degree, baseNames);
  const fit = fitLinearOrRidge(expandedX, y, alpha);
  return {
    featureNames: expandedNames,
    weights: fit.weights,
    bias: fit.bias,
    lossHistory: fit.lossHistory,
    predict: (rows: number[][]) => {
      const { expandedX: ex } = expandPolynomialMatrix(rows, degree, baseNames);
      return fit.predict(ex);
    },
  };
}

// 2c. Elastic Net Regression (Coordinate Descent combining L1 + L2)
export function fitElasticNet(
  X: number[][],
  y: number[],
  alpha = 0.1,
  l1Ratio = 0.5,
  maxIter = 80,
): {
  weights: number[];
  bias: number;
  lossHistory: LossPoint[];
  predict: (rows: number[][]) => number[];
} {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  if (n === 0 || d === 0) return { weights: [], bias: 0, lossHistory: [], predict: (r) => r.map(() => 0) };
  const meanY = y.reduce((a, b) => a + b, 0) / n;
  const colMeans = Array.from({ length: d }, (_, j) => X.reduce((s, r) => s + r[j], 0) / n);
  const Xc = X.map((r) => r.map((v, j) => v - colMeans[j]));
  const yc = y.map((v) => v - meanY);

  const l1Pen = alpha * l1Ratio;
  const l2Pen = alpha * (1 - l1Ratio);
  const w = Array(d).fill(0);
  const colSq = Array.from({ length: d }, (_, j) => Xc.reduce((s, r) => s + r[j] * r[j], 0) + n * l2Pen + 1e-8);
  const lossHistory: LossPoint[] = [];

  for (let iter = 0; iter < maxIter; iter++) {
    for (let j = 0; j < d; j++) {
      let rho = 0;
      for (let i = 0; i < n; i++) {
        let predExceptJ = 0;
        for (let k = 0; k < d; k++) {
          if (k !== j) predExceptJ += Xc[i][k] * w[k];
        }
        rho += Xc[i][j] * (yc[i] - predExceptJ);
      }
      const thresh = n * l1Pen;
      if (rho < -thresh) w[j] = (rho + thresh) / colSq[j];
      else if (rho > thresh) w[j] = (rho - thresh) / colSq[j];
      else w[j] = 0;
    }
    if (iter % 4 === 0 || iter === maxIter - 1) {
      let sq = 0;
      for (let i = 0; i < n; i++) {
        let p = 0;
        for (let k = 0; k < d; k++) p += Xc[i][k] * w[k];
        sq += (yc[i] - p) ** 2;
      }
      const l1 = w.reduce((s, v) => s + Math.abs(v), 0);
      const l2 = w.reduce((s, v) => s + v * v, 0);
      lossHistory.push({
        iter: iter + 1,
        cost: Number((sq / (2 * n) + l1Pen * l1 + 0.5 * l2Pen * l2).toFixed(4)),
      });
    }
  }
  const bias = meanY - w.reduce((s, wj, j) => s + wj * colMeans[j], 0);
  return {
    weights: w,
    bias,
    lossHistory,
    predict: (rows: number[][]) =>
      rows.map((r) => bias + r.reduce((s, v, j) => s + v * (w[j] ?? 0), 0)),
  };
}

// 3. KNN (Regressor & Classifier with probability support)
export function knnPredictRegression(XTrain: number[][], yTrain: number[], XTest: number[][], k = 5): number[] {
  const kEff = Math.max(1, Math.min(k, XTrain.length));
  return XTest.map((q) => {
    const dists = XTrain.map((row, idx) => {
      let sum = 0;
      for (let j = 0; j < q.length; j++) sum += (row[j] - q[j]) ** 2;
      return { idx, dist: sum };
    }).sort((a, b) => a.dist - b.dist);
    const top = dists.slice(0, kEff);
    return top.reduce((s, item) => s + yTrain[item.idx], 0) / kEff;
  });
}

export function knnPredictClassificationProba(
  XTrain: number[][],
  yTrain: string[],
  XTest: number[][],
  k = 5,
): Record<string, number>[] {
  const classes = Array.from(new Set(yTrain)).sort();
  const kEff = Math.max(1, Math.min(k, XTrain.length));
  return XTest.map((q) => {
    const dists = XTrain.map((row, idx) => {
      let sum = 0;
      for (let j = 0; j < q.length; j++) sum += (row[j] - q[j]) ** 2;
      return { idx, dist: sum };
    }).sort((a, b) => a.dist - b.dist);
    const counts: Record<string, number> = {};
    classes.forEach((c) => (counts[c] = 0));
    dists.slice(0, kEff).forEach((item) => {
      const lbl = yTrain[item.idx];
      counts[lbl] = (counts[lbl] || 0) + 1 / kEff;
    });
    return counts;
  });
}

export function knnPredictClassification(XTrain: number[][], yTrain: string[], XTest: number[][], k = 5): string[] {
  return knnPredictClassificationProba(XTrain, yTrain, XTest, k).map(
    (pMap) => Object.entries(pMap).sort((a, b) => b[1] - a[1])[0]?.[0] ?? yTrain[0] ?? '',
  );
}

// 4. Decision Tree (CART Regression & Classification)
interface TreeNode {
  isLeaf: boolean;
  value?: number;
  label?: string;
  probs?: Record<string, number>;
  featureIndex?: number;
  threshold?: number;
  gini?: number;
  samples: number;
  left?: TreeNode;
  right?: TreeNode;
}

export function fitDecisionTreeRegressor(X: number[][], y: number[], maxDepth = 4, minSamplesSplit = 4): { root: TreeNode; predict: (rows: number[][]) => number[] } {
  const mse = (vals: number[]) => {
    if (vals.length === 0) return 0;
    const m = vals.reduce((a, b) => a + b, 0) / vals.length;
    return vals.reduce((s, v) => s + (v - m) ** 2, 0) / vals.length;
  };

  function build(indices: number[], depth: number): TreeNode {
    const vals = indices.map((i) => y[i]);
    const mean = vals.reduce((a, b) => a + b, 0) / (vals.length || 1);
    if (depth >= maxDepth || indices.length < minSamplesSplit || mse(vals) < 1e-8) {
      return { isLeaf: true, value: mean, samples: indices.length };
    }

    const d = X[0]?.length ?? 0;
    let bestGain = 0;
    let bestFeat = -1;
    let bestThresh = 0;
    let bestLeft: number[] = [];
    let bestRight: number[] = [];
    const parentErr = mse(vals) * indices.length;

    for (let f = 0; f < d; f++) {
      const uniqueVals = Array.from(new Set(indices.map((i) => X[i][f]))).sort((a, b) => a - b);
      if (uniqueVals.length <= 1) continue;
      const step = Math.max(1, Math.floor(uniqueVals.length / 18));
      for (let idx = 0; idx < uniqueVals.length - 1; idx += step) {
        const thresh = (uniqueVals[idx] + uniqueVals[idx + 1]) / 2;
        const left: number[] = [];
        const right: number[] = [];
        for (const rowIdx of indices) {
          if (X[rowIdx][f] <= thresh) left.push(rowIdx);
          else right.push(rowIdx);
        }
        if (left.length === 0 || right.length === 0) continue;
        const err = mse(left.map((i) => y[i])) * left.length + mse(right.map((i) => y[i])) * right.length;
        const gain = parentErr - err;
        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = thresh;
          bestLeft = left;
          bestRight = right;
        }
      }
    }

    if (bestFeat === -1) {
      return { isLeaf: true, value: mean, samples: indices.length };
    }

    return {
      isLeaf: false,
      featureIndex: bestFeat,
      threshold: bestThresh,
      samples: indices.length,
      left: build(bestLeft, depth + 1),
      right: build(bestRight, depth + 1),
    };
  }

  const root = build(X.map((_, i) => i), 0);
  const predictOne = (node: TreeNode, row: number[]): number => {
    if (node.isLeaf || node.featureIndex === undefined || node.threshold === undefined) {
      return node.value ?? 0;
    }
    return row[node.featureIndex] <= node.threshold
      ? predictOne(node.left!, row)
      : predictOne(node.right!, row);
  };

  return { root, predict: (rows) => rows.map((r) => predictOne(root, r)) };
}

export function fitDecisionTreeClassifier(X: number[][], y: string[], maxDepth = 4, minSamplesSplit = 4): {
  root: TreeNode;
  predictProba: (rows: number[][]) => Record<string, number>[];
  predict: (rows: number[][]) => string[];
} {
  const classes = Array.from(new Set(y)).sort();
  const calcGini = (labels: string[]) => {
    if (labels.length === 0) return 0;
    const counts: Record<string, number> = {};
    labels.forEach((l) => (counts[l] = (counts[l] || 0) + 1));
    let sumSq = 0;
    for (const c of Object.values(counts)) {
      const p = c / labels.length;
      sumSq += p * p;
    }
    return 1 - sumSq;
  };

  const labelProbs = (labels: string[]) => {
    const counts: Record<string, number> = {};
    classes.forEach((c) => (counts[c] = 0));
    labels.forEach((l) => (counts[l] = (counts[l] || 0) + 1));
    const total = Math.max(1, labels.length);
    const out: Record<string, number> = {};
    classes.forEach((c) => (out[c] = counts[c] / total));
    return out;
  };

  const majority = (labels: string[]) => {
    const counts: Record<string, number> = {};
    labels.forEach((l) => (counts[l] = (counts[l] || 0) + 1));
    return Object.entries(counts).sort((a, b) => b[1] - a[1])[0]?.[0] ?? '';
  };

  function build(indices: number[], depth: number): TreeNode {
    const labels = indices.map((i) => y[i]);
    const gini = calcGini(labels);
    const maj = majority(labels);
    const probs = labelProbs(labels);
    if (depth >= maxDepth || indices.length < minSamplesSplit || gini < 1e-7) {
      return { isLeaf: true, label: maj, probs, gini, samples: indices.length };
    }

    const d = X[0]?.length ?? 0;
    let bestGain = 0;
    let bestFeat = -1;
    let bestThresh = 0;
    let bestLeft: number[] = [];
    let bestRight: number[] = [];

    for (let f = 0; f < d; f++) {
      const uniqueVals = Array.from(new Set(indices.map((i) => X[i][f]))).sort((a, b) => a - b);
      if (uniqueVals.length <= 1) continue;
      const step = Math.max(1, Math.floor(uniqueVals.length / 18));
      for (let idx = 0; idx < uniqueVals.length - 1; idx += step) {
        const thresh = (uniqueVals[idx] + uniqueVals[idx + 1]) / 2;
        const left: number[] = [];
        const right: number[] = [];
        for (const r of indices) {
          if (X[r][f] <= thresh) left.push(r);
          else right.push(r);
        }
        if (left.length === 0 || right.length === 0) continue;
        const gW =
          (left.length / indices.length) * calcGini(left.map((i) => y[i])) +
          (right.length / indices.length) * calcGini(right.map((i) => y[i]));
        const gain = gini - gW;
        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = thresh;
          bestLeft = left;
          bestRight = right;
        }
      }
    }

    if (bestFeat === -1) {
      return { isLeaf: true, label: maj, probs, gini, samples: indices.length };
    }

    return {
      isLeaf: false,
      featureIndex: bestFeat,
      threshold: bestThresh,
      gini,
      probs,
      samples: indices.length,
      left: build(bestLeft, depth + 1),
      right: build(bestRight, depth + 1),
    };
  }

  const root = build(X.map((_, i) => i), 0);
  const predictProbaOne = (node: TreeNode, row: number[]): Record<string, number> => {
    if (node.isLeaf || node.featureIndex === undefined || node.threshold === undefined) {
      return node.probs ?? {};
    }
    return row[node.featureIndex] <= node.threshold
      ? predictProbaOne(node.left!, row)
      : predictProbaOne(node.right!, row);
  };

  return {
    root,
    predictProba: (rows) => rows.map((r) => predictProbaOne(root, r)),
    predict: (rows) =>
      rows.map((r) => {
        const p = predictProbaOne(root, r);
        return Object.entries(p).sort((a, b) => b[1] - a[1])[0]?.[0] ?? classes[0] ?? '';
      }),
  };
}

// 5. Random Forest (Bagged Trees)
function seededRandom(seed: number) {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

export function fitRandomForestRegressor(X: number[][], y: number[], nTrees = 12, maxDepth = 4): { predict: (rows: number[][]) => number[] } {
  const rng = seededRandom(42);
  const trees = Array.from({ length: nTrees }, () => {
    const bx: number[][] = [];
    const by: number[] = [];
    for (let i = 0; i < X.length; i++) {
      const idx = Math.floor(rng() * X.length);
      bx.push(X[idx]);
      by.push(y[idx]);
    }
    return fitDecisionTreeRegressor(bx, by, maxDepth, 3);
  });

  return {
    predict: (rows) => {
      const all = trees.map((t) => t.predict(rows));
      return rows.map((_, i) => all.reduce((s, preds) => s + preds[i], 0) / trees.length);
    },
  };
}

export function fitRandomForestClassifier(X: number[][], y: string[], nTrees = 12, maxDepth = 4): {
  predictProba: (rows: number[][]) => Record<string, number>[];
  predict: (rows: number[][]) => string[];
} {
  const classes = Array.from(new Set(y)).sort();
  const rng = seededRandom(42);
  const trees = Array.from({ length: nTrees }, () => {
    const bx: number[][] = [];
    const by: string[] = [];
    for (let i = 0; i < X.length; i++) {
      const idx = Math.floor(rng() * X.length);
      bx.push(X[idx]);
      by.push(y[idx]);
    }
    return fitDecisionTreeClassifier(bx, by, maxDepth, 3);
  });

  const predictProba = (rows: number[][]) => {
    const all = trees.map((t) => t.predictProba(rows));
    return rows.map((_, i) => {
      const avg: Record<string, number> = {};
      classes.forEach((c) => (avg[c] = 0));
      all.forEach((treeProbs) => {
        classes.forEach((c) => {
          avg[c] += (treeProbs[i]?.[c] ?? 0) / trees.length;
        });
      });
      return avg;
    });
  };

  return {
    predictProba,
    predict: (rows) =>
      predictProba(rows).map((pMap) => Object.entries(pMap).sort((a, b) => b[1] - a[1])[0]?.[0] ?? y[0] ?? ''),
  };
}

// 6. Gradient Boosting Regressor (Sequential Residual Trees + MSE loss history)
export function fitGradientBoostingRegressor(X: number[][], y: number[], nEstimators = 15, lr = 0.15): {
  lossHistory: LossPoint[];
  predict: (rows: number[][]) => number[];
} {
  const n = Math.max(1, y.length);
  const base = y.reduce((a, b) => a + b, 0) / n;
  let preds = Array(y.length).fill(base);
  const trees: { predict: (rows: number[][]) => number[] }[] = [];
  const lossHistory: LossPoint[] = [
    { iter: 0, cost: Number((y.reduce((s, yi, i) => s + (yi - preds[i]) ** 2, 0) / n).toFixed(4)) },
  ];

  for (let m = 0; m < nEstimators; m++) {
    const residuals = y.map((yi, i) => yi - preds[i]);
    const tree = fitDecisionTreeRegressor(X, residuals, 2, 3);
    const step = tree.predict(X);
    preds = preds.map((p, i) => p + lr * step[i]);
    trees.push(tree);
    const mse = y.reduce((s, yi, i) => s + (yi - preds[i]) ** 2, 0) / n;
    lossHistory.push({ iter: m + 1, cost: Number(mse.toFixed(4)) });
  }

  return {
    lossHistory,
    predict: (rows) => {
      const out = Array(rows.length).fill(base);
      for (const tree of trees) {
        const step = tree.predict(rows);
        for (let i = 0; i < rows.length; i++) out[i] += lr * step[i];
      }
      return out;
    },
  };
}

// 7. Logistic Regression (One-vs-Rest Multiclass / Binary Gradient Descent + Log Loss Trace)
export function fitLogisticRegression(X: number[][], y: string[], lr = 0.15, epochs = 120): {
  classes: string[];
  lossHistory: LossPoint[];
  predictProba: (rows: number[][]) => Record<string, number>[];
  predict: (rows: number[][]) => string[];
} {
  const classes = Array.from(new Set(y)).sort();
  const d = X[0]?.length ?? 0;
  const n = Math.max(1, X.length);
  const lossSums = Array(epochs).fill(0);

  const models = classes.map((cls) => {
    const w = Array(d).fill(0);
    let b = 0;
    const yb = y.map((lbl) => (lbl === cls ? 1 : 0));

    for (let ep = 0; ep < epochs; ep++) {
      const dw = Array(d).fill(0);
      let db = 0;
      let epLoss = 0;
      for (let i = 0; i < X.length; i++) {
        let z = b;
        for (let j = 0; j < d; j++) z += w[j] * X[i][j];
        const p = 1 / (1 + Math.exp(-Math.max(-25, Math.min(25, z))));
        const pc = Math.max(1e-7, Math.min(1 - 1e-7, p));
        epLoss += -(yb[i] * Math.log(pc) + (1 - yb[i]) * Math.log(1 - pc));
        const err = p - yb[i];
        db += err;
        for (let j = 0; j < d; j++) dw[j] += err * X[i][j];
      }
      lossSums[ep] += epLoss / (n * Math.max(1, classes.length));
      b -= (lr * db) / n;
      for (let j = 0; j < d; j++) w[j] -= lr * (dw[j] / n + 0.001 * w[j]);
    }
    return { cls, w, b };
  });

  const lossHistory: LossPoint[] = [];
  for (let ep = 0; ep < epochs; ep++) {
    if (ep % 6 === 0 || ep === epochs - 1) {
      lossHistory.push({ iter: ep + 1, cost: Number(lossSums[ep].toFixed(4)) });
    }
  }

  const predictProba = (rows: number[][]) =>
    rows.map((r) => {
      const raw: Record<string, number> = {};
      let sum = 0;
      models.forEach(({ cls, w, b }) => {
        let z = b;
        for (let j = 0; j < d; j++) z += w[j] * (r[j] ?? 0);
        const p = 1 / (1 + Math.exp(-Math.max(-25, Math.min(25, z))));
        raw[cls] = p;
        sum += p;
      });
      if (sum > 0) {
        classes.forEach((c) => (raw[c] = raw[c] / sum));
      }
      return raw;
    });

  return {
    classes,
    lossHistory,
    predictProba,
    predict: (rows) =>
      predictProba(rows).map((pMap) => Object.entries(pMap).sort((a, b) => b[1] - a[1])[0]?.[0] ?? classes[0] ?? ''),
  };
}

// 8. Gaussian Naive Bayes (with probability outputs)
export function fitGaussianNaiveBayes(X: number[][], y: string[]): {
  predictProba: (rows: number[][]) => Record<string, number>[];
  predict: (rows: number[][]) => string[];
} {
  const classes = Array.from(new Set(y)).sort();
  const d = X[0]?.length ?? 0;
  const n = Math.max(1, X.length);

  const stats = classes.map((cls) => {
    const rows = X.filter((_, i) => y[i] === cls);
    const prior = rows.length / n;
    const means = Array.from({ length: d }, (_, j) => rows.reduce((s, r) => s + r[j], 0) / (rows.length || 1));
    const vars = Array.from({ length: d }, (_, j) => {
      const m = means[j];
      const v = rows.reduce((s, r) => s + (r[j] - m) ** 2, 0) / Math.max(1, rows.length);
      return Math.max(v, 1e-4);
    });
    return { cls, prior, means, vars };
  });

  const predictProba = (rows: number[][]) =>
    rows.map((r) => {
      const logProbs: Record<string, number> = {};
      let maxLp = -Infinity;
      for (const st of stats) {
        let lp = Math.log(st.prior + 1e-9);
        for (let j = 0; j < d; j++) {
          const v = st.vars[j];
          const diff = r[j] - st.means[j];
          lp += -0.5 * Math.log(2 * Math.PI * v) - (diff * diff) / (2 * v);
        }
        logProbs[st.cls] = lp;
        if (lp > maxLp) maxLp = lp;
      }
      let sumExp = 0;
      const probs: Record<string, number> = {};
      classes.forEach((c) => {
        const e = Math.exp(Math.max(-30, logProbs[c] - maxLp));
        probs[c] = e;
        sumExp += e;
      });
      if (sumExp > 0) classes.forEach((c) => (probs[c] /= sumExp));
      return probs;
    });

  return {
    predictProba,
    predict: (rows) =>
      predictProba(rows).map((pMap) => Object.entries(pMap).sort((a, b) => b[1] - a[1])[0]?.[0] ?? classes[0] ?? ''),
  };
}

// 9. Linear SVM / SGD Hinge Classifier (One-vs-Rest + Margin Score Proba + Hinge Loss Trace)
export function fitLinearSVM(X: number[][], y: string[], lr = 0.05, C = 1.0, epochs = 120): {
  lossHistory: LossPoint[];
  predictProba: (rows: number[][]) => Record<string, number>[];
  predict: (rows: number[][]) => string[];
} {
  const classes = Array.from(new Set(y)).sort();
  const d = X[0]?.length ?? 0;
  const n = Math.max(1, X.length);
  const lossSums = Array(epochs).fill(0);

  const models = classes.map((cls) => {
    const w = Array(d).fill(0);
    let b = 0;
    const yt = y.map((l) => (l === cls ? 1 : -1));
    for (let ep = 0; ep < epochs; ep++) {
      let hinge = 0;
      for (let i = 0; i < X.length; i++) {
        let score = b;
        for (let j = 0; j < d; j++) score += w[j] * X[i][j];
        const margin = yt[i] * score;
        hinge += Math.max(0, 1 - margin);
        if (margin < 1) {
          for (let j = 0; j < d; j++) w[j] = w[j] - lr * (w[j] / n - C * yt[i] * X[i][j]);
          b += lr * C * yt[i];
        } else {
          for (let j = 0; j < d; j++) w[j] = w[j] - lr * (w[j] / n);
        }
      }
      lossSums[ep] += hinge / (n * Math.max(1, classes.length));
    }
    return { cls, w, b };
  });

  const lossHistory: LossPoint[] = [];
  for (let ep = 0; ep < epochs; ep++) {
    if (ep % 6 === 0 || ep === epochs - 1) {
      lossHistory.push({ iter: ep + 1, cost: Number(lossSums[ep].toFixed(4)) });
    }
  }

  const predictProba = (rows: number[][]) =>
    rows.map((r) => {
      const raw: Record<string, number> = {};
      let sum = 0;
      for (const m of models) {
        let s = m.b;
        for (let j = 0; j < d; j++) s += m.w[j] * (r[j] ?? 0);
        const p = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, s))));
        raw[m.cls] = p;
        sum += p;
      }
      if (sum > 0) classes.forEach((c) => (raw[c] /= sum));
      return raw;
    });

  return {
    lossHistory,
    predictProba,
    predict: (rows) =>
      rows.map((r) => {
        let bestCls = classes[0] ?? '';
        let bestScore = -Infinity;
        for (const m of models) {
          let s = m.b;
          for (let j = 0; j < d; j++) s += m.w[j] * (r[j] ?? 0);
          if (s > bestScore) {
            bestScore = s;
            bestCls = m.cls;
          }
        }
        return bestCls;
      }),
  };
}

// 10. K-Means Clustering (with full iteration history for Visual Lab + Dataset Lab)
export function runKMeans(
  X: number[][],
  k: number,
  maxIter = 25,
): {
  assignments: number[];
  centroids: number[][];
  inertia: number;
  history: { centroids: number[][]; assignments: number[]; inertia: number }[];
} {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  if (n === 0 || d === 0) return { assignments: [], centroids: [], inertia: 0, history: [] };
  const kEff = Math.max(1, Math.min(k, n));
  const rng = seededRandom(17);

  // Deterministic K-Means++ style spread initialization
  const centroids: number[][] = [X[Math.floor(rng() * n)].slice()];
  while (centroids.length < kEff) {
    let bestIdx = 0;
    let bestDist = -1;
    for (let i = 0; i < n; i++) {
      let minD = Infinity;
      for (const c of centroids) {
        let dist = 0;
        for (let j = 0; j < d; j++) dist += (X[i][j] - c[j]) ** 2;
        if (dist < minD) minD = dist;
      }
      if (minD > bestDist) {
        bestDist = minD;
        bestIdx = i;
      }
    }
    centroids.push(X[bestIdx].slice());
  }

  let currentCentroids = centroids.map((c) => c.slice());
  let assignments = Array(n).fill(0);
  const history: { centroids: number[][]; assignments: number[]; inertia: number }[] = [];

  for (let iter = 0; iter < maxIter; iter++) {
    let inertia = 0;
    const nextAssignments = X.map((row) => {
      let bestC = 0;
      let bestD = Infinity;
      currentCentroids.forEach((c, ci) => {
        let dist = 0;
        for (let j = 0; j < d; j++) dist += (row[j] - c[j]) ** 2;
        if (dist < bestD) {
          bestD = dist;
          bestC = ci;
        }
      });
      inertia += bestD;
      return bestC;
    });

    history.push({
      centroids: currentCentroids.map((c) => c.slice()),
      assignments: nextAssignments.slice(),
      inertia,
    });

    const sums = Array.from({ length: kEff }, () => Array(d).fill(0));
    const counts = Array(kEff).fill(0);
    X.forEach((row, i) => {
      const c = nextAssignments[i];
      counts[c]++;
      for (let j = 0; j < d; j++) sums[c][j] += row[j];
    });

    const nextCentroids = currentCentroids.map((c, ci) =>
      counts[ci] > 0 ? sums[ci].map((s) => s / counts[ci]) : c.slice(),
    );

    const changed = nextAssignments.some((a, i) => a !== assignments[i]);
    assignments = nextAssignments;
    currentCentroids = nextCentroids;
    if (!changed && iter > 0) break;
  }

  const finalInertia = X.reduce((s, row, i) => {
    const c = currentCentroids[assignments[i]];
    let d2 = 0;
    for (let j = 0; j < d; j++) d2 += (row[j] - c[j]) ** 2;
    return s + d2;
  }, 0);

  return { assignments, centroids: currentCentroids, inertia: finalInertia, history };
}

// 11. DBSCAN Clustering
export function runDBSCAN(X: number[][], eps: number, minPts: number): {
  labels: number[]; // -1 = noise, 0..k = clusters
  pointTypes: ('core' | 'border' | 'noise')[];
} {
  const n = X.length;
  const labels = Array(n).fill(-99); // unvisited
  const pointTypes: ('core' | 'border' | 'noise')[] = Array(n).fill('noise');

  const regionQuery = (idx: number) => {
    const neighbors: number[] = [];
    for (let j = 0; j < n; j++) {
      let distSq = 0;
      for (let f = 0; f < X[idx].length; f++) distSq += (X[idx][f] - X[j][f]) ** 2;
      if (Math.sqrt(distSq) <= eps) neighbors.push(j);
    }
    return neighbors;
  };

  let clusterId = 0;
  for (let i = 0; i < n; i++) {
    if (labels[i] !== -99) continue;
    const neighbors = regionQuery(i);
    if (neighbors.length < minPts) {
      labels[i] = -1;
      pointTypes[i] = 'noise';
    } else {
      pointTypes[i] = 'core';
      labels[i] = clusterId;
      const queue = [...neighbors];
      let ptr = 0;
      while (ptr < queue.length) {
        const q = queue[ptr++];
        if (labels[q] === -1) {
          labels[q] = clusterId;
          pointTypes[q] = 'border';
        }
        if (labels[q] !== -99) continue;
        labels[q] = clusterId;
        const qNeighbors = regionQuery(q);
        if (qNeighbors.length >= minPts) {
          pointTypes[q] = 'core';
          for (const nb of qNeighbors) {
            if (!queue.includes(nb)) queue.push(nb);
          }
        } else {
          pointTypes[q] = 'border';
        }
      }
      clusterId++;
    }
  }

  return { labels, pointTypes };
}

export interface DBSCANFrame {
  activeIdx: number;
  labels: number[];
  pointTypes: ('core' | 'border' | 'noise' | 'unvisited')[];
  note: string;
}

export function runDBSCANWithHistory(
  X: number[][],
  eps: number,
  minPts: number,
): {
  labels: number[];
  pointTypes: ('core' | 'border' | 'noise')[];
  history: DBSCANFrame[];
} {
  const n = X.length;
  const labels = Array(n).fill(-99);
  const pointTypes: ('core' | 'border' | 'noise' | 'unvisited')[] = Array(n).fill('unvisited');
  const history: DBSCANFrame[] = [
    {
      activeIdx: -1,
      labels: labels.slice(),
      pointTypes: pointTypes.slice(),
      note: `Ready: ${n} points unvisited. Press Next or Play to scan neighborhoods with ε = ${eps.toFixed(1)}, MinPts = ${minPts}.`,
    },
  ];

  const regionQuery = (idx: number) => {
    const neighbors: number[] = [];
    for (let j = 0; j < n; j++) {
      let distSq = 0;
      for (let f = 0; f < X[idx].length; f++) distSq += (X[idx][f] - X[j][f]) ** 2;
      if (Math.sqrt(distSq) <= eps) neighbors.push(j);
    }
    return neighbors;
  };

  let clusterId = 0;
  for (let i = 0; i < n; i++) {
    if (labels[i] !== -99) continue;
    const neighbors = regionQuery(i);
    if (neighbors.length < minPts) {
      labels[i] = -1;
      pointTypes[i] = 'noise';
      history.push({
        activeIdx: i,
        labels: labels.slice(),
        pointTypes: pointTypes.slice(),
        note: `Point #${i + 1}: only ${neighbors.length} point(s) in ε=${eps.toFixed(1)} (< ${minPts}) → marked Noise (-1).`,
      });
    } else {
      pointTypes[i] = 'core';
      labels[i] = clusterId;
      history.push({
        activeIdx: i,
        labels: labels.slice(),
        pointTypes: pointTypes.slice(),
        note: `Point #${i + 1}: ${neighbors.length} neighbors ≥ ${minPts} → Core Point starts Cluster ${clusterId}!`,
      });
      const queue = [...neighbors];
      let ptr = 0;
      while (ptr < queue.length) {
        const q = queue[ptr++];
        if (labels[q] === -1) {
          labels[q] = clusterId;
          pointTypes[q] = 'border';
        }
        if (labels[q] !== -99) continue;
        labels[q] = clusterId;
        const qNeighbors = regionQuery(q);
        if (qNeighbors.length >= minPts) {
          pointTypes[q] = 'core';
          for (const nb of qNeighbors) {
            if (!queue.includes(nb)) queue.push(nb);
          }
        } else {
          pointTypes[q] = 'border';
        }
      }
      history.push({
        activeIdx: i,
        labels: labels.slice(),
        pointTypes: pointTypes.slice(),
        note: `Expanded Cluster ${clusterId}: density-reachable Core & Border points connected.`,
      });
      clusterId++;
    }
  }

  return {
    labels,
    pointTypes: pointTypes.map((t) => (t === 'unvisited' ? 'noise' : t)),
    history,
  };
}

// 11b. Hierarchical Agglomerative Clustering (Ward / Complete / Average / Single)
export function runHierarchicalClustering(
  X: number[][],
  linkage: 'ward' | 'complete' | 'average' | 'single' = 'ward',
  targetK = 2,
): {
  steps: HierarchicalMergeStep[];
  root: DendrogramNode | null;
  finalAssignments: number[];
} {
  const n = X.length;
  if (n === 0) return { steps: [], root: null, finalAssignments: [] };
  const d = X[0]?.length ?? 0;

  const euclid = (a: number[], b: number[]) => {
    let s = 0;
    for (let j = 0; j < d; j++) s += (a[j] - b[j]) ** 2;
    return Math.sqrt(s);
  };

  interface ActiveCluster {
    id: number;
    node: DendrogramNode;
    centroid: number[];
  }

  let active: ActiveCluster[] = X.map((row, i) => ({
    id: i,
    node: { id: i, height: 0, size: 1, pointIndices: [i] },
    centroid: row.slice(),
  }));

  const clusterDist = (cA: ActiveCluster, cB: ActiveCluster) => {
    const idxA = cA.node.pointIndices;
    const idxB = cB.node.pointIndices;
    if (linkage === 'ward') {
      const nA = idxA.length;
      const nB = idxB.length;
      const distCent = euclid(cA.centroid, cB.centroid);
      return Math.sqrt((2 * nA * nB) / (nA + nB)) * distCent;
    }
    if (linkage === 'single') {
      let minD = Infinity;
      for (const i of idxA) for (const j of idxB) minD = Math.min(minD, euclid(X[i], X[j]));
      return minD;
    }
    if (linkage === 'complete') {
      let maxD = 0;
      for (const i of idxA) for (const j of idxB) maxD = Math.max(maxD, euclid(X[i], X[j]));
      return maxD;
    }
    // average
    let sumD = 0;
    for (const i of idxA) for (const j of idxB) sumD += euclid(X[i], X[j]);
    return sumD / Math.max(1, idxA.length * idxB.length);
  };

  const makeAssignments = (clusters: ActiveCluster[]) => {
    const out = Array(n).fill(0);
    clusters.forEach((c, cid) => {
      c.node.pointIndices.forEach((ptIdx) => {
        out[ptIdx] = cid;
      });
    });
    return out;
  };

  const steps: HierarchicalMergeStep[] = [
    {
      step: 0,
      clusterA: -1,
      clusterB: -1,
      newClusterId: -1,
      distance: 0,
      size: 1,
      assignments: makeAssignments(active),
      clusterCount: active.length,
    },
  ];

  let nextId = n;
  let stepNum = 1;
  while (active.length > 1) {
    let bestI = 0;
    let bestJ = 1;
    let bestD = Infinity;
    for (let i = 0; i < active.length; i++) {
      for (let j = i + 1; j < active.length; j++) {
        const dist = clusterDist(active[i], active[j]);
        if (dist < bestD) {
          bestD = dist;
          bestI = i;
          bestJ = j;
        }
      }
    }
    const cA = active[bestI];
    const cB = active[bestJ];
    const mergedIndices = [...cA.node.pointIndices, ...cB.node.pointIndices];
    const mergedCentroid = Array.from(
      { length: d },
      (_, col) => mergedIndices.reduce((s, r) => s + X[r][col], 0) / mergedIndices.length,
    );
    const mergedNode: DendrogramNode = {
      id: nextId,
      left: cA.node,
      right: cB.node,
      height: Number(bestD.toFixed(3)),
      size: mergedIndices.length,
      pointIndices: mergedIndices,
    };

    active = active.filter((_, idx) => idx !== bestI && idx !== bestJ);
    active.push({ id: nextId, node: mergedNode, centroid: mergedCentroid });

    steps.push({
      step: stepNum++,
      clusterA: cA.id,
      clusterB: cB.id,
      newClusterId: nextId,
      distance: Number(bestD.toFixed(3)),
      size: mergedIndices.length,
      assignments: makeAssignments(active),
      clusterCount: active.length,
    });
    nextId++;
  }

  const cutIdx = Math.max(0, steps.length - Math.max(1, Math.min(targetK, n)));
  return {
    steps,
    root: active[0]?.node ?? null,
    finalAssignments: steps[cutIdx]?.assignments ?? Array(n).fill(0),
  };
}

// 12. PCA via Jacobi Eigenvalue Algorithm on Covariance Matrix
export function runPCA(X: number[][], nComponents = 2): {
  projected: number[][];
  explainedVarianceRatio: number[];
  components: number[][];
  mean: number[];
} {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  if (n === 0 || d === 0) return { projected: [], explainedVarianceRatio: [], components: [], mean: [] };

  const mean = Array.from({ length: d }, (_, j) => X.reduce((s, r) => s + r[j], 0) / n);
  const Xc = X.map((r) => r.map((v, j) => v - mean[j]));

  const cov: number[][] = Array.from({ length: d }, () => Array(d).fill(0));
  const denom = Math.max(1, n - 1);
  for (let i = 0; i < d; i++) {
    for (let j = i; j < d; j++) {
      let s = 0;
      for (let r = 0; r < n; r++) s += Xc[r][i] * Xc[r][j];
      cov[i][j] = s / denom;
      cov[j][i] = cov[i][j];
    }
  }

  // Jacobi rotation for symmetric matrix
  const A = cov.map((r) => r.slice());
  const V: number[][] = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => (i === j ? 1 : 0)));

  for (let sweep = 0; sweep < 40; sweep++) {
    let p = 0;
    let q = 1;
    let maxVal = 0;
    for (let i = 0; i < d; i++) {
      for (let j = i + 1; j < d; j++) {
        if (Math.abs(A[i][j]) > maxVal) {
          maxVal = Math.abs(A[i][j]);
          p = i;
          q = j;
        }
      }
    }
    if (maxVal < 1e-10 || d < 2) break;

    const app = A[p][p];
    const aqq = A[q][q];
    const apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = 0;
    A[q][p] = 0;

    for (let r = 0; r < d; r++) {
      if (r !== p && r !== q) {
        const arp = A[r][p];
        const arq = A[r][q];
        A[r][p] = c * arp - s * arq;
        A[p][r] = A[r][p];
        A[r][q] = s * arp + c * arq;
        A[q][r] = A[r][q];
      }
    }
    for (let r = 0; r < d; r++) {
      const vrp = V[r][p];
      const vrq = V[r][q];
      V[r][p] = c * vrp - s * vrq;
      V[r][q] = s * vrp + c * vrq;
    }
  }

  const eigenPairs = Array.from({ length: d }, (_, j) => ({
    val: Math.max(0, A[j][j]),
    vec: V.map((row) => row[j]),
  })).sort((a, b) => b.val - a.val);

  const totalVar = eigenPairs.reduce((s, e) => s + e.val, 0) || 1;
  const k = Math.min(nComponents, d);
  const topPairs = eigenPairs.slice(0, k);
  const components = topPairs.map((p) => p.vec);
  const explainedVarianceRatio = topPairs.map((p) => p.val / totalVar);
  const projected = Xc.map((row) => components.map((comp) => row.reduce((s, v, j) => s + v * comp[j], 0)));

  return { projected, explainedVarianceRatio, components, mean };
}

// 13. Metrics Calculators
export function computeRegressionMetrics(yTrue: number[], yPred: number[], numFeatures = 1): RegressionMetrics {
  const n = yTrue.length;
  if (n === 0) return { mae: 0, mse: 0, rmse: 0, r2: 0, adjustedR2: 0 };
  const meanY = yTrue.reduce((a, b) => a + b, 0) / n;
  let absSum = 0;
  let sqSum = 0;
  let sst = 0;
  for (let i = 0; i < n; i++) {
    const err = yTrue[i] - yPred[i];
    absSum += Math.abs(err);
    sqSum += err * err;
    sst += (yTrue[i] - meanY) ** 2;
  }
  const mae = absSum / n;
  const mse = sqSum / n;
  const rmse = Math.sqrt(mse);
  const r2 = sst === 0 ? 1 : 1 - sqSum / sst;
  const denom = n - numFeatures - 1;
  const adjustedR2 = denom > 0 ? 1 - ((1 - r2) * (n - 1)) / denom : r2;
  return { mae, mse, rmse, r2, adjustedR2 };
}

export function computeClassificationMetrics(
  yTrue: string[],
  yPred: string[],
  probaRows?: Record<string, number>[],
): ClassificationMetrics {
  const labels = Array.from(new Set([...yTrue, ...yPred])).sort();
  const k = labels.length;
  const cm: number[][] = Array.from({ length: k }, () => Array(k).fill(0));
  let correct = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const r = labels.indexOf(yTrue[i]);
    const c = labels.indexOf(yPred[i]);
    if (r >= 0 && c >= 0) cm[r][c]++;
    if (yTrue[i] === yPred[i]) correct++;
  }
  const accuracy = yTrue.length > 0 ? correct / yTrue.length : 0;

  let tp = 0, tn = 0, fp = 0, fn = 0;
  if (k === 2) {
    tn = cm[0][0];
    fp = cm[0][1];
    fn = cm[1][0];
    tp = cm[1][1];
  } else if (k > 0) {
    tp = cm[0][0];
  }

  let precSum = 0, recSum = 0, specSum = 0, f1Sum = 0;
  for (let idx = 0; idx < k; idx++) {
    const tpi = cm[idx][idx];
    let fpi = 0, fni = 0, tni = 0;
    for (let r = 0; r < k; r++) {
      for (let c = 0; c < k; c++) {
        if (r !== idx && c === idx) fpi += cm[r][c];
        if (r === idx && c !== idx) fni += cm[r][c];
        if (r !== idx && c !== idx) tni += cm[r][c];
      }
    }
    const p = tpi + fpi > 0 ? tpi / (tpi + fpi) : 0;
    const rec = tpi + fni > 0 ? tpi / (tpi + fni) : 0;
    const sp = tni + fpi > 0 ? tni / (tni + fpi) : 0;
    const f = p + rec > 0 ? (2 * p * rec) / (p + rec) : 0;
    precSum += p;
    recSum += rec;
    specSum += sp;
    f1Sum += f;
  }

  let logLoss: number | undefined = undefined;
  if (probaRows && probaRows.length === yTrue.length && yTrue.length > 0) {
    let ll = 0;
    for (let i = 0; i < yTrue.length; i++) {
      const p = Math.max(1e-12, Math.min(1 - 1e-12, probaRows[i]?.[yTrue[i]] ?? 1e-6));
      ll += -Math.log(p);
    }
    logLoss = Number((ll / yTrue.length).toFixed(4));
  }

  const div = Math.max(1, k);
  return {
    accuracy,
    precision: precSum / div,
    recall: recSum / div,
    specificity: specSum / div,
    f1: f1Sum / div,
    confusionMatrix: cm,
    labels,
    tp,
    tn,
    fp,
    fn,
    logLoss,
  };
}

export function computeClusteringMetrics(X: number[][], assignments: number[]): ClusteringMetrics {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const clusterIds = Array.from(new Set(assignments.filter((a) => a >= 0)));
  if (n < 3 || clusterIds.length < 2 || d === 0) {
    return { inertia: 0, silhouette: 0, daviesBouldin: 0, calinskiHarabasz: 0 };
  }

  const dist = (a: number[], b: number[]) => {
    let s = 0;
    for (let j = 0; j < d; j++) s += (a[j] - b[j]) ** 2;
    return Math.sqrt(s);
  };

  // Centroids & Inertia
  const centroids: Record<number, number[]> = {};
  clusterIds.forEach((cid) => {
    const pts = X.filter((_, i) => assignments[i] === cid);
    centroids[cid] = Array.from({ length: d }, (_, j) => pts.reduce((s, p) => s + p[j], 0) / (pts.length || 1));
  });

  let inertia = 0;
  X.forEach((row, i) => {
    const cid = assignments[i];
    if (cid >= 0) inertia += dist(row, centroids[cid]) ** 2;
  });

  // Silhouette score (sampled to max 150 points for snappy browser UX)
  const step = Math.max(1, Math.floor(n / 150));
  let silSum = 0;
  let silCount = 0;
  for (let i = 0; i < n; i += step) {
    const ci = assignments[i];
    if (ci < 0) continue;
    const same = X.filter((_, j) => j !== i && assignments[j] === ci);
    const a = same.length > 0 ? same.reduce((s, p) => s + dist(X[i], p), 0) / same.length : 0;
    let b = Infinity;
    for (const cid of clusterIds) {
      if (cid === ci) continue;
      const other = X.filter((_, j) => assignments[j] === cid);
      if (other.length === 0) continue;
      const avgD = other.reduce((s, p) => s + dist(X[i], p), 0) / other.length;
      if (avgD < b) b = avgD;
    }
    if (!Number.isFinite(b)) b = 0;
    const denom = Math.max(a, b);
    silSum += denom > 0 ? (b - a) / denom : 0;
    silCount++;
  }
  const silhouette = silCount > 0 ? silSum / silCount : 0;

  // Davies-Bouldin Index
  const scatters: Record<number, number> = {};
  clusterIds.forEach((cid) => {
    const pts = X.filter((_, i) => assignments[i] === cid);
    scatters[cid] = pts.length > 0 ? pts.reduce((s, p) => s + dist(p, centroids[cid]), 0) / pts.length : 0;
  });
  let dbSum = 0;
  clusterIds.forEach((ci) => {
    let maxR = 0;
    clusterIds.forEach((cj) => {
      if (ci === cj) return;
      const dCent = dist(centroids[ci], centroids[cj]) || 1e-6;
      const r = (scatters[ci] + scatters[cj]) / dCent;
      if (r > maxR) maxR = r;
    });
    dbSum += maxR;
  });
  const daviesBouldin = dbSum / clusterIds.length;

  // Calinski-Harabasz Score
  const globalMean = Array.from({ length: d }, (_, j) => X.reduce((s, r) => s + r[j], 0) / n);
  let bgss = 0;
  clusterIds.forEach((cid) => {
    const cnt = assignments.filter((a) => a === cid).length;
    bgss += cnt * dist(centroids[cid], globalMean) ** 2;
  });
  const wgss = Math.max(inertia, 1e-6);
  const k = clusterIds.length;
  const calinskiHarabasz = (bgss / (k - 1)) / (wgss / Math.max(1, n - k));

  return { inertia, silhouette, daviesBouldin, calinskiHarabasz };
}

// 14. Real ROC Curve, Precision-Recall Curve & AUC-ROC Calculator
export function computeROCAndPRCurves(
  yTrue: string[],
  probaRows: Record<string, number>[],
  positiveClass?: string,
): {
  positiveClass: string;
  rocCurve: CurvePoint[];
  prCurve: CurvePoint[];
  aucRoc: number;
  prAuc: number;
} {
  const labels = Array.from(new Set(yTrue)).sort();
  const pos = positiveClass || labels[labels.length - 1] || '';

  const singleClassCurves = (targetCls: string) => {
    const totalP = yTrue.filter((y) => y === targetCls).length;
    const totalN = yTrue.length - totalP;
    if (yTrue.length === 0 || probaRows.length === 0 || totalP === 0 || totalN === 0) {
      return {
        rocCurve: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
        prCurve: [{ x: 0, y: 1 }, { x: 1, y: 0.5 }],
        aucRoc: 0.5,
        prAuc: 0.5,
      };
    }

    const thresholds = [1.01, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0];
    const rocPts: CurvePoint[] = [];
    const prPts: CurvePoint[] = [];

    thresholds.forEach((th) => {
      let tp = 0;
      let fp = 0;
      for (let i = 0; i < yTrue.length; i++) {
        const p = probaRows[i]?.[targetCls] ?? 0;
        if (p >= th) {
          if (yTrue[i] === targetCls) tp++;
          else fp++;
        }
      }
      const tpr = tp / totalP;
      const fpr = fp / totalN;
      const prec = tp + fp > 0 ? tp / (tp + fp) : 1;
      rocPts.push({ x: Number(fpr.toFixed(4)), y: Number(tpr.toFixed(4)) });
      prPts.push({ x: Number(tpr.toFixed(4)), y: Number(prec.toFixed(4)) });
    });

    const sortedRoc = [...rocPts].sort((a, b) => a.x - b.x || a.y - b.y);
    let auc = 0;
    for (let i = 1; i < sortedRoc.length; i++) {
      auc += 0.5 * (sortedRoc[i].x - sortedRoc[i - 1].x) * (sortedRoc[i].y + sortedRoc[i - 1].y);
    }

    const sortedPr = [...prPts].sort((a, b) => a.x - b.x || b.y - a.y);
    let prAuc = 0;
    for (let i = 1; i < sortedPr.length; i++) {
      prAuc += 0.5 * (sortedPr[i].x - sortedPr[i - 1].x) * (sortedPr[i].y + sortedPr[i - 1].y);
    }

    return {
      rocCurve: sortedRoc,
      prCurve: sortedPr,
      aucRoc: Number(Math.max(0, Math.min(1, auc)).toFixed(4)),
      prAuc: Number(Math.max(0, Math.min(1, prAuc)).toFixed(4)),
    };
  };

  const primary = singleClassCurves(pos);
  if (labels.length > 2) {
    // Macro-average One-vs-Rest AUC-ROC across all classes while plotting the target positive class curve
    const perClass = labels.map((c) => singleClassCurves(c));
    const macroAuc = perClass.reduce((s, r) => s + r.aucRoc, 0) / perClass.length;
    const macroPrAuc = perClass.reduce((s, r) => s + r.prAuc, 0) / perClass.length;
    return {
      positiveClass: `${pos} (Macro OvR)`,
      rocCurve: primary.rocCurve,
      prCurve: primary.prCurve,
      aucRoc: Number(macroAuc.toFixed(4)),
      prAuc: Number(macroPrAuc.toFixed(4)),
    };
  }

  return {
    positiveClass: pos,
    ...primary,
  };
}

// 15. Linear Discriminant Analysis (LDA) with pooled covariance
export function fitLDA(X: number[][], y: string[]): {
  classes: string[];
  classMeans: Record<string, number[]>;
  priors: Record<string, number>;
  predictProba: (rows: number[][]) => Record<string, number>[];
  predict: (rows: number[][]) => string[];
} {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const classes = Array.from(new Set(y)).sort();
  const classMeans: Record<string, number[]> = {};
  const priors: Record<string, number> = {};
  if (n === 0 || d === 0 || classes.length === 0) {
    return {
      classes,
      classMeans,
      priors,
      predictProba: (rows) => rows.map(() => ({})),
      predict: (rows) => rows.map(() => ''),
    };
  }

  classes.forEach((c) => {
    const idxs = y.map((v, i) => (v === c ? i : -1)).filter((i) => i >= 0);
    priors[c] = idxs.length / n;
    classMeans[c] = Array.from({ length: d }, (_, j) => idxs.reduce((s, i) => s + X[i][j], 0) / Math.max(1, idxs.length));
  });

  // Pooled within-class covariance + ridge
  const Sw: number[][] = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (__, j) => (i === j ? 1e-4 : 0)));
  for (let i = 0; i < n; i++) {
    const mu = classMeans[y[i]];
    for (let a = 0; a < d; a++) {
      for (let b = 0; b < d; b++) {
        Sw[a][b] += ((X[i][a] - mu[a]) * (X[i][b] - mu[b])) / Math.max(1, n - classes.length);
      }
    }
  }
  const SwInv = invertMatrix(Sw);

  const predictProba = (rows: number[][]) =>
    rows.map((x) => {
      const logits: Record<string, number> = {};
      let maxL = -Infinity;
      classes.forEach((c) => {
        const mu = classMeans[c];
        const w = SwInv.map((row) => row.reduce((s, v, j) => s + v * mu[j], 0));
        const b = -0.5 * mu.reduce((s, mj, j) => s + mj * w[j], 0) + Math.log(Math.max(1e-9, priors[c]));
        const score = x.reduce((s, xj, j) => s + xj * w[j], 0) + b;
        logits[c] = score;
        if (score > maxL) maxL = score;
      });
      const out: Record<string, number> = {};
      let sumE = 0;
      classes.forEach((c) => {
        const e = Math.exp(Math.max(-40, logits[c] - maxL));
        out[c] = e;
        sumE += e;
      });
      classes.forEach((c) => (out[c] /= sumE || 1));
      return out;
    });

  return {
    classes,
    classMeans,
    priors,
    predictProba,
    predict: (rows) =>
      predictProba(rows).map((pm) => Object.entries(pm).sort((a, b) => b[1] - a[1])[0]?.[0] ?? classes[0]),
  };
}

// 16. Gaussian Mixture Model (Diagonal Covariance EM with Iteration History)
export interface GMMStep {
  iter: number;
  means: number[][];
  weights: number[];
  logLikelihood: number;
  assignments: number[];
}

export function runGMM(
  X: number[][],
  k = 3,
  maxIter = 15,
): {
  assignments: number[];
  responsibilities: number[][];
  means: number[][];
  variances: number[][];
  weights: number[];
  history: GMMStep[];
} {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const kEff = Math.max(1, Math.min(k, n));
  if (n === 0 || d === 0) {
    return { assignments: [], responsibilities: [], means: [], variances: [], weights: [], history: [] };
  }

  // Initialize means via spaced deterministic samples
  const means: number[][] = Array.from({ length: kEff }, (_, c) =>
    X[Math.min(n - 1, Math.floor((c * n) / kEff))].slice(),
  );
  const globalVar = Array.from({ length: d }, (_, j) => {
    const m = X.reduce((s, r) => s + r[j], 0) / n;
    return Math.max(0.1, X.reduce((s, r) => s + (r[j] - m) ** 2, 0) / n);
  });
  const variances: number[][] = Array.from({ length: kEff }, () => globalVar.slice());
  const weights: number[] = Array(kEff).fill(1 / kEff);
  let responsibilities: number[][] = Array.from({ length: n }, () => Array(kEff).fill(1 / kEff));
  const history: GMMStep[] = [];

  const gaussDiag = (x: number[], mu: number[], varVec: number[]) => {
    let logP = 0;
    for (let j = 0; j < d; j++) {
      const v = Math.max(1e-4, varVec[j]);
      logP += -0.5 * (Math.log(2 * Math.PI * v) + ((x[j] - mu[j]) ** 2) / v);
    }
    return logP;
  };

  for (let iter = 0; iter < maxIter; iter++) {
    // E-step
    let logLikelihood = 0;
    responsibilities = X.map((x) => {
      const logProbs = means.map((mu, c) => Math.log(Math.max(1e-8, weights[c])) + gaussDiag(x, mu, variances[c]));
      const maxL = Math.max(...logProbs);
      const exps = logProbs.map((lp) => Math.exp(Math.max(-40, lp - maxL)));
      const sumE = exps.reduce((a, b) => a + b, 0) || 1;
      logLikelihood += maxL + Math.log(sumE);
      return exps.map((e) => e / sumE);
    });

    const assignments = responsibilities.map((r) => {
      let best = 0;
      for (let c = 1; c < kEff; c++) if (r[c] > r[best]) best = c;
      return best;
    });

    history.push({
      iter,
      means: means.map((m) => m.slice()),
      weights: weights.slice(),
      logLikelihood: Number(logLikelihood.toFixed(3)),
      assignments,
    });

    // M-step
    for (let c = 0; c < kEff; c++) {
      const nk = responsibilities.reduce((s, r) => s + r[c], 0) || 1e-6;
      weights[c] = nk / n;
      for (let j = 0; j < d; j++) {
        means[c][j] = responsibilities.reduce((s, r, i) => s + r[c] * X[i][j], 0) / nk;
        const v = responsibilities.reduce((s, r, i) => s + r[c] * (X[i][j] - means[c][j]) ** 2, 0) / nk;
        variances[c][j] = Math.max(0.05, v);
      }
    }
  }

  const finalAssign = history[history.length - 1]?.assignments ?? [];
  return { assignments: finalAssign, responsibilities, means, variances, weights, history };
}

// 17. Truncated SVD (via Eigen-decomposition of X^T X)
export function runTruncatedSVD(X: number[][], nComponents = 2): {
  singularValues: number[];
  explainedVarianceRatio: number[];
  components: number[][];
  projected: number[][];
} {
  const pca = runPCA(X, nComponents);
  const n = X.length;
  const totalSq = X.reduce((s, row) => s + row.reduce((rs, v) => rs + v * v, 0), 0);
  const singularValues = pca.explainedVarianceRatio.map((r) => Number(Math.sqrt(Math.max(0, r * totalSq * (n > 1 ? 1 : 1))).toFixed(3)));
  return {
    singularValues,
    explainedVarianceRatio: pca.explainedVarianceRatio,
    components: pca.components,
    projected: pca.projected,
  };
}

// 18. AdaBoost Classifier (Binary & Multiclass One-vs-Rest Weighted Decision Stumps)
export function fitAdaBoostClassifier(X: number[][], y: string[], nStumps = 12): {
  predictProba: (rows: number[][]) => Record<string, number>[];
  predict: (rows: number[][]) => string[];
} {
  const classes = Array.from(new Set(y)).sort();
  if (classes.length < 2 || X.length === 0) {
    return {
      predictProba: (rows) => rows.map(() => ({ [classes[0] ?? '0']: 1 })),
      predict: (rows) => rows.map(() => classes[0] ?? ''),
    };
  }

  const n = X.length;
  const d = X[0].length;

  const trainBinaryEnsemble = (posLabel: string) => {
    const yBin = y.map((v) => (v === posLabel ? 1 : -1));
    let w = Array(n).fill(1 / n);
    const stumps: { feat: number; thresh: number; polarity: 1 | -1; alpha: number }[] = [];

    for (let m = 0; m < nStumps; m++) {
      let bestErr = Infinity;
      let bestFeat = 0;
      let bestThresh = 0;
      let bestPol: 1 | -1 = 1;

      for (let f = 0; f < d; f++) {
        const vals = Array.from(new Set(X.map((r) => r[f]))).sort((a, b) => a - b);
        const step = Math.max(1, Math.floor(vals.length / 15));
        for (let ti = 0; ti < vals.length; ti += step) {
          const thresh = vals[ti];
          for (const polarity of [1, -1] as const) {
            let err = 0;
            for (let i = 0; i < n; i++) {
              const pred = (X[i][f] >= thresh ? 1 : -1) * polarity;
              if (pred !== yBin[i]) err += w[i];
            }
            if (err < bestErr) {
              bestErr = err;
              bestFeat = f;
              bestThresh = thresh;
              bestPol = polarity;
            }
          }
        }
      }

      const eps = Math.max(1e-6, Math.min(1 - 1e-6, bestErr));
      const alpha = 0.5 * Math.log((1 - eps) / eps);
      stumps.push({ feat: bestFeat, thresh: bestThresh, polarity: bestPol, alpha });

      let wSum = 0;
      for (let i = 0; i < n; i++) {
        const pred = (X[i][bestFeat] >= bestThresh ? 1 : -1) * bestPol;
        w[i] *= Math.exp(-alpha * yBin[i] * pred);
        wSum += w[i];
      }
      w = w.map((v) => v / (wSum || 1));
    }

    return (x: number[]) => {
      let score = 0;
      stumps.forEach((s) => {
        score += s.alpha * (((x[s.feat] ?? 0) >= s.thresh ? 1 : -1) * s.polarity);
      });
      return score;
    };
  };

  if (classes.length === 2) {
    const pos = classes[1];
    const neg = classes[0];
    const scorer = trainBinaryEnsemble(pos);
    const predictProba = (rows: number[][]) =>
      rows.map((x) => {
        const pPos = 1 / (1 + Math.exp(-2 * Math.max(-15, Math.min(15, scorer(x)))));
        return { [neg]: 1 - pPos, [pos]: pPos };
      });
    return {
      predictProba,
      predict: (rows) => predictProba(rows).map((pm) => (pm[pos] >= 0.5 ? pos : neg)),
    };
  }

  // Multiclass One-vs-Rest ensembles
  const scorers = classes.map((cls) => ({ cls, score: trainBinaryEnsemble(cls) }));
  const predictProba = (rows: number[][]) =>
    rows.map((x) => {
      const raw: Record<string, number> = {};
      let sum = 0;
      scorers.forEach(({ cls, score }) => {
        const p = 1 / (1 + Math.exp(-2 * Math.max(-15, Math.min(15, score(x)))));
        raw[cls] = p;
        sum += p;
      });
      if (sum > 0) classes.forEach((c) => (raw[c] /= sum));
      return raw;
    });

  return {
    predictProba,
    predict: (rows) =>
      predictProba(rows).map((pm) => Object.entries(pm).sort((a, b) => b[1] - a[1])[0]?.[0] ?? classes[0]),
  };
}

// 19. Support Vector Regression (Linear Epsilon-Insensitive SVR via Subgradient Optimization)
export function fitSVR(
  X: number[][],
  y: number[],
  C = 1.0,
  epsilon = 0.1,
  epochs = 160,
): {
  weights: number[];
  bias: number;
  epsilonTube: number;
  supportVectorCount: number;
  lossHistory: LossPoint[];
  predict: (rows: number[][]) => number[];
} {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  if (n === 0 || d === 0) {
    return { weights: [], bias: 0, epsilonTube: 0, supportVectorCount: 0, lossHistory: [], predict: (r) => r.map(() => 0) };
  }

  // Standardize internal solver coordinates so SVR converges regardless of raw feature scale
  const meanY = y.reduce((a, b) => a + b, 0) / n;
  const stdY = Math.sqrt(y.reduce((s, v) => s + (v - meanY) ** 2, 0) / n) || 1;
  const ys = y.map((v) => (v - meanY) / stdY);

  const colMeans = Array.from({ length: d }, (_, j) => X.reduce((s, r) => s + r[j], 0) / n);
  const colStds = Array.from({ length: d }, (_, j) => {
    const m = colMeans[j];
    const v = X.reduce((s, r) => s + (r[j] - m) ** 2, 0) / n;
    return Math.sqrt(v) || 1;
  });
  const Xs = X.map((r) => r.map((v, j) => (v - colMeans[j]) / colStds[j]));

  const ws = Array(d).fill(0);
  let bs = 0;
  const lossHistory: LossPoint[] = [];

  for (let ep = 0; ep < epochs; ep++) {
    const lr = 0.22 / (1 + 0.015 * ep);
    const dw = ws.map((w) => w / n);
    let db = 0;
    let totalLoss = (0.5 / n) * ws.reduce((s, w) => s + w * w, 0);

    for (let i = 0; i < n; i++) {
      let pred = bs;
      for (let j = 0; j < d; j++) pred += ws[j] * Xs[i][j];
      const err = pred - ys[i];
      const absErr = Math.abs(err);
      if (absErr > epsilon) {
        const excess = absErr - epsilon;
        totalLoss += (C / n) * excess;
        const sign = err > 0 ? 1 : -1;
        db += (C / n) * sign;
        for (let j = 0; j < d; j++) {
          dw[j] += (C / n) * sign * Xs[i][j];
        }
      }
    }

    bs -= lr * db;
    for (let j = 0; j < d; j++) ws[j] -= lr * dw[j];

    if (ep % 6 === 0 || ep === epochs - 1) {
      lossHistory.push({ iter: ep + 1, cost: Number(totalLoss.toFixed(4)) });
    }
  }

  // Transform parameters back to the caller's X and y space
  const weights = ws.map((wj, j) => (wj * stdY) / colStds[j]);
  const bias = meanY + bs * stdY - weights.reduce((s, wj, j) => s + wj * colMeans[j], 0);
  const epsilonTube = epsilon * stdY;

  let supportVectorCount = 0;
  for (let i = 0; i < n; i++) {
    const p = bias + X[i].reduce((s, v, j) => s + v * weights[j], 0);
    if (Math.abs(p - y[i]) >= epsilonTube * 0.95) supportVectorCount++;
  }

  return {
    weights,
    bias,
    epsilonTube,
    supportVectorCount,
    lossHistory,
    predict: (rows: number[][]) =>
      rows.map((r) => bias + r.reduce((s, val, j) => s + val * (weights[j] ?? 0), 0)),
  };
}

// 20. Permutation Feature Importance (Model-agnostic on real held-out Test Split)
export interface FeatureImportanceItem {
  feature: string;
  rawDrop: number;
  importancePct: number;
}

export function computeFeatureImportances(
  featureNames: string[],
  XEval: number[][],
  task: 'regression' | 'classification',
  predictNumeric: ((rows: number[][]) => number[]) | null,
  yTrueNumeric: number[] | null,
  predictLabels: ((rows: number[][]) => string[]) | null,
  yTrueLabels: string[] | null,
): FeatureImportanceItem[] {
  const n = XEval.length;
  const d = featureNames.length;
  if (n < 3 || d === 0) return [];

  const baselineScore = (() => {
    if (task === 'regression' && predictNumeric && yTrueNumeric) {
      return computeRegressionMetrics(yTrueNumeric, predictNumeric(XEval), d).r2;
    }
    if (task === 'classification' && predictLabels && yTrueLabels) {
      const preds = predictLabels(XEval);
      return preds.filter((p, i) => p === yTrueLabels[i]).length / n;
    }
    return 0;
  })();

  const rng = seededRandom(123);
  const rawDrops = featureNames.map((feature, colIdx) => {
    const permutedCol = XEval.map((r) => r[colIdx]);
    for (let i = permutedCol.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [permutedCol[i], permutedCol[j]] = [permutedCol[j], permutedCol[i]];
    }
    const XPerm = XEval.map((r, rIdx) => {
      const copy = r.slice();
      copy[colIdx] = permutedCol[rIdx];
      return copy;
    });
    let permScore = baselineScore;
    if (task === 'regression' && predictNumeric && yTrueNumeric) {
      permScore = computeRegressionMetrics(yTrueNumeric, predictNumeric(XPerm), d).r2;
    } else if (task === 'classification' && predictLabels && yTrueLabels) {
      const preds = predictLabels(XPerm);
      permScore = preds.filter((p, i) => p === yTrueLabels[i]).length / n;
    }
    const drop = Math.max(0, baselineScore - permScore);
    return { feature, rawDrop: Number(drop.toFixed(4)) };
  });

  const sumDrop = rawDrops.reduce((s, item) => s + item.rawDrop, 0);
  return rawDrops
    .map((item) => ({
      ...item,
      importancePct: sumDrop > 1e-6 ? Number(((item.rawDrop / sumDrop) * 100).toFixed(1)) : Number((100 / d).toFixed(1)),
    }))
    .sort((a, b) => b.importancePct - a.importancePct);
}

// 21. Real Learning Curve (Train vs Held-out Test score across increasing training sizes)
export interface LearningCurvePoint {
  fractionPct: number;
  trainSize: number;
  trainScore: number;
  testScore: number;
}

export function computeLearningCurve(
  fractions: number[],
  XTrain: number[][],
  XTest: number[][],
  task: 'regression' | 'classification',
  yTrainNum: number[] | null,
  yTestNum: number[] | null,
  yTrainCls: string[] | null,
  yTestCls: string[] | null,
  fitAndPredictReg?: (Xsub: number[][], ysub: number[]) => (rows: number[][]) => number[],
  fitAndPredictCls?: (Xsub: number[][], ysub: string[]) => (rows: number[][]) => string[],
): LearningCurvePoint[] {
  const n = XTrain.length;
  if (n < 4 || XTest.length < 1) return [];

  const points: LearningCurvePoint[] = [];
  for (const frac of fractions) {
    const size = Math.max(3, Math.min(n, Math.round(n * frac)));
    const Xsub = XTrain.slice(0, size);

    if (task === 'regression' && yTrainNum && yTestNum && fitAndPredictReg) {
      const ysub = yTrainNum.slice(0, size);
      const predFn = fitAndPredictReg(Xsub, ysub);
      const trR2 = computeRegressionMetrics(ysub, predFn(Xsub), Xsub[0]?.length ?? 1).r2;
      const teR2 = computeRegressionMetrics(yTestNum, predFn(XTest), Xsub[0]?.length ?? 1).r2;
      points.push({
        fractionPct: Math.round(frac * 100),
        trainSize: size,
        trainScore: Number(Math.max(-1, Math.min(1, trR2)).toFixed(4)),
        testScore: Number(Math.max(-1, Math.min(1, teR2)).toFixed(4)),
      });
    } else if (task === 'classification' && yTrainCls && yTestCls && fitAndPredictCls) {
      const ysub = yTrainCls.slice(0, size);
      // Need at least 2 classes in slice if full yTrain has >=2 classes
      if (new Set(ysub).size < 2 && size < n) continue;
      const predFn = fitAndPredictCls(Xsub, ysub);
      const trPreds = predFn(Xsub);
      const tePreds = predFn(XTest);
      const trAcc = trPreds.filter((p, i) => p === ysub[i]).length / ysub.length;
      const teAcc = tePreds.filter((p, i) => p === yTestCls[i]).length / yTestCls.length;
      points.push({
        fractionPct: Math.round(frac * 100),
        trainSize: size,
        trainScore: Number(trAcc.toFixed(4)),
        testScore: Number(teAcc.toFixed(4)),
      });
    }
  }
  return points;
}

