import { MathEngineId } from '../types';

export interface MathCalcStep {
  stepNumber: number;
  title: string;
  whyRequired: string;
  formulaLatex: string;
  substitution: string;
  intermediateResult: string;
  meaning: string;
}

export interface MathEngineOutput {
  id: MathEngineId;
  title: string;
  subtitle: string;
  whyFormulaRequired: string;
  symbols: { symbol: string; meaning: string }[];
  steps: MathCalcStep[];
  finalAnswer: string;
  algorithmConnection: string;
  pythonCode: string;
  pythonOutput: string;
}

const fmt = (n: number, d = 4) => {
  if (!Number.isFinite(n)) return '0';
  const rounded = Number(n.toFixed(d));
  return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(d).replace(/\.?0+$/, '');
};

export interface LinearRegInputs {
  x: number[];
  y: number[];
  predictX: number;
}

export function computeLinearRegressionSteps(inputs: LinearRegInputs): MathEngineOutput {
  const n = Math.min(inputs.x.length, inputs.y.length);
  const xs = inputs.x.slice(0, n);
  const ys = inputs.y.slice(0, n);

  const sumX = xs.reduce((a, b) => a + b, 0);
  const sumY = ys.reduce((a, b) => a + b, 0);
  const meanX = sumX / n;
  const meanY = sumY / n;

  const dx = xs.map((x) => x - meanX);
  const dy = ys.map((y) => y - meanY);
  const prod = dx.map((d, i) => d * dy[i]);
  const dxSq = dx.map((d) => d * d);

  const num = prod.reduce((a, b) => a + b, 0);
  const den = dxSq.reduce((a, b) => a + b, 0);
  const m = den === 0 ? 0 : num / den;
  const b = meanY - m * meanX;
  const predNew = m * inputs.predictX + b;

  const yHat = xs.map((x) => m * x + b);
  const residuals = ys.map((y, i) => y - yHat[i]);
  const sqErrors = residuals.map((e) => e * e);
  const sse = sqErrors.reduce((a, c) => a + c, 0);
  const mse = sse / n;
  const sst = dy.reduce((a, d) => a + d * d, 0);
  const r2 = sst === 0 ? 1 : 1 - sse / sst;

  return {
    id: 'linear-regression',
    title: 'Simple Linear Regression (OLS)',
    subtitle: 'Complete 14-step Ordinary Least Squares derivation and line-by-line calculation',
    whyFormulaRequired:
      'We want to find the single straight line y = mx + b that passes as close as possible to every data point, minimizing the total squared vertical error.',
    symbols: [
      { symbol: 'n', meaning: 'Total number of training examples' },
      { symbol: 'x_i, y_i', meaning: 'Individual input feature value and actual target value' },
      { symbol: '\\bar{x}, \\bar{y}', meaning: 'Arithmetic means of X and Y' },
      { symbol: 'm', meaning: 'Slope (change in Y per 1 unit increase in X)' },
      { symbol: 'b', meaning: 'Y-intercept (predicted Y when X = 0)' },
      { symbol: '\\hat{y}_i', meaning: 'Model prediction for row i' },
    ],
    steps: [
      {
        stepNumber: 1,
        title: 'Understand the dataset',
        whyRequired: 'Every ML model starts by inspecting how many paired observations we have.',
        formulaLatex: 'D = \\{(x_1, y_1), (x_2, y_2), \\dots, (x_n, y_n)\\}',
        substitution: `n = ${n} pairs: ${xs.map((x, i) => `(${fmt(x)}, ${fmt(ys[i])})`).join(', ')}`,
        intermediateResult: `n = ${n}`,
        meaning: `We have ${n} labeled examples to learn the linear relationship.`,
      },
      {
        stepNumber: 2,
        title: 'Identify X and Y',
        whyRequired: 'Separate the independent input feature (X) from the dependent target variable (Y).',
        formulaLatex: 'X = [x_1, \\dots, x_n], \\quad Y = [y_1, \\dots, y_n]',
        substitution: `X = [${xs.map((v) => fmt(v)).join(', ')}],  Y = [${ys.map((v) => fmt(v)).join(', ')}]`,
        intermediateResult: `Input count = ${n}, Target count = ${n}`,
        meaning: 'X is what we know before predicting; Y is the continuous number we want to predict.',
      },
      {
        stepNumber: 3,
        title: 'Calculate Mean of X',
        whyRequired: 'The best-fit line always passes through the center of mass (x̄, ȳ).',
        formulaLatex: '\\bar{x} = \\frac{1}{n} \\sum_{i=1}^{n} x_i',
        substitution: `(${xs.map((v) => fmt(v)).join(' + ')}) / ${n} = ${fmt(sumX)} / ${n}`,
        intermediateResult: `x̄ = ${fmt(meanX)}`,
        meaning: `The average value of feature X is ${fmt(meanX)}.`,
      },
      {
        stepNumber: 4,
        title: 'Calculate Mean of Y',
        whyRequired: 'Finding the average of Y anchors the vertical center of our data.',
        formulaLatex: '\\bar{y} = \\frac{1}{n} \\sum_{i=1}^{n} y_i',
        substitution: `(${ys.map((v) => fmt(v)).join(' + ')}) / ${n} = ${fmt(sumY)} / ${n}`,
        intermediateResult: `ȳ = ${fmt(meanY)}`,
        meaning: `Without using X at all, our baseline average prediction would be ${fmt(meanY)}.`,
      },
      {
        stepNumber: 5,
        title: 'Calculate Deviations from the Mean',
        whyRequired: 'Measuring how far each point lies from the center reveals whether X and Y move together.',
        formulaLatex: 'dx_i = x_i - \\bar{x}, \\quad dy_i = y_i - \\bar{y}',
        substitution: xs
          .map((_, i) => `Row ${i + 1}: dx=${fmt(xs[i])}-${fmt(meanX)}=${fmt(dx[i])}, dy=${fmt(ys[i])}-${fmt(meanY)}=${fmt(dy[i])}`)
          .join(' | '),
        intermediateResult: `dx = [${dx.map((v) => fmt(v)).join(', ')}], dy = [${dy.map((v) => fmt(v)).join(', ')}]`,
        meaning: 'Positive dx and dy together indicate X and Y rise together.',
      },
      {
        stepNumber: 6,
        title: 'Calculate Covariance-related Numerator',
        whyRequired: 'Derived by setting ∂MSE/∂m = 0; this measures the joint variation of X and Y.',
        formulaLatex: '\\text{Num} = \\sum_{i=1}^{n} (x_i - \\bar{x})(y_i - \\bar{y})',
        substitution: prod.map((p, i) => `(${fmt(dx[i])})×(${fmt(dy[i])})=${fmt(p)}`).join(' + '),
        intermediateResult: `Numerator = ${fmt(num)}`,
        meaning:
          num >= 0
            ? 'A positive numerator means Y tends to increase as X increases.'
            : 'A negative numerator means Y tends to decrease as X increases.',
      },
      {
        stepNumber: 7,
        title: 'Calculate Variance-related Denominator',
        whyRequired: 'Dividing by the spread of X scales the covariance into units of Y per unit of X.',
        formulaLatex: '\\text{Den} = \\sum_{i=1}^{n} (x_i - \\bar{x})^2',
        substitution: dxSq.map((s, i) => `(${fmt(dx[i])})²=${fmt(s)}`).join(' + '),
        intermediateResult: `Denominator = ${fmt(den)}`,
        meaning: `Total squared spread of X around its mean is ${fmt(den)}.`,
      },
      {
        stepNumber: 8,
        title: 'Calculate Slope (m)',
        whyRequired: 'Slope tells the model how strongly Y responds to a 1-unit change in X.',
        formulaLatex: 'm = \\frac{\\sum (x_i - \\bar{x})(y_i - \\bar{y})}{\\sum (x_i - \\bar{x})^2}',
        substitution: `${fmt(num)} / ${fmt(den)}`,
        intermediateResult: `m = ${fmt(m)}`,
        meaning: `Every +1 increase in X changes predicted Y by ${fmt(m)} units.`,
      },
      {
        stepNumber: 9,
        title: 'Calculate Intercept (b)',
        whyRequired: 'Since the OLS line passes through (x̄, ȳ), setting ∂MSE/∂b = 0 gives b = ȳ − m·x̄.',
        formulaLatex: 'b = \\bar{y} - m\\bar{x}',
        substitution: `${fmt(meanY)} - (${fmt(m)} × ${fmt(meanX)}) = ${fmt(meanY)} - ${fmt(m * meanX)}`,
        intermediateResult: `b = ${fmt(b)}`,
        meaning: `When X = 0, the model baseline prediction is ${fmt(b)}.`,
      },
      {
        stepNumber: 10,
        title: 'Form the Regression Equation',
        whyRequired: 'This compact equation IS the trained Linear Regression model (2 learned parameters: m and b).',
        formulaLatex: '\\hat{y} = m x + b',
        substitution: `ŷ = ${fmt(m)}x + (${fmt(b)})`,
        intermediateResult: `ŷ = ${fmt(m)}x ${b >= 0 ? '+' : '-'} ${fmt(Math.abs(b))}`,
        meaning: 'Now we can plug in any new X value to predict Y immediately.',
      },
      {
        stepNumber: 11,
        title: `Predict a New Value (x = ${fmt(inputs.predictX)})`,
        whyRequired: 'Inference uses our learned parameters (m, b) on unseen input.',
        formulaLatex: '\\hat{y}_{\\text{new}} = m \\cdot x_{\\text{new}} + b',
        substitution: `(${fmt(m)} × ${fmt(inputs.predictX)}) + (${fmt(b)}) = ${fmt(m * inputs.predictX)} + (${fmt(b)})`,
        intermediateResult: `ŷ(${fmt(inputs.predictX)}) = ${fmt(predNew)}`,
        meaning: `For X = ${fmt(inputs.predictX)}, the model predicts Y = ${fmt(predNew)}.`,
      },
      {
        stepNumber: 12,
        title: 'Calculate Residuals (Errors)',
        whyRequired: 'To measure accuracy, compare every actual y_i with predicted ŷ_i.',
        formulaLatex: 'e_i = y_i - \\hat{y}_i',
        substitution: ys
          .map((y, i) => `e${i + 1} = ${fmt(y)} - ${fmt(yHat[i])} = ${fmt(residuals[i])}`)
          .join(' | '),
        intermediateResult: `Residuals = [${residuals.map((e) => fmt(e)).join(', ')}]`,
        meaning: 'Notice that the sum of OLS residuals is 0 (positive and negative errors balance out).',
      },
      {
        stepNumber: 13,
        title: 'Calculate Mean Squared Error (MSE) & R²',
        whyRequired: 'Squaring errors prevents +/- cancellation and penalizes large mistakes.',
        formulaLatex: '\\text{MSE} = \\frac{1}{n}\\sum e_i^2, \\quad R^2 = 1 - \\frac{\\sum e_i^2}{\\sum (y_i - \\bar{y})^2}',
        substitution: `SSE = (${sqErrors.map((s) => fmt(s)).join(' + ')}) = ${fmt(sse)} → MSE = ${fmt(sse)} / ${n}`,
        intermediateResult: `MSE = ${fmt(mse)},  R² = ${fmt(r2)}`,
        meaning: `The line explains ${fmt(r2 * 100, 1)}% of the variance in Y with average squared error ${fmt(mse)}.`,
      },
      {
        stepNumber: 14,
        title: 'Final Result & Interpretation',
        whyRequired: 'Synthesize the numbers back into a clear ML takeaway.',
        formulaLatex: `\\hat{y} = ${fmt(m)}x ${b >= 0 ? '+' : '-'} ${fmt(Math.abs(b))}`,
        substitution: `Parameters learned: slope m = ${fmt(m)}, intercept b = ${fmt(b)}, R² = ${fmt(r2)}`,
        intermediateResult: `Prediction at x=${fmt(inputs.predictX)} → ${fmt(predNew)}`,
        meaning: 'Training Linear Regression simply means finding the exact m and b that minimize MSE!',
      },
    ],
    finalAnswer: `ŷ = ${fmt(m)}x ${b >= 0 ? '+' : '-'} ${fmt(Math.abs(b))}   |   ŷ(${fmt(inputs.predictX)}) = ${fmt(predNew)}   |   MSE = ${fmt(mse)}   |   R² = ${fmt(r2)}`,
    algorithmConnection:
      'Scikit-learn LinearRegression().fit(X, y) solves these exact closed-form normal equations (via QR/SVD decomposition for multi-feature stability) to find weights m and intercept b.',
    pythonCode: `import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

X = np.array([${xs.map((v) => fmt(v)).join(', ')}]).reshape(-1, 1)
y = np.array([${ys.map((v) => fmt(v)).join(', ')}])

model = LinearRegression()
model.fit(X, y)

m = model.coef_[0]
b = model.intercept_
y_pred = model.predict(X)
new_pred = model.predict([[${fmt(inputs.predictX)}]])[0]

print(f"Slope (m): {m:.4f}")
print(f"Intercept (b): {b:.4f}")
print(f"Prediction at X=${fmt(inputs.predictX)}: {new_pred:.4f}")
print(f"MSE: {mean_squared_error(y, y_pred):.4f}")
print(f"R2 Score: {r2_score(y, y_pred):.4f}")`,
    pythonOutput: `Slope (m): ${m.toFixed(4)}
Intercept (b): ${b.toFixed(4)}
Prediction at X=${fmt(inputs.predictX)}: ${predNew.toFixed(4)}
MSE: ${mse.toFixed(4)}
R2 Score: ${r2.toFixed(4)}`,
  };
}

export function computeGradientDescentSteps(inputs: {
  startW: number;
  targetMin: number;
  learningRate: number;
  iterations: number;
}): MathEngineOutput {
  const { startW, targetMin, learningRate, iterations } = inputs;
  // Cost function: J(w) = (w - targetMin)^2 + 1
  const steps: MathCalcStep[] = [];
  let w = startW;

  for (let t = 1; t <= Math.min(iterations, 8); t++) {
    const cost = (w - targetMin) ** 2 + 1;
    const grad = 2 * (w - targetMin);
    const nextW = w - learningRate * grad;
    const nextCost = (nextW - targetMin) ** 2 + 1;

    steps.push({
      stepNumber: t,
      title: `Iteration ${t}: Update weight w`,
      whyRequired: 'Move slightly in the opposite direction of the slope (gradient) to go downhill on the cost curve.',
      formulaLatex: 'w_{t} = w_{t-1} - \\alpha \\cdot \\frac{dJ}{dw}',
      substitution: `J(${fmt(w)}) = (${fmt(w)}-${fmt(targetMin)})²+1 = ${fmt(cost)},  grad = 2(${fmt(w)}-${fmt(targetMin)}) = ${fmt(grad)},  w_new = ${fmt(w)} - ${fmt(learningRate)}×(${fmt(grad)})`,
      intermediateResult: `w = ${fmt(nextW)},  New Cost = ${fmt(nextCost)}`,
      meaning:
        nextCost < cost
          ? `Cost dropped from ${fmt(cost)} to ${fmt(nextCost)}! Weight moved closer to optimum ${fmt(targetMin)}.`
          : `Warning: Learning rate α=${fmt(learningRate)} is too large — cost jumped from ${fmt(cost)} to ${fmt(nextCost)} (overshooting)!`,
    });
    w = nextW;
  }

  return {
    id: 'gradient-descent',
    title: 'Gradient Descent Optimization',
    subtitle: 'Step-by-step derivative computation and iterative weight updates',
    whyFormulaRequired:
      'When datasets have thousands of features or non-linear losses (like Logistic Regression), closed-form formulas are impractical. Gradient Descent iteratively walks downhill until it reaches minimum cost.',
    symbols: [
      { symbol: 'w', meaning: 'Model parameter (weight) being optimized' },
      { symbol: 'J(w)', meaning: 'Cost function measuring total error' },
      { symbol: '\\alpha', meaning: 'Learning rate (step size hyperparameter)' },
      { symbol: '\\frac{dJ}{dw}', meaning: 'Gradient (slope of cost curve at current w)' },
    ],
    steps,
    finalAnswer: `After ${steps.length} iterations: w = ${fmt(w)},  Cost J(w) = ${fmt((w - targetMin) ** 2 + 1)} (True minimum at w = ${fmt(targetMin)}, J = 1)`,
    algorithmConnection:
      'Every iterative ML trainer (SGDClassifier, LogisticRegression solvers, XGBoost gradient steps) follows this exact rule: new_param = old_param - learning_rate * gradient.',
    pythonCode: `w = ${fmt(startW)}
alpha = ${fmt(learningRate)}
target = ${fmt(targetMin)}

for step in range(1, ${steps.length + 1}):
    cost = (w - target) ** 2 + 1
    grad = 2 * (w - target)
    w = w - alpha * grad
    print(f"Step {step}: w={w:.4f}, cost={(w-target)**2+1:.4f}")`,
    pythonOutput: steps
      .map((s) => `Step ${s.stepNumber}: ${s.intermediateResult}`)
      .join('\n'),
  };
}

export function computeLogisticRegressionSteps(inputs: {
  w: number;
  b: number;
  x: number;
  yTrue: 0 | 1;
  alpha: number;
}): MathEngineOutput {
  const { w, b, x, yTrue, alpha } = inputs;
  const z = w * x + b;
  const p = 1 / (1 + Math.exp(-z));
  const eps = 1e-12;
  const pClamped = Math.min(1 - eps, Math.max(eps, p));
  const loss = -(yTrue * Math.log(pClamped) + (1 - yTrue) * Math.log(1 - pClamped));
  const error = p - yTrue;
  const dw = error * x;
  const db = error;
  const wNew = w - alpha * dw;
  const bNew = b - alpha * db;

  return {
    id: 'logistic-regression',
    title: 'Logistic Regression & Binary Cross-Entropy',
    subtitle: 'From linear score z to Sigmoid probability, Log Loss, and parameter update',
    whyFormulaRequired:
      'Linear regression outputs (-∞, +∞), which cannot represent probabilities [0, 1]. The Sigmoid function squashes any real number into a valid probability.',
    symbols: [
      { symbol: 'z', meaning: 'Log-odds linear combination (wx + b)' },
      { symbol: '\\sigma(z)', meaning: 'Sigmoid probability P(y = 1 | x)' },
      { symbol: 'y', meaning: 'True binary class label (0 or 1)' },
      { symbol: 'L', meaning: 'Binary Cross-Entropy (Log Loss)' },
    ],
    steps: [
      {
        stepNumber: 1,
        title: 'Compute Linear Score (Log-Odds z)',
        whyRequired: 'Combine input feature x with weight w and bias b.',
        formulaLatex: 'z = w \\cdot x + b',
        substitution: `(${fmt(w)} × ${fmt(x)}) + (${fmt(b)})`,
        intermediateResult: `z = ${fmt(z)}`,
        meaning: 'Positive z leans toward Class 1; negative z leans toward Class 0.',
      },
      {
        stepNumber: 2,
        title: 'Apply Sigmoid Activation',
        whyRequired: 'Convert unbounded z into a calibrated probability between 0 and 1.',
        formulaLatex: '\\hat{p} = \\sigma(z) = \\frac{1}{1 + e^{-z}}',
        substitution: `1 / (1 + e^(${fmt(-z)})) = 1 / (1 + ${fmt(Math.exp(-z))})`,
        intermediateResult: `p̂ = ${fmt(p)} (${fmt(p * 100, 1)}%)`,
        meaning: `The model estimates a ${fmt(p * 100, 1)}% chance of Class 1 → Predicted class: ${p >= 0.5 ? 1 : 0}.`,
      },
      {
        stepNumber: 3,
        title: 'Compute Binary Cross-Entropy (Log Loss)',
        whyRequired: 'Penalize confident wrong predictions heavily with a convex loss surface.',
        formulaLatex: 'L = -[y \\ln(\\hat{p}) + (1 - y) \\ln(1 - \\hat{p})]',
        substitution: `-[${yTrue}·ln(${fmt(pClamped)}) + ${1 - yTrue}·ln(${fmt(1 - pClamped)})]`,
        intermediateResult: `Log Loss = ${fmt(loss)}`,
        meaning:
          loss < 0.3
            ? 'Low loss: predicted probability agrees strongly with the true label.'
            : 'Higher loss: the model needs to adjust w and b toward the true label.',
      },
      {
        stepNumber: 4,
        title: 'Compute Gradients',
        whyRequired: 'Calculus shows the derivative of Log Loss wrt z simplifies cleanly to (p̂ − y).',
        formulaLatex: '\\frac{\\partial L}{\\partial w} = (\\hat{p} - y) x, \\quad \\frac{\\partial L}{\\partial b} = \\hat{p} - y',
        substitution: `error = ${fmt(p)} - ${yTrue} = ${fmt(error)} → ∂L/∂w = ${fmt(error)}×${fmt(x)} = ${fmt(dw)}, ∂L/∂b = ${fmt(db)}`,
        intermediateResult: `dw = ${fmt(dw)}, db = ${fmt(db)}`,
        meaning: 'The gradient direction tells us which way increases error so we step opposite.',
      },
      {
        stepNumber: 5,
        title: 'Update Weight and Bias',
        whyRequired: 'Improve the decision boundary for the next prediction.',
        formulaLatex: 'w_{\\text{new}} = w - \\alpha \\cdot dw, \\quad b_{\\text{new}} = b - \\alpha \\cdot db',
        substitution: `w_new = ${fmt(w)} - ${fmt(alpha)}×(${fmt(dw)}),  b_new = ${fmt(b)} - ${fmt(alpha)}×(${fmt(db)})`,
        intermediateResult: `w_new = ${fmt(wNew)}, b_new = ${fmt(bNew)}`,
        meaning: 'One gradient step moves the probability closer to the true class.',
      },
    ],
    finalAnswer: `P(y=1) = ${fmt(p)} | Log Loss = ${fmt(loss)} | Updated w = ${fmt(wNew)}, b = ${fmt(bNew)}`,
    algorithmConnection:
      'Scikit-learn LogisticRegression optimizes this exact Log Loss (with optional L2 penalty) across all rows using L-BFGS or SAGA solvers.',
    pythonCode: `import numpy as np

w, b, x, y, alpha = ${fmt(w)}, ${fmt(b)}, ${fmt(x)}, ${yTrue}, ${fmt(alpha)}
z = w * x + b
p = 1 / (1 + np.exp(-z))
loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
dw = (p - y) * x
db = (p - y)
w_new, b_new = w - alpha * dw, b - alpha * db
print(f"z={z:.4f}, p={p:.4f}, loss={loss:.4f}, w_new={w_new:.4f}, b_new={b_new:.4f}")`,
    pythonOutput: `z=${z.toFixed(4)}, p=${p.toFixed(4)}, loss=${loss.toFixed(4)}, w_new=${wNew.toFixed(4)}, b_new=${bNew.toFixed(4)}`,
  };
}

export function computeKNNSteps(inputs: {
  points: { x1: number; x2: number; label: string }[];
  queryX1: number;
  queryX2: number;
  k: number;
}): MathEngineOutput {
  const { points, queryX1, queryX2, k } = inputs;
  const dists = points.map((pt, idx) => {
    const dx1 = pt.x1 - queryX1;
    const dx2 = pt.x2 - queryX2;
    const dist = Math.sqrt(dx1 * dx1 + dx2 * dx2);
    return { ...pt, idx: idx + 1, dx1, dx2, dist };
  });
  const sorted = [...dists].sort((a, b) => a.dist - b.dist);
  const kClamped = Math.max(1, Math.min(k, sorted.length));
  const neighbors = sorted.slice(0, kClamped);

  const counts: Record<string, number> = {};
  neighbors.forEach((n) => {
    counts[n.label] = (counts[n.label] || 0) + 1;
  });
  const winner = Object.entries(counts).sort((a, b) => b[1] - a[1])[0]?.[0] ?? 'A';

  return {
    id: 'knn',
    title: 'K-Nearest Neighbors (Euclidean Distance)',
    subtitle: 'Line-by-line distance calculations, neighbor ranking, and majority vote',
    whyFormulaRequired:
      'KNN makes zero assumptions about data distribution. To classify a new point, it measures geometric closeness to every stored training point.',
    symbols: [
      { symbol: 'q', meaning: 'Query point to classify (q₁, q₂)' },
      { symbol: 'd(p, q)', meaning: 'Euclidean straight-line distance' },
      { symbol: 'K', meaning: 'Number of closest neighbors consulted' },
    ],
    steps: [
      {
        stepNumber: 1,
        title: 'Compute Coordinate Differences',
        whyRequired: 'Measure horizontal and vertical gaps between the query point and each training point.',
        formulaLatex: '\\Delta x_1 = x_{1,i} - q_1, \\quad \\Delta x_2 = x_{2,i} - q_2',
        substitution: dists
          .map((d) => `P${d.idx}(${fmt(d.x1)},${fmt(d.x2)}): Δx₁=${fmt(d.dx1)}, Δx₂=${fmt(d.dx2)}`)
          .join(' | '),
        intermediateResult: `Computed differences for ${dists.length} points`,
        meaning: 'Each pair (Δx₁, Δx₂) forms the two legs of a right triangle.',
      },
      {
        stepNumber: 2,
        title: 'Apply Euclidean Distance Formula',
        whyRequired: 'Pythagoras theorem turns coordinate differences into true straight-line distance.',
        formulaLatex: 'd_i = \\sqrt{(x_{1,i} - q_1)^2 + (x_{2,i} - q_2)^2}',
        substitution: dists
          .map((d) => `d${d.idx} = √(${fmt(d.dx1)}² + ${fmt(d.dx2)}²) = √${fmt(d.dx1 ** 2 + d.dx2 ** 2)} = ${fmt(d.dist)}`)
          .join(' | '),
        intermediateResult: dists.map((d) => `d${d.idx}=${fmt(d.dist)}`).join(', '),
        meaning: 'Smaller distance means the training example is more similar to our query.',
      },
      {
        stepNumber: 3,
        title: `Sort Distances & Pick Top K = ${kClamped}`,
        whyRequired: 'Only the K closest examples are allowed to vote.',
        formulaLatex: 'N_K(q) = \\text{Top } K \\text{ smallest } d_i',
        substitution: sorted
          .map((d, rank) => `#${rank + 1}: P${d.idx} (dist=${fmt(d.dist)}, class=${d.label})`)
          .join(' → '),
        intermediateResult: `Top ${kClamped}: ${neighbors.map((n) => `P${n.idx}[${n.label}]`).join(', ')}`,
        meaning: `We keep only the ${kClamped} nearest points and ignore farther points.`,
      },
      {
        stepNumber: 4,
        title: 'Majority Vote Classification',
        whyRequired: 'The most frequent class among the K neighbors becomes the prediction.',
        formulaLatex: '\\hat{y} = \\arg\\max_{c} \\sum_{i \\in N_K(q)} \\mathbb{I}(y_i = c)',
        substitution: Object.entries(counts)
          .map(([lbl, cnt]) => `Class ${lbl}: ${cnt} vote(s)`)
          .join(', '),
        intermediateResult: `Predicted Class = ${winner}`,
        meaning: `Class ${winner} wins with ${counts[winner]}/${kClamped} neighbor votes.`,
      },
    ],
    finalAnswer: `Query (${fmt(queryX1)}, ${fmt(queryX2)}) → Class ${winner} (K = ${kClamped})`,
    algorithmConnection:
      'This exact calculation runs inside KNeighborsClassifier(n_neighbors=K). Because distance depends on feature scale, always StandardScale features first!',
    pythonCode: `import numpy as np
from sklearn.neighbors import KNeighborsClassifier

X = np.array([${points.map((p) => `[${fmt(p.x1)}, ${fmt(p.x2)}]`).join(', ')}])
y = np.array([${points.map((p) => `'${p.label}'`).join(', ')}])

knn = KNeighborsClassifier(n_neighbors=${kClamped})
knn.fit(X, y)
pred = knn.predict([[${fmt(queryX1)}, ${fmt(queryX2)}]])[0]
print("Predicted Class:", pred)`,
    pythonOutput: `Predicted Class: ${winner}`,
  };
}

export function computeDecisionTreeGiniSteps(inputs: {
  leftPos: number;
  leftNeg: number;
  rightPos: number;
  rightNeg: number;
}): MathEngineOutput {
  const { leftPos, leftNeg, rightPos, rightNeg } = inputs;
  const totalLeft = leftPos + leftNeg;
  const totalRight = rightPos + rightNeg;
  const totalParent = totalLeft + totalRight;
  const parentPos = leftPos + rightPos;
  const parentNeg = leftNeg + rightNeg;

  const gini = (pos: number, neg: number) => {
    const t = pos + neg;
    if (t === 0) return 0;
    const p1 = pos / t;
    const p0 = neg / t;
    return 1 - (p1 * p1 + p0 * p0);
  };

  const entropy = (pos: number, neg: number) => {
    const t = pos + neg;
    if (t === 0) return 0;
    const p1 = pos / t;
    const p0 = neg / t;
    const t1 = p1 > 0 ? -p1 * Math.log2(p1) : 0;
    const t0 = p0 > 0 ? -p0 * Math.log2(p0) : 0;
    return t1 + t0;
  };

  const gParent = gini(parentPos, parentNeg);
  const gLeft = gini(leftPos, leftNeg);
  const gRight = gini(rightPos, rightNeg);
  const gWeighted = totalParent === 0 ? 0 : (totalLeft / totalParent) * gLeft + (totalRight / totalParent) * gRight;
  const giniGain = gParent - gWeighted;

  const hParent = entropy(parentPos, parentNeg);
  const hLeft = entropy(leftPos, leftNeg);
  const hRight = entropy(rightPos, rightNeg);
  const hWeighted = totalParent === 0 ? 0 : (totalLeft / totalParent) * hLeft + (totalRight / totalParent) * hRight;
  const infoGain = hParent - hWeighted;

  return {
    id: 'decision-tree-gini',
    title: 'Decision Tree Impurity: Gini & Information Gain',
    subtitle: 'Compare parent impurity vs weighted child impurity to score a candidate split',
    whyFormulaRequired:
      'A Decision Tree must choose which feature & threshold splits mixed classes into the purest possible groups. Gini Impurity and Entropy quantify how mixed a node is.',
    symbols: [
      { symbol: 'p_k', meaning: 'Proportion of class k inside a node' },
      { symbol: 'Gini', meaning: 'Probability of misclassifying a randomly chosen sample (0 = pure)' },
      { symbol: 'H(S)', meaning: 'Shannon Entropy in bits (0 = pure, 1 = 50/50 split)' },
      { symbol: 'IG', meaning: 'Information Gain = Parent Entropy − Weighted Child Entropy' },
    ],
    steps: [
      {
        stepNumber: 1,
        title: 'Calculate Parent Node Impurity',
        whyRequired: 'Measure how mixed the dataset is BEFORE splitting.',
        formulaLatex: '\\text{Gini}(S) = 1 - (p_+^2 + p_-^2), \\quad H(S) = -\\sum p_k \\log_2 p_k',
        substitution: `Parent: ${parentPos} Yes, ${parentNeg} No (N=${totalParent}) → p₊=${fmt(parentPos / (totalParent || 1))}, p₋=${fmt(parentNeg / (totalParent || 1))}`,
        intermediateResult: `Gini(Parent) = ${fmt(gParent)},  Entropy(Parent) = ${fmt(hParent)} bits`,
        meaning: 'Values near 0.5 (Gini) or 1.0 (Entropy) mean maximum confusion.',
      },
      {
        stepNumber: 2,
        title: 'Calculate Left Child Impurity',
        whyRequired: 'Evaluate how pure the left branch becomes after the split.',
        formulaLatex: '\\text{Gini}(S_L) = 1 - \\left(\\frac{L_+}{N_L}\\right)^2 - \\left(\\frac{L_-}{N_L}\\right)^2',
        substitution: `Left: ${leftPos} Yes, ${leftNeg} No (N_L=${totalLeft})`,
        intermediateResult: `Gini(Left) = ${fmt(gLeft)},  Entropy(Left) = ${fmt(hLeft)} bits`,
        meaning: gLeft === 0 ? 'Left child is 100% pure!' : `Left child has impurity ${fmt(gLeft)}.`,
      },
      {
        stepNumber: 3,
        title: 'Calculate Right Child Impurity',
        whyRequired: 'Evaluate how pure the right branch becomes after the split.',
        formulaLatex: '\\text{Gini}(S_R) = 1 - \\left(\\frac{R_+}{N_R}\\right)^2 - \\left(\\frac{R_-}{N_R}\\right)^2',
        substitution: `Right: ${rightPos} Yes, ${rightNeg} No (N_R=${totalRight})`,
        intermediateResult: `Gini(Right) = ${fmt(gRight)},  Entropy(Right) = ${fmt(hRight)} bits`,
        meaning: gRight === 0 ? 'Right child is 100% pure!' : `Right child has impurity ${fmt(gRight)}.`,
      },
      {
        stepNumber: 4,
        title: 'Compute Weighted Child Impurity',
        whyRequired: 'Larger branches carry more samples, so their impurity must be weighted by size.',
        formulaLatex: '\\text{Gini}_{\\text{split}} = \\frac{N_L}{N}\\text{Gini}(S_L) + \\frac{N_R}{N}\\text{Gini}(S_R)',
        substitution: `(${totalLeft}/${totalParent})×${fmt(gLeft)} + (${totalRight}/${totalParent})×${fmt(gRight)}`,
        intermediateResult: `Weighted Gini = ${fmt(gWeighted)},  Weighted Entropy = ${fmt(hWeighted)}`,
        meaning: 'This is the remaining average impurity AFTER performing the split.',
      },
      {
        stepNumber: 5,
        title: 'Compute Gini Gain & Information Gain',
        whyRequired: 'The tree picks the split that reduces impurity the MOST.',
        formulaLatex: '\\text{Gain} = \\text{Impurity}(\\text{Parent}) - \\text{Impurity}_{\\text{split}}',
        substitution: `Gini Gain = ${fmt(gParent)} - ${fmt(gWeighted)} | Info Gain = ${fmt(hParent)} - ${fmt(hWeighted)}`,
        intermediateResult: `Gini Gain = ${fmt(giniGain)},  Info Gain = ${fmt(infoGain)} bits`,
        meaning: `This split reduces entropy by ${fmt(infoGain)} bits — higher gain wins the split!`,
      },
    ],
    finalAnswer: `Gini Reduction = ${fmt(giniGain)}   |   Information Gain = ${fmt(infoGain)} bits`,
    algorithmConnection:
      'DecisionTreeClassifier(criterion="gini") checks every feature threshold and picks the exact split maximizing Gini Gain.',
    pythonCode: `import math

def gini(p, n):
    t = p + n
    return 0 if t == 0 else 1 - (p/t)**2 - (n/t)**2

lp, ln, rp, rn = ${leftPos}, ${leftNeg}, ${rightPos}, ${rightNeg}
N = lp + ln + rp + rn
g_parent = gini(lp + rp, ln + rn)
g_weighted = ((lp+ln)/N)*gini(lp, ln) + ((rp+rn)/N)*gini(rp, rn)
print(f"Parent Gini: {g_parent:.4f}")
print(f"Weighted Split Gini: {g_weighted:.4f}")
print(f"Gini Gain: {g_parent - g_weighted:.4f}")`,
    pythonOutput: `Parent Gini: ${gParent.toFixed(4)}
Weighted Split Gini: ${gWeighted.toFixed(4)}
Gini Gain: ${giniGain.toFixed(4)}`,
  };
}

export function computeKMeansSteps(inputs: {
  points: { x: number; y: number }[];
  c1: { x: number; y: number };
  c2: { x: number; y: number };
}): MathEngineOutput {
  const { points, c1, c2 } = inputs;
  const dist = (a: { x: number; y: number }, b: { x: number; y: number }) =>
    Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2);

  const assignments = points.map((p, idx) => {
    const d1 = dist(p, c1);
    const d2 = dist(p, c2);
    const cluster = d1 <= d2 ? 1 : 2;
    return { idx: idx + 1, p, d1, d2, cluster };
  });

  const g1 = assignments.filter((a) => a.cluster === 1);
  const g2 = assignments.filter((a) => a.cluster === 2);

  const newC1 =
    g1.length > 0
      ? {
          x: g1.reduce((s, a) => s + a.p.x, 0) / g1.length,
          y: g1.reduce((s, a) => s + a.p.y, 0) / g1.length,
        }
      : c1;
  const newC2 =
    g2.length > 0
      ? {
          x: g2.reduce((s, a) => s + a.p.x, 0) / g2.length,
          y: g2.reduce((s, a) => s + a.p.y, 0) / g2.length,
        }
      : c2;

  const inertiaBefore = assignments.reduce((s, a) => s + (a.cluster === 1 ? a.d1 ** 2 : a.d2 ** 2), 0);
  const inertiaAfter = assignments.reduce(
    (s, a) => s + dist(a.p, a.cluster === 1 ? newC1 : newC2) ** 2,
    0,
  );

  return {
    id: 'kmeans',
    title: 'K-Means Clustering (1 Full Iteration)',
    subtitle: 'Distance to centroids, cluster assignment, centroid mean update, and Inertia',
    whyFormulaRequired:
      'Without labels, K-Means discovers natural groups by alternating between assigning points to nearest centers and moving centers to group averages.',
    symbols: [
      { symbol: '\\mu_k', meaning: 'Coordinates of cluster k centroid' },
      { symbol: 'd(x_i, \\mu_k)', meaning: 'Euclidean distance from point i to centroid k' },
      { symbol: 'J', meaning: 'Inertia (Within-Cluster Sum of Squared Distances)' },
    ],
    steps: [
      {
        stepNumber: 1,
        title: 'Calculate Distance to Each Centroid',
        whyRequired: 'Measure how close every data point is to C1 and C2.',
        formulaLatex: 'd(x_i, \\mu_k) = \\sqrt{(x_{i,1} - \\mu_{k,1})^2 + (x_{i,2} - \\mu_{k,2})^2}',
        substitution: assignments
          .map((a) => `P${a.idx}(${fmt(a.p.x)},${fmt(a.p.y)}): d(C1)=${fmt(a.d1)}, d(C2)=${fmt(a.d2)}`)
          .join(' | '),
        intermediateResult: `Computed ${assignments.length * 2} centroid distances`,
        meaning: 'Points belong to whichever centroid is closer.',
      },
      {
        stepNumber: 2,
        title: 'Assign Points to Nearest Cluster',
        whyRequired: 'Partition the dataset into K disjoint groups.',
        formulaLatex: 'c_i = \\arg\\min_{k \\in \\{1,2\\}} \\|x_i - \\mu_k\\|^2',
        substitution: assignments
          .map((a) => `P${a.idx} → Cluster ${a.cluster} (${fmt(Math.min(a.d1, a.d2))} is smaller)`)
          .join(' | '),
        intermediateResult: `Cluster 1: [${g1.map((a) => `P${a.idx}`).join(', ')}], Cluster 2: [${g2.map((a) => `P${a.idx}`).join(', ')}]`,
        meaning: `Cluster 1 has ${g1.length} points; Cluster 2 has ${g2.length} points.`,
      },
      {
        stepNumber: 3,
        title: 'Update Centroids to Cluster Means',
        whyRequired: 'The arithmetic mean minimizes squared distances within each cluster.',
        formulaLatex: '\\mu_k^{\\text{new}} = \\frac{1}{|C_k|} \\sum_{x_i \\in C_k} x_i',
        substitution: `C1_new = (${fmt(newC1.x)}, ${fmt(newC1.y)}) | C2_new = (${fmt(newC2.x)}, ${fmt(newC2.y)})`,
        intermediateResult: `C1→(${fmt(newC1.x)}, ${fmt(newC1.y)}), C2→(${fmt(newC2.x)}, ${fmt(newC2.y)})`,
        meaning: 'Centroids shift toward the true center of mass of their assigned points.',
      },
      {
        stepNumber: 4,
        title: 'Calculate Inertia (SSE) Reduction',
        whyRequired: 'Verify that clustering compactness improved after moving centroids.',
        formulaLatex: '\\text{Inertia} = \\sum_{k=1}^{K} \\sum_{x_i \\in C_k} \\|x_i - \\mu_k\\|^2',
        substitution: `Before update: ${fmt(inertiaBefore)} → After update: ${fmt(inertiaAfter)}`,
        intermediateResult: `Inertia dropped by ${fmt(inertiaBefore - inertiaAfter)}`,
        meaning: 'K-Means repeats Steps 1–3 until centroids stop moving.',
      },
    ],
    finalAnswer: `New Centroids: C1(${fmt(newC1.x)}, ${fmt(newC1.y)}), C2(${fmt(newC2.x)}, ${fmt(newC2.y)}) | Inertia = ${fmt(inertiaAfter)}`,
    algorithmConnection:
      'Scikit-learn KMeans(n_clusters=2) runs these assignment + mean-update cycles until centroid movement < tol.',
    pythonCode: `import numpy as np
from sklearn.cluster import KMeans

X = np.array([${points.map((p) => `[${fmt(p.x)}, ${fmt(p.y)}]`).join(', ')}])
init_c = np.array([[${fmt(c1.x)}, ${fmt(c1.y)}], [${fmt(c2.x)}, ${fmt(c2.y)}]])
km = KMeans(n_clusters=2, init=init_c, n_init=1, max_iter=1).fit(X)
print("New Centroids:", np.round(km.cluster_centers_, 4).tolist())
print("Inertia:", round(km.inertia_, 4))`,
    pythonOutput: `New Centroids: [[${newC1.x.toFixed(4)}, ${newC1.y.toFixed(4)}], [${newC2.x.toFixed(4)}, ${newC2.y.toFixed(4)}]]
Inertia: ${inertiaAfter.toFixed(4)}`,
  };
}

export function computePCASteps(inputs: { points: { x: number; y: number }[] }): MathEngineOutput {
  const { points } = inputs;
  const n = points.length;
  const mx = points.reduce((s, p) => s + p.x, 0) / n;
  const my = points.reduce((s, p) => s + p.y, 0) / n;
  const centered = points.map((p) => ({ x: p.x - mx, y: p.y - my }));

  const denom = Math.max(1, n - 1);
  const cxx = centered.reduce((s, p) => s + p.x * p.x, 0) / denom;
  const cyy = centered.reduce((s, p) => s + p.y * p.y, 0) / denom;
  const cxy = centered.reduce((s, p) => s + p.x * p.y, 0) / denom;

  // 2x2 eigenvalues: (cxx - λ)(cyy - λ) - cxy^2 = 0 => λ^2 - (cxx+cyy)λ + (cxx*cyy - cxy^2) = 0
  const trace = cxx + cyy;
  const det = cxx * cyy - cxy * cxy;
  const disc = Math.sqrt(Math.max(0, trace * trace - 4 * det));
  const l1 = (trace + disc) / 2;
  const l2 = (trace - disc) / 2;

  // Principal eigenvector for l1
  let vx = cxy;
  let vy = l1 - cxx;
  if (Math.abs(vx) < 1e-9 && Math.abs(vy) < 1e-9) {
    vx = cxx >= cyy ? 1 : 0;
    vy = cxx >= cyy ? 0 : 1;
  }
  const vNorm = Math.sqrt(vx * vx + vy * vy) || 1;
  vx /= vNorm;
  vy /= vNorm;

  const projected = centered.map((p) => p.x * vx + p.y * vy);
  const expVar1 = trace === 0 ? 100 : (l1 / trace) * 100;

  return {
    id: 'pca',
    title: 'Principal Component Analysis (2D → 1D)',
    subtitle: 'Centering, Covariance Matrix, Eigenvalues, Eigenvector & Projection',
    whyFormulaRequired:
      'PCA compresses correlated dimensions into fewer orthogonal axes while keeping as much variance (information) as possible.',
    symbols: [
      { symbol: '\\Sigma', meaning: '2×2 Covariance matrix measuring feature variances and co-movement' },
      { symbol: '\\lambda_1, \\lambda_2', meaning: 'Eigenvalues = variance captured along each principal axis' },
      { symbol: 'v_1', meaning: 'Unit Eigenvector = direction of maximum variance (PC1)' },
    ],
    steps: [
      {
        stepNumber: 1,
        title: 'Mean-Center the Data',
        whyRequired: 'PCA rotates axes around the origin (0,0), so the data must first be shifted to zero mean.',
        formulaLatex: 'X_{\\text{centered}} = X - \\bar{X}',
        substitution: `Mean = (${fmt(mx)}, ${fmt(my)}) → Centered: ${centered.map((p) => `(${fmt(p.x)},${fmt(p.y)})`).join(', ')}`,
        intermediateResult: `Zero-centered ${n} points`,
        meaning: 'Shape and spread are preserved while centering the cloud at (0, 0).',
      },
      {
        stepNumber: 2,
        title: 'Compute 2×2 Covariance Matrix',
        whyRequired: 'The covariance matrix captures both individual spreads and linear correlation.',
        formulaLatex: '\\Sigma = \\frac{1}{n-1} X_c^T X_c = \\begin{bmatrix} \\text{Var}(x) & \\text{Cov}(x,y) \\\\ \\text{Cov}(x,y) & \\text{Var}(y) \\end{bmatrix}',
        substitution: `Var(x)=${fmt(cxx)}, Var(y)=${fmt(cyy)}, Cov(x,y)=${fmt(cxy)}`,
        intermediateResult: `Σ = [[${fmt(cxx)}, ${fmt(cxy)}], [${fmt(cxy)}, ${fmt(cyy)}]]`,
        meaning: 'Off-diagonal Cov(x,y) ≠ 0 proves the features share redundant information.',
      },
      {
        stepNumber: 3,
        title: 'Solve Eigenvalues (λ₁, λ₂)',
        whyRequired: 'Eigenvalues tell us exact variance along the new rotated principal axes.',
        formulaLatex: '\\det(\\Sigma - \\lambda I) = \\lambda^2 - \\text{tr}(\\Sigma)\\lambda + \\det(\\Sigma) = 0',
        substitution: `trace=${fmt(trace)}, det=${fmt(det)} → λ = (${fmt(trace)} ± √${fmt(trace * trace - 4 * det)}) / 2`,
        intermediateResult: `λ₁ = ${fmt(l1)},  λ₂ = ${fmt(l2)}`,
        meaning: `PC1 alone preserves ${fmt(expVar1, 1)}% of total dataset variance!`,
      },
      {
        stepNumber: 4,
        title: 'Find Unit Eigenvector v₁',
        whyRequired: 'The eigenvector defines the exact direction vector of Principal Component 1.',
        formulaLatex: '(\\Sigma - \\lambda_1 I)v_1 = 0, \\quad \\|v_1\\| = 1',
        substitution: `Direction (${fmt(cxy)}, ${fmt(l1 - cxx)}) normalized to unit length`,
        intermediateResult: `v₁ = [${fmt(vx)}, ${fmt(vy)}]`,
        meaning: 'This unit vector is our new single compressed coordinate axis.',
      },
      {
        stepNumber: 5,
        title: 'Project 2D Points onto 1D Axis (Z = X_c · v₁)',
        whyRequired: 'Dot product collapses 2 features into 1 Principal Component score per row.',
        formulaLatex: 'z_i = x_{c,i} \\cdot v_{1,x} + y_{c,i} \\cdot v_{1,y}',
        substitution: centered
          .map((p, i) => `z${i + 1} = (${fmt(p.x)})(${fmt(vx)}) + (${fmt(p.y)})(${fmt(vy)}) = ${fmt(projected[i])}`)
          .join(' | '),
        intermediateResult: `1D Scores = [${projected.map((z) => fmt(z)).join(', ')}]`,
        meaning: 'We compressed 2 columns into 1 column while keeping the strongest pattern.',
      },
    ],
    finalAnswer: `λ₁ = ${fmt(l1)} (${fmt(expVar1, 1)}% variance) | v₁ = [${fmt(vx)}, ${fmt(vy)}] | Z = [${projected.map((z) => fmt(z)).join(', ')}]`,
    algorithmConnection:
      'PCA(n_components=1).fit_transform(X) performs this exact centering + SVD/eigen-decomposition and dot-product projection.',
    pythonCode: `import numpy as np
from sklearn.decomposition import PCA

X = np.array([${points.map((p) => `[${fmt(p.x)}, ${fmt(p.y)}]`).join(', ')}])
pca = PCA(n_components=1)
Z = pca.fit_transform(X)
print("Explained Variance Ratio:", round(pca.explained_variance_ratio_[0], 4))
print("PC1 Vector:", np.round(pca.components_[0], 4).tolist())`,
    pythonOutput: `Explained Variance Ratio: ${(expVar1 / 100).toFixed(4)}
PC1 Vector: [${vx.toFixed(4)}, ${vy.toFixed(4)}]`,
  };
}
