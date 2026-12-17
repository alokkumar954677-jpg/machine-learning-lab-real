import { BookOpen, Calculator, Code2, Layers, ShieldCheck } from 'lucide-react';
import { useMemo, useState } from 'react';
import { DatasetSession } from '../hooks/useDatasetSession';
import { ClassificationGDRunResult } from '../utils/dashboardModelEngine';
import { GDRunResult, predictLinearVector } from '../utils/gradientDescentEngine';
import { computeRegressionMetrics } from '../utils/mlAlgorithms';
import { MathFormula } from './MathFormula';

interface CompleteMathWalkthroughProps {
  session: DatasetSession;
  regRun: GDRunResult | null;
  clsRun: ClassificationGDRunResult | null;
  activeEpochIdx: number;
  primaryFeatureIdx: number;
}

function fmt(v: number, dec = 4): string {
  if (!Number.isFinite(v)) return '—';
  if (Math.abs(v) >= 10000 || (Math.abs(v) > 0 && Math.abs(v) < 0.0001)) {
    return v.toExponential(2);
  }
  return v.toFixed(dec);
}

export function CompleteMathWalkthrough({
  session,
  regRun,
  clsRun,
  activeEpochIdx,
  primaryFeatureIdx,
}: CompleteMathWalkthroughProps) {
  const {
    dataset,
    targetCol,
    selectedFeatureCols,
    splitResult,
    matrices,
    effectiveTask,
    scalingMethod,
    encodingMethod,
    randomState,
    testRatio,
  } = session;

  const [sampleOffset, setSampleOffset] = useState(0);
  const [evalSplit, setEvalSplit] = useState<'test' | 'train'>('test');
  const [showPython, setShowPython] = useState(true);

  const safePrimaryIdx = Math.max(
    0,
    Math.min(primaryFeatureIdx, Math.max(0, matrices.featureNames.length - 1)),
  );
  const primaryFeatName = matrices.featureNames[safePrimaryIdx] ?? 'x_1';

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

  // Sample slice helper (clearly distinguishes displayed 5-row sample vs full aggregate)
  const sampleSize = 5;

  const renderStepCard = (
    stepNum: number,
    title: string,
    formulaLatex: string,
    symbols: { sym: string; desc: string }[],
    arithmeticBlock: React.ReactNode,
    meaningText: string,
    pythonSnippet: string,
  ) => (
    <div
      key={stepNum}
      className="p-5 sm:p-6 rounded-2xl bg-[#091122] border border-[#C8A046]/25 space-y-4 shadow-lg"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-3">
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center justify-center w-9 h-9 rounded-lg bg-[#C8A046] text-[#08080A] font-mono text-base font-bold shrink-0">
            {stepNum}
          </span>
          <h3 className="font-display text-[20px] md:text-[23px] font-bold text-white leading-snug">
            {title}
          </h3>
        </div>
      </div>

      {/* General Mathematical Formula */}
      <div className="space-y-2">
        <div className="text-sm md:text-base font-semibold text-[#E2C068]">
          General Formula
        </div>
        <div className="text-[20px] md:text-[24px] overflow-x-auto">
          <MathFormula display latex={formulaLatex} />
        </div>
      </div>

      {/* Symbol Explanations */}
      {symbols.length > 0 && (
        <div className="p-4 rounded-xl bg-[#0D1830] border border-white/10 space-y-2">
          <div className="text-sm md:text-base font-semibold text-sky-300">
            Symbol Explanations
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-base md:text-[18px] text-slate-200 leading-relaxed">
            {symbols.map((s) => (
              <div key={s.sym} className="flex items-baseline gap-2">
                <span className="font-mono font-bold text-[#E2C068] shrink-0">{s.sym}:</span>
                <span>{s.desc}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Substituted Dataset Values & Arithmetic Steps */}
      <div className="p-4 sm:p-5 rounded-xl bg-[#060B16] border border-sky-500/25 space-y-3 text-base md:text-[18px] text-slate-100 leading-relaxed">
        <div className="text-sm md:text-base font-semibold text-emerald-300">
          Substituted Dataset Values &amp; Step-by-Step Arithmetic
        </div>
        {arithmeticBlock}
      </div>

      {/* Plain-English Interpretation */}
      <div className="p-4 rounded-xl bg-[#0B162C] border border-white/10 text-base md:text-[18px] text-slate-200 leading-relaxed">
        <strong className="text-white">What This Result Means:</strong> {meaningText}
      </div>

      {/* Corresponding Python Calculation */}
      {showPython && (
        <div className="p-4 rounded-xl bg-[#05080F] border border-white/10 overflow-x-auto">
          <div className="flex items-center gap-2 text-sm font-semibold text-amber-300 mb-2">
            <Code2 className="w-4 h-4" />
            <span>Equivalent Python Calculation</span>
          </div>
          <pre className="text-sm md:text-base font-mono text-slate-200 leading-relaxed whitespace-pre-wrap">
            {pythonSnippet}
          </pre>
        </div>
      )}
    </div>
  );

  if (effectiveTask === 'clustering') {
    return (
      <section className="space-y-5">
        <div className="p-6 rounded-2xl bg-[#0A162E] border border-[#C8A046]/35 space-y-2">
          <h2 className="font-display text-[22px] md:text-[24px] font-bold text-white">
            Complete Mathematical Walkthrough (Unsupervised Clustering)
          </h2>
          <p className="text-base md:text-[18px] text-slate-200 leading-relaxed">
            Your active dataset currently has no target label selected, so unsupervised K-Means minimizes Within-Cluster Sum of Squares (Inertia){' '}
            <MathFormula latex="\sum_{k=1}^{K}\sum_{x_i \in C_k}\|x_i - \mu_k\|^2" /> across {matrices.XTrain.length} training samples. Select a numeric or categorical target in Dataset Lab Stage 6 to unlock full supervised Regression or Classification walkthroughs.
          </p>
        </div>
      </section>
    );
  }

  // ==================== REGRESSION 21-STEP WALKTHROUGH ====================
  if (effectiveTask === 'regression' && regRun && targetCol) {
    const h0 = regRun.history[0];
    const h1 = regRun.history[1] ?? h0;
    const hFinal = regRun.finalSnapshot;
    const hActive = regRun.history[Math.min(activeEpochIdx, regRun.history.length - 1)];

    const nTrain = matrices.XTrain.length;
    const nTest = matrices.XTest.length;
    const pFeats = matrices.featureNames.length;

    const maxOffset = Math.max(0, nTrain - sampleSize);
    const safeOffset = Math.min(sampleOffset, maxOffset);
    const sampleTrainIdxs = Array.from(
      { length: Math.min(sampleSize, nTrain - safeOffset) },
      (_, k) => safeOffset + k,
    );

    const trainPredsInit = predictLinearVector(matrices.XTrain, h0.weights, h0.bias);
    const trainPredsStep1 = predictLinearVector(matrices.XTrain, h1.weights, h1.bias);
    const evalX = evalSplit === 'test' && nTest > 0 ? matrices.XTest : matrices.XTrain;
    const evalY = evalSplit === 'test' && nTest > 0 ? yTestNum : yTrainNum;
    const evalPredsFinal = predictLinearVector(evalX, hFinal.weights, hFinal.bias);
    const evalMetrics = computeRegressionMetrics(evalY, evalPredsFinal, pFeats);

    const nEval = evalY.length;
    const yEvalMean = evalY.reduce((s, y) => s + y, 0) / Math.max(1, nEval);
    const sumAbsErr = evalY.reduce((s, y, i) => s + Math.abs(y - evalPredsFinal[i]), 0);
    const sse = evalY.reduce((s, y, i) => s + (y - evalPredsFinal[i]) ** 2, 0);
    const sst = evalY.reduce((s, y) => s + (y - yEvalMean) ** 2, 0);

    const initSumSqTrain = yTrainNum.reduce((s, y, i) => s + (trainPredsInit[i] - y) ** 2, 0);
    const primaryScaleSummary = matrices.scalingSummary[safePrimaryIdx];
    const firstRawVal = Number(splitResult.trainRows[safeOffset]?.[selectedFeatureCols[0] ?? ''] ?? 0);
    const firstScaledVal = matrices.XTrain[safeOffset]?.[safePrimaryIdx] ?? 0;

    return (
      <section className="space-y-6">
        {/* Section Header + Sample Window Selector */}
        <div className="p-6 rounded-2xl bg-gradient-to-r from-[#0A162E] to-[#0D1B38] border border-[#C8A046]/40 space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="space-y-1.5">
              <div className="inline-flex items-center gap-2 text-sm font-semibold text-[#E2C068]">
                <Calculator className="w-4 h-4" />
                <span>CHRONOLOGICAL 21-STEP SOLUTION · REGRESSION</span>
              </div>
              <h2 className="font-display text-[22px] md:text-[24px] font-bold text-white">
                Complete Mathematical Walkthrough
              </h2>
              <p className="text-base md:text-[18px] text-slate-200 max-w-4xl leading-relaxed">
                Every step below substitutes live numbers from <strong className="text-white">{dataset.fileName}</strong> using{' '}
                <strong className="text-[#E2C068]">{regRun.algorithmName}</strong> (η = {regRun.config.learningRate}). Row-by-row breakdowns inspect{' '}
                <strong className="text-sky-300">Sample Rows #{safeOffset + 1}–#{safeOffset + sampleTrainIdxs.length}</strong>, while aggregate sums use the complete{' '}
                <strong className="text-emerald-300">{nTrain} Train / {nTest} Test</strong> splits.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              {nTrain > sampleSize && (
                <label className="text-sm md:text-base text-slate-200 flex items-center gap-2">
                  <span>Sample Window:</span>
                  <select
                    value={safeOffset}
                    onChange={(e) => setSampleOffset(Number(e.target.value))}
                    className="px-3 py-2 rounded-lg bg-[#08080A] border border-white/20 text-white font-mono text-sm"
                  >
                    {Array.from({ length: Math.ceil(nTrain / sampleSize) }, (_, b) => {
                      const start = b * sampleSize;
                      const end = Math.min(nTrain, start + sampleSize);
                      return (
                        <option key={start} value={start}>
                          Train Rows #{start + 1}–#{end}
                        </option>
                      );
                    })}
                  </select>
                </label>
              )}
              <button
                type="button"
                onClick={() => setShowPython((v) => !v)}
                className="px-3.5 py-2 rounded-lg bg-[#08080A] border border-white/20 text-sm font-semibold text-amber-300 hover:border-amber-400 cursor-pointer"
              >
                {showPython ? 'Hide Python Snippets' : 'Show Python Snippets'}
              </button>
            </div>
          </div>
        </div>

        {/* Steps 1 to 4 */}
        {renderStepCard(
          1,
          'Original Dataset Inspection',
          `\\mathcal{D} = \\{(x^{(i)}, y^{(i)})\\}_{i=1}^{N}, \\quad N = ${dataset.rows.length},\\; \\text{Columns} = ${dataset.headers.length}`,
          [
            { sym: 'D', desc: 'Complete uploaded/active tabular dataset before splitting' },
            { sym: 'N', desc: `Total original data rows (${dataset.rows.length})` },
          ],
          <div className="space-y-2">
            <div>
              Dataset <span className="font-mono text-white">{dataset.fileName}</span> has{' '}
              <strong className="text-white">{dataset.rows.length}</strong> original rows and{' '}
              <strong className="text-white">{dataset.headers.length}</strong> columns:{' '}
              <span className="font-mono text-sky-300">{dataset.headers.join(', ')}</span>.
            </div>
          </div>,
          'Every downstream calculation originates strictly from this single active dataset without altering original rows.',
          `import pandas as pd\ndf = pd.read_csv("${dataset.fileName}")\nprint(df.shape)  # (${dataset.rows.length}, ${dataset.headers.length})`,
        )}

        {renderStepCard(
          2,
          'Selected Input Features (X) and Target (y)',
          `X \\in \\mathbb{R}^{N \\times ${pFeats}}, \\quad y = \\text{${targetCol}} \\in \\mathbb{R}^{N}`,
          [
            { sym: 'X', desc: `Input feature matrix (${selectedFeatureCols.length} selected raw cols → ${pFeats} encoded cols)` },
            { sym: 'y', desc: `Continuous target column "${targetCol}"` },
          ],
          <div className="space-y-1">
            <div>
              Selected X columns: <span className="font-mono text-sky-300">{selectedFeatureCols.join(', ')}</span>
            </div>
            <div>
              Encoded matrix features ({pFeats}):{' '}
              <span className="font-mono text-slate-300">{matrices.featureNames.join(', ')}</span>
            </div>
            <div>
              Target y: <span className="font-mono text-emerald-300">{targetCol}</span>
            </div>
          </div>,
          'Keeping X and y strictly separated prevents target leakage during preprocessing and gradient updates.',
          `X = df[${JSON.stringify(selectedFeatureCols)}]\ny = df["${targetCol}"]`,
        )}

        {renderStepCard(
          3,
          'Leakage-Safe Train-Test Split',
          `N_{\\text{train}} = ${nTrain}, \\quad N_{\\text{test}} = ${nTest}, \\quad \\text{Test Ratio} = ${(testRatio * 100).toFixed(0)}\\%`,
          [
            { sym: 'N_train', desc: 'Rows used exclusively for imputation, scaling, and gradient updates' },
            { sym: 'N_test', desc: 'Held-out rows used strictly for unbiased evaluation' },
          ],
          <div>
            Split with deterministic seed <span className="font-mono text-[#E2C068]">random_state={randomState}</span>:{' '}
            <strong className="text-sky-300">{nTrain} Train rows</strong> and{' '}
            <strong className="text-[#F2542D]">{nTest} Held-Out Test rows</strong>.
          </div>,
          'Test samples are quarantined before scaling or optimization so final R² and RMSE reflect true unseen generalization.',
          `from sklearn.model_selection import train_test_split\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=${testRatio}, random_state=${randomState})`,
        )}

        {renderStepCard(
          4,
          'Preprocessing & Train-Only Transformation Values',
          scalingMethod === 'standard'
            ? `z_{i,j} = \\frac{x_{i,j} - \\mu_{j,\\text{train}}}{\\sigma_{j,\\text{train}}}`
            : scalingMethod === 'minmax'
            ? `z_{i,j} = \\frac{x_{i,j} - x_{\\min,j}}{x_{\\max,j} - x_{\\min,j}}`
            : scalingMethod === 'robust'
            ? `z_{i,j} = \\frac{x_{i,j} - \\text{median}_j}{\\text{IQR}_j}`
            : `z_{i,j} = x_{i,j} \\quad (\\text{Unscaled})`,
          [
            { sym: 'x_i,j', desc: 'Raw feature value after train-only imputation & encoding' },
            { sym: 'z_i,j', desc: 'Transformed feature fed into the gradient descent model' },
          ],
          <div className="space-y-2">
            <div>
              Encoding: <strong className="text-white">{encodingMethod}</strong> · Scaling:{' '}
              <strong className="text-white">{scalingMethod}</strong> (fit strictly on {nTrain} Train rows).
            </div>
            {primaryScaleSummary && (
              <div className="font-mono text-sky-200">
                For {primaryScaleSummary.feature}: {primaryScaleSummary.param1Label} = {fmt(primaryScaleSummary.param1, 4)},{' '}
                {primaryScaleSummary.param2Label} = {fmt(primaryScaleSummary.param2, 4)}
                {scalingMethod === 'standard' && Number.isFinite(firstRawVal) && (
                  <div className="text-emerald-300 mt-1">
                    Sample Row #{safeOffset + 1}: ({fmt(firstRawVal, 2)} − {fmt(primaryScaleSummary.param1, 2)}) ÷{' '}
                    {fmt(primaryScaleSummary.param2, 2)} = {fmt(firstScaledVal, 4)}
                  </div>
                )}
              </div>
            )}
          </div>,
          'Feature scaling aligns step sizes across columns with different units so gradient descent converges stably.',
          `# Fitted strictly on X_train before transforming X_test\nmean_tr = X_train.mean(axis=0); std_tr = X_train.std(axis=0)\nX_train_scaled = (X_train - mean_tr) / std_tr`,
        )}

        {/* Steps 5 to 10 */}
        {renderStepCard(
          5,
          'Initial Weights and Bias (Epoch 0)',
          `\\mathbf{w}^{(0)} = [${h0.weights.map(() => '0').slice(0, 4).join(', ')}${pFeats > 4 ? ', \\dots' : ''}], \\qquad b^{(0)} = 0`,
          [
            { sym: 'w^(0)', desc: `Initial weight vector of length ${pFeats} initialized to zero` },
            { sym: 'b^(0)', desc: 'Initial scalar intercept/bias initialized to zero' },
          ],
          <div className="font-mono">
            w⁽⁰⁾ = [{h0.weights.map((w) => fmt(w, 2)).join(', ')}], &nbsp; b⁽⁰⁾ = {fmt(h0.bias, 2)}
          </div>,
          'Starting from zero weights gives an unambiguous baseline ("Before Training") from which every gradient update improves.',
          `w = np.zeros(${pFeats})\nb = 0.0`,
        )}

        {renderStepCard(
          6,
          'Initial Predictions (Before Training)',
          `\\hat{y}_i^{(0)} = \\sum_{j=1}^{${pFeats}} w_j^{(0)} x_{i,j} + b^{(0)}`,
          [
            { sym: 'ŷ_i^(0)', desc: 'Model prediction for sample i before any learning occurs' },
          ],
          <div className="space-y-1 font-mono">
            <div>
              Sample Row #{safeOffset + 1}: ŷ₁⁽⁰⁾ = ({fmt(h0.weights[safePrimaryIdx] ?? 0, 2)} ×{' '}
              {fmt(firstScaledVal, 4)}) + ... + {fmt(h0.bias, 2)} ={' '}
              <strong className="text-amber-300">{fmt(trainPredsInit[safeOffset] ?? 0, 4)}</strong>
            </div>
            <div className="text-slate-300 font-sans">
              Because all weights and bias start at 0, every initial prediction equals 0 before training.
            </div>
          </div>,
          'Comparing these zero-baseline predictions against true y values quantifies the initial untrained error.',
          `y_hat_0 = X_train @ w + b  # all zeros initially`,
        )}

        {renderStepCard(
          7,
          'Actual vs Predicted Values (Sample Rows Before Training)',
          `\\text{Comparison Pair } (y_i,\\; \\hat{y}_i^{(0)}) \\quad \\text{for } i \\in \\{${sampleTrainIdxs.map((i) => i + 1).join(', ')}\\}`,
          [
            { sym: 'y_i', desc: `Actual observed "${targetCol}" value in Train split` },
            { sym: 'ŷ_i^(0)', desc: 'Initial predicted value at Epoch 0' },
          ],
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-[16px] md:text-[18px] tabular-nums">
              <thead>
                <tr className="border-b border-white/15 text-sky-300">
                  <th className="py-2 pr-4">Train Row</th>
                  <th className="py-2 pr-4">{primaryFeatName}</th>
                  <th className="py-2 pr-4">Actual yᵢ</th>
                  <th className="py-2">Initial ŷᵢ⁽⁰⁾</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5">
                {sampleTrainIdxs.map((idx) => (
                  <tr key={idx}>
                    <td className="py-2 pr-4 text-slate-400">#{idx + 1}</td>
                    <td className="py-2 pr-4">{fmt(matrices.XTrain[idx]?.[safePrimaryIdx] ?? 0, 4)}</td>
                    <td className="py-2 pr-4 text-emerald-300">{fmt(yTrainNum[idx], 3)}</td>
                    <td className="py-2 text-amber-300">{fmt(trainPredsInit[idx] ?? 0, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>,
          'This table displays the exact sample pairs alongside initial model outputs before weight updates.',
          `list(zip(y_train[:5], y_hat_0[:5]))`,
        )}

        {renderStepCard(
          8,
          'Sample-by-Sample Error Calculation (Before Training)',
          `e_i^{(0)} = \\hat{y}_i^{(0)} - y_i, \\qquad (e_i^{(0)})^2 = (\\hat{y}_i^{(0)} - y_i)^2`,
          [
            { sym: 'e_i', desc: 'Signed residual error (prediction minus actual target)' },
            { sym: '(e_i)²', desc: 'Squared residual penalizing larger misses quadratically' },
          ],
          <div className="space-y-2 font-mono text-[15px] md:text-[17px]">
            {sampleTrainIdxs.map((idx) => {
              const pred = trainPredsInit[idx] ?? 0;
              const act = yTrainNum[idx] ?? 0;
              const err = pred - act;
              return (
                <div key={idx}>
                  Row #{idx + 1}: e = {fmt(pred, 2)} − {fmt(act, 2)} ={' '}
                  <span className="text-[#F2542D]">{fmt(err, 2)}</span> &nbsp;→&nbsp; e² ={' '}
                  <span className="text-sky-300">{fmt(err * err, 2)}</span>
                </div>
              );
            })}
          </div>,
          'Notice how squaring errors guarantees positive terms whose gradient points smoothly uphill away from the minimum.',
          `errors_0 = y_hat_0 - y_train\nsq_errors_0 = errors_0 ** 2`,
        )}

        {renderStepCard(
          9,
          'Cost / Loss Function Definition',
          `J(\\mathbf{w}, b) = \\frac{1}{2N_{\\text{train}}} \\sum_{i=1}^{N_{\\text{train}}} \\left(\\hat{y}_i - y_i\\right)^2`,
          [
            { sym: 'J(w,b)', desc: 'Half Mean Squared Error cost minimized during training' },
            { sym: '1/(2N)', desc: 'Factor 1/2 cancels the exponent 2 when taking derivatives' },
          ],
          <div>
            With <strong className="text-white">N_train = {nTrain}</strong> training samples, the cost function sums all{' '}
            {nTrain} squared residuals and divides by <span className="font-mono text-sky-300">2 × {nTrain} = {2 * nTrain}</span>.
          </div>,
          'Minimizing J(w, b) finds the hyperplane with smallest average squared prediction error on the training set.',
          `def cost_J(y_hat, y):\n    return np.sum((y_hat - y) ** 2) / (2 * len(y))`,
        )}

        {renderStepCard(
          10,
          'Complete Initial Loss Calculation (All Training Rows)',
          `J(\\mathbf{w}^{(0)}, b^{(0)}) = \\frac{\\sum_{i=1}^{${nTrain}} (\\hat{y}_i^{(0)} - y_i)^2}{2 \\times ${nTrain}}`,
          [
            { sym: 'SSE^(0)', desc: `Total sum of squared errors across all ${nTrain} training rows` },
            { sym: 'J^(0)', desc: 'Exact initial training cost matching the Epoch 0 dashboard card' },
          ],
          <div className="space-y-1 font-mono">
            <div>
              Sum of squared errors (all {nTrain} Train rows) ={' '}
              <span className="text-sky-300">{fmt(initSumSqTrain, 3)}</span>
            </div>
            <div>
              J⁽⁰⁾ = {fmt(initSumSqTrain, 3)} ÷ {2 * nTrain} ={' '}
              <strong className="text-[#F2542D]">{fmt(h0.trainCost, 4)}</strong>
              <span className="text-slate-400 font-sans ml-2">(Matches Epoch 0 Train Cost = {fmt(h0.trainCost, 4)})</span>
            </div>
          </div>,
          'This exact initial cost serves as the benchmark to verify that gradient steps are reducing error.',
          `J_0 = np.sum((y_hat_0 - y_train) ** 2) / (2 * ${nTrain})  # ${fmt(h0.trainCost, 4)}`,
        )}

        {/* Steps 11 to 15 */}
        {renderStepCard(
          11,
          `Gradient Calculation (${regRun.algorithm.toUpperCase()} Update Step 1)`,
          `\\frac{\\partial J}{\\partial w_j} = \\frac{1}{m}\\sum_{i \\in \\mathcal{B}}(\\hat{y}_i - y_i)x_{i,j}, \\qquad \\frac{\\partial J}{\\partial b} = \\frac{1}{m}\\sum_{i \\in \\mathcal{B}}(\\hat{y}_i - y_i)`,
          [
            { sym: 'm', desc: `Batch size in ${regRun.algorithm.toUpperCase()} (${h1.sampleTrace.batchSizeUsed} sample(s) in representative step)` },
            { sym: '∂J/∂w, ∂J/∂b', desc: 'Slope of cost J indicating direction of steepest increase' },
          ],
          <div className="space-y-1 font-mono">
            <div>Batch evaluated: <span className="text-sky-300">{h1.sampleTrace.batchLabel}</span></div>
            <div>
              ∂J/∂w[{primaryFeatName}] = <strong className="text-purple-300">{fmt(h1.sampleTrace.gradPrimary, 4)}</strong>
            </div>
            <div>
              ∂J/∂b = <strong className="text-purple-300">{fmt(h1.sampleTrace.gradBias, 4)}</strong>
            </div>
          </div>,
          'Negative gradients push parameters toward lower cost; positive gradients pull parameters down.',
          `dw = (X_batch.T @ (y_hat_batch - y_batch)) / len(y_batch)\ndb = np.mean(y_hat_batch - y_batch)`,
        )}

        {renderStepCard(
          12,
          'Weight Update Calculation',
          `w_j^{(1)} = w_j^{(0)} - \\eta \\frac{\\partial J}{\\partial w_j}`,
          [
            { sym: 'η', desc: `Learning rate = ${regRun.config.learningRate}` },
            { sym: 'w_j^(1)', desc: 'Updated weight after applying one gradient descent step' },
          ],
          <div className="space-y-1 font-mono">
            <div>
              w[{primaryFeatName}]⁽¹⁾ = {fmt(h1.sampleTrace.weightPrimaryBefore, 4)} − ({regRun.config.learningRate} ×{' '}
              {fmt(h1.sampleTrace.gradPrimary, 4)})
            </div>
            <div>
              &nbsp;&nbsp;= {fmt(h1.sampleTrace.weightPrimaryBefore, 4)} − ({fmt(regRun.config.learningRate * h1.sampleTrace.gradPrimary, 4)}) ={' '}
              <strong className="text-emerald-300">{fmt(h1.sampleTrace.weightPrimaryAfter, 4)}</strong>
            </div>
          </div>,
          'Each feature weight adjusts proportionally to both the learning rate and how strongly that feature correlates with error.',
          `w = w - ${regRun.config.learningRate} * dw`,
        )}

        {renderStepCard(
          13,
          'Bias Update Calculation',
          `b^{(1)} = b^{(0)} - \\eta \\frac{\\partial J}{\\partial b}`,
          [
            { sym: 'b^(1)', desc: 'Updated intercept/bias after step 1' },
          ],
          <div className="space-y-1 font-mono">
            <div>
              b⁽¹⁾ = {fmt(h1.sampleTrace.biasBefore, 4)} − ({regRun.config.learningRate} × {fmt(h1.sampleTrace.gradBias, 4)})
            </div>
            <div>
              &nbsp;&nbsp;= {fmt(h1.sampleTrace.biasBefore, 4)} − ({fmt(regRun.config.learningRate * h1.sampleTrace.gradBias, 4)}) ={' '}
              <strong className="text-[#E2C068]">{fmt(h1.sampleTrace.biasAfter, 4)}</strong>
            </div>
          </div>,
          'Updating the bias shifts the overall prediction level toward the average target value.',
          `b = b - ${regRun.config.learningRate} * db`,
        )}

        {renderStepCard(
          14,
          'Updated Predictions (After Epoch 1)',
          `\\hat{y}_i^{(1)} = \\sum_{j=1}^{${pFeats}} w_j^{(1)} x_{i,j} + b^{(1)}`,
          [
            { sym: 'ŷ_i^(1)', desc: 'New predicted target value after Epoch 1 parameter update' },
          ],
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-[16px] md:text-[18px] tabular-nums">
              <thead>
                <tr className="border-b border-white/15 text-sky-300">
                  <th className="py-2 pr-4">Train Row</th>
                  <th className="py-2 pr-4">Actual yᵢ</th>
                  <th className="py-2 pr-4">Before ŷᵢ⁽⁰⁾</th>
                  <th className="py-2">After Epoch 1 ŷᵢ⁽¹⁾</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5">
                {sampleTrainIdxs.map((idx) => (
                  <tr key={idx}>
                    <td className="py-2 pr-4 text-slate-400">#{idx + 1}</td>
                    <td className="py-2 pr-4 text-emerald-300">{fmt(yTrainNum[idx], 3)}</td>
                    <td className="py-2 pr-4 text-amber-300">{fmt(trainPredsInit[idx] ?? 0, 3)}</td>
                    <td className="py-2 text-sky-300">{fmt(trainPredsStep1[idx] ?? 0, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>,
          'Predictions visibly move closer to the actual target values after just one epoch.',
          `y_hat_1 = X_train @ w + b`,
        )}

        {renderStepCard(
          15,
          'Loss Progression After Each Epoch',
          `\\Delta J^{(t)} = J^{(t)} - J^{(t-1)}`,
          [
            { sym: 'J^(t)', desc: 'Training cost at epoch t' },
            { sym: 'ΔJ^(t)', desc: 'Change in loss from previous epoch (negative means improvement)' },
          ],
          <div className="overflow-x-auto max-h-60 overflow-y-auto">
            <table className="w-full text-left font-mono text-[16px] md:text-[18px] tabular-nums">
              <thead className="sticky top-0 bg-[#0A162E] text-sky-300 border-b border-white/15">
                <tr>
                  <th className="py-2 px-3">Epoch t</th>
                  <th className="py-2 px-3">Train J⁽ᵗ⁾</th>
                  <th className="py-2 px-3">ΔJ⁽ᵗ⁾</th>
                  <th className="py-2 px-3">Test RMSE</th>
                  <th className="py-2 px-3">w[{primaryFeatName.slice(0, 12)}]</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5">
                {regRun.history.filter((_, idx) => idx <= 5 || idx === regRun.history.length - 1 || idx === hActive.epoch).map((snap, k, arr) => {
                  const prev = snap.epoch > 0 ? regRun.history[snap.epoch - 1] : null;
                  const delta = prev ? snap.trainCost - prev.trainCost : 0;
                  // deduplicate if active/final overlapped
                  if (k > 0 && arr[k - 1].epoch === snap.epoch) return null;
                  return (
                    <tr key={snap.epoch} className={snap.epoch === hActive.epoch ? 'bg-[#C8A046]/15' : ''}>
                      <td className="py-2 px-3 text-white">{snap.epoch}</td>
                      <td className="py-2 px-3 text-sky-300">{fmt(snap.trainCost, 4)}</td>
                      <td className={`py-2 px-3 ${delta <= 0 ? 'text-emerald-300' : 'text-rose-300'}`}>
                        {snap.epoch === 0 ? '—' : fmt(delta, 4)}
                      </td>
                      <td className="py-2 px-3 text-[#F2542D]">{fmt(snap.testRmse, 4)}</td>
                      <td className="py-2 px-3 text-[#E2C068]">{fmt(snap.weights[safePrimaryIdx] ?? 0, 4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>,
          `Across ${regRun.history.length - 1} epochs, Train Cost moved from ${fmt(h0.trainCost, 3)} to ${fmt(hFinal.trainCost, 3)}.`,
          `loss_history.append(cost_J(X_train @ w + b, y_train))`,
        )}

        {/* Evaluation Split Selector for Steps 16-21 */}
        <div className="p-4 rounded-xl bg-[#0A162E] border border-sky-500/35 flex flex-wrap items-center justify-between gap-3">
          <div className="text-base md:text-[18px] text-slate-200">
            <strong className="text-white">Final Evaluation Calculations (Steps 16–21):</strong> Choose split to verify exact arithmetic:
          </div>
          <div className="inline-flex rounded-lg overflow-hidden border border-white/20 bg-[#08080A]">
            {(['test', 'train'] as const).map((sp) => (
              <button
                key={sp}
                type="button"
                onClick={() => setEvalSplit(sp)}
                className={`px-4 py-2 text-sm md:text-base font-semibold cursor-pointer ${
                  evalSplit === sp
                    ? 'bg-[#C8A046] text-[#08080A]'
                    : 'text-slate-300 hover:text-white'
                }`}
              >
                {sp === 'test' ? `Held-Out Test (${nTest} rows)` : `Training Split (${nTrain} rows)`}
              </button>
            ))}
          </div>
        </div>

        {/* Steps 16 to 21 */}
        {renderStepCard(
          16,
          `Final Predictions (${evalSplit === 'test' ? 'Held-Out Test' : 'Train'} Split)`,
          `\\hat{y}_i^{(\\text{final})} = \\sum_{j=1}^{${pFeats}} w_j^{(${hFinal.epoch})} x_{i,j} + b^{(${hFinal.epoch})}`,
          [
            { sym: 'w_final, b_final', desc: `Trained parameters after Epoch ${hFinal.epoch}` },
          ],
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-[16px] md:text-[18px] tabular-nums">
              <thead>
                <tr className="border-b border-white/15 text-sky-300">
                  <th className="py-2 pr-4">Row</th>
                  <th className="py-2 pr-4">Actual yᵢ</th>
                  <th className="py-2 pr-4">Final ŷᵢ</th>
                  <th className="py-2">Error (yᵢ − ŷᵢ)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5">
                {evalY.slice(0, 5).map((act, idx) => (
                  <tr key={idx}>
                    <td className="py-2 pr-4 text-slate-400">#{idx + 1}</td>
                    <td className="py-2 pr-4 text-emerald-300">{fmt(act, 3)}</td>
                    <td className="py-2 pr-4 text-sky-300">{fmt(evalPredsFinal[idx], 3)}</td>
                    <td className="py-2 text-[#F2542D]">{fmt(act - evalPredsFinal[idx], 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>,
          `Displaying the first ${Math.min(5, nEval)} rows alongside aggregate metrics computed over all ${nEval} ${evalSplit} rows.`,
          `y_pred_final = X_${evalSplit} @ w + b`,
        )}

        {renderStepCard(
          17,
          'Mean Absolute Error (MAE) Calculation',
          `\\text{MAE} = \\frac{1}{n}\\sum_{i=1}^{n} |y_i - \\hat{y}_i|`,
          [
            { sym: 'n', desc: `Number of rows in ${evalSplit} split (${nEval})` },
            { sym: '|y_i - ŷ_i|', desc: 'Absolute residual magnitude in original target units' },
          ],
          <div className="font-mono space-y-1">
            <div>∑|yᵢ − ŷᵢ| (all {nEval} rows) = {fmt(sumAbsErr, 4)}</div>
            <div>
              MAE = {fmt(sumAbsErr, 4)} ÷ {nEval} ={' '}
              <strong className="text-emerald-300">{fmt(evalMetrics.mae, 4)}</strong>
            </div>
          </div>,
          `On average, predictions deviate from actual "${targetCol}" by ${fmt(evalMetrics.mae, 3)} units.`,
          `mae = np.mean(np.abs(y_${evalSplit} - y_pred_final))  # ${fmt(evalMetrics.mae, 4)}`,
        )}

        {renderStepCard(
          18,
          'Mean Squared Error (MSE) Calculation',
          `\\text{MSE} = \\frac{1}{n}\\sum_{i=1}^{n} (y_i - \\hat{y}_i)^2 = \\frac{\\text{SSE}}{n}`,
          [
            { sym: 'SSE', desc: 'Sum of Squared Errors across all evaluated samples' },
          ],
          <div className="font-mono space-y-1">
            <div>SSE = ∑(yᵢ − ŷᵢ)² = {fmt(sse, 4)}</div>
            <div>
              MSE = {fmt(sse, 4)} ÷ {nEval} ={' '}
              <strong className="text-sky-300">{fmt(evalMetrics.mse, 4)}</strong>
            </div>
          </div>,
          'MSE penalizes large outlier errors heavily due to squaring.',
          `mse = np.mean((y_${evalSplit} - y_pred_final) ** 2)  # ${fmt(evalMetrics.mse, 4)}`,
        )}

        {renderStepCard(
          19,
          'Root Mean Squared Error (RMSE) Calculation',
          `\\text{RMSE} = \\sqrt{\\text{MSE}} = \\sqrt{\\frac{1}{n}\\sum_{i=1}^{n} (y_i - \\hat{y}_i)^2}`,
          [
            { sym: 'RMSE', desc: `Standard error magnitude in exact "${targetCol}" units` },
          ],
          <div className="font-mono">
            RMSE = √({fmt(evalMetrics.mse, 4)}) ={' '}
            <strong className="text-[#E2C068]">{fmt(evalMetrics.rmse, 4)}</strong>
          </div>,
          `RMSE brings squared units back into original "${targetCol}" scale (~${fmt(evalMetrics.rmse, 2)} typical spread).`,
          `rmse = np.sqrt(mse)  # ${fmt(evalMetrics.rmse, 4)}`,
        )}

        {renderStepCard(
          20,
          'Coefficient of Determination (R²) Calculation',
          `R^2 = 1 - \\frac{\\text{SSE}}{\\text{SST}} = 1 - \\frac{\\sum (y_i - \\hat{y}_i)^2}{\\sum (y_i - \\bar{y})^2}`,
          [
            { sym: 'ȳ', desc: `Mean of actual target values in ${evalSplit} split (${fmt(yEvalMean, 3)})` },
            { sym: 'SST', desc: 'Total variance sum of squares around ȳ' },
          ],
          <div className="font-mono space-y-1">
            <div>ȳ = {fmt(yEvalMean, 4)}, &nbsp; SSE = {fmt(sse, 4)}, &nbsp; SST = {fmt(sst, 4)}</div>
            <div>
              R² = 1 − ({fmt(sse, 4)} ÷ {fmt(sst, 4)}) = 1 − {fmt(sst > 0 ? sse / sst : 0, 4)} ={' '}
              <strong className="text-emerald-300">{fmt(evalMetrics.r2, 4)}</strong>
            </div>
          </div>,
          `The model explains ${(evalMetrics.r2 * 100).toFixed(2)}% of target variance on the ${evalSplit} split.`,
          `r2 = 1 - np.sum((y_${evalSplit} - y_pred_final)**2) / np.sum((y_${evalSplit} - y_${evalSplit}.mean())**2)`,
        )}

        {renderStepCard(
          21,
          'Adjusted R² Calculation',
          `R_{\\text{adj}}^2 = 1 - \\frac{(1 - R^2)(n - 1)}{n - p - 1}`,
          [
            { sym: 'n', desc: `Sample count (${nEval})` },
            { sym: 'p', desc: `Encoded predictor features (${pFeats})` },
          ],
          <div className="font-mono space-y-1">
            <div>
              Numerator = (1 − {fmt(evalMetrics.r2, 4)}) × ({nEval} − 1) ={' '}
              {fmt((1 - evalMetrics.r2) * (nEval - 1), 4)}
            </div>
            <div>
              Denominator = {nEval} − {pFeats} − 1 = {nEval - pFeats - 1}
            </div>
            <div>
              {nEval - pFeats - 1 > 0 ? (
                <>
                  Adjusted R² = 1 − ({fmt((1 - evalMetrics.r2) * (nEval - 1), 4)} ÷ {nEval - pFeats - 1}) ={' '}
                  <strong className="text-emerald-300">{fmt(evalMetrics.adjustedR2, 4)}</strong>
                </>
              ) : (
                <span className="text-amber-300 font-sans">
                  Denominator (n − p − 1 = {nEval - pFeats - 1}) ≤ 0 on this small split; falling back to R² = {fmt(evalMetrics.r2, 4)}.
                </span>
              )}
            </div>
          </div>,
          'Adjusted R² penalizes adding redundant features that fail to improve error enough to offset lost degrees of freedom.',
          `adj_r2 = 1 - ((1 - r2) * (${nEval} - 1)) / (${nEval} - ${pFeats} - 1)`,
        )}
      </section>
    );
  }

  // ==================== CLASSIFICATION 9-STEP WALKTHROUGH ====================
  if (effectiveTask === 'classification' && clsRun && targetCol) {
    const hFinal = clsRun.finalSnapshot;
    const hActive = clsRun.history[Math.min(activeEpochIdx, clsRun.history.length - 1)];
    const snap = evalSplit === 'test' ? hFinal : hActive;
    const isTest = evalSplit === 'test';
    const evalX = isTest && matrices.XTest.length > 0 ? matrices.XTest : matrices.XTrain;
    const evalY = isTest && yTestCls.length > 0 ? yTestCls : yTrainCls;
    const evalProba = isTest && matrices.XTest.length > 0 ? snap.testProba : snap.trainProba;
    const evalPreds = isTest && matrices.XTest.length > 0 ? snap.testPreds : snap.trainPreds;
    const evalM = isTest && matrices.XTest.length > 0 ? snap.testMetrics : snap.trainMetrics;
    const posCls = clsRun.positiveClass;
    const negCls = clsRun.negativeClass;
    const nEval = evalY.length;

    const maxOffset = Math.max(0, nEval - sampleSize);
    const safeOffset = Math.min(sampleOffset, maxOffset);
    const sampleIdxs = Array.from(
      { length: Math.min(sampleSize, nEval - safeOffset) },
      (_, k) => safeOffset + k,
    );

    const logLossTerms = evalY.map((lbl, i) => {
      const pPos = Math.max(1e-12, Math.min(1 - 1e-12, evalProba[i]?.[lbl] ?? 1e-6));
      return -Math.log(pPos);
    });
    const logLossSum = logLossTerms.reduce((s, v) => s + v, 0);

    return (
      <section className="space-y-6">
        <div className="p-6 rounded-2xl bg-gradient-to-r from-[#0A162E] to-[#0D1B38] border border-[#C8A046]/40 space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="space-y-1.5">
              <div className="inline-flex items-center gap-2 text-sm font-semibold text-[#E2C068]">
                <Calculator className="w-4 h-4" />
                <span>CHRONOLOGICAL 9-STEP SOLUTION · CLASSIFICATION</span>
              </div>
              <h2 className="font-display text-[22px] md:text-[24px] font-bold text-white">
                Complete Mathematical Walkthrough
              </h2>
              <p className="text-base md:text-[18px] text-slate-200 max-w-4xl leading-relaxed">
                Full arithmetic derivations for <strong className="text-white">{clsRun.algorithmName}</strong> on{' '}
                <strong className="text-emerald-300">{targetCol}</strong> (Positive Class: <span className="font-mono">{posCls}</span>).
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <div className="inline-flex rounded-lg overflow-hidden border border-white/20 bg-[#08080A]">
                {(['test', 'train'] as const).map((sp) => (
                  <button
                    key={sp}
                    type="button"
                    onClick={() => setEvalSplit(sp)}
                    className={`px-3.5 py-2 text-sm font-semibold cursor-pointer ${
                      evalSplit === sp
                        ? 'bg-[#C8A046] text-[#08080A]'
                        : 'text-slate-300 hover:text-white'
                    }`}
                  >
                    {sp === 'test' ? `Test Final (${yTestCls.length})` : `Train Ep ${hActive.epoch} (${yTrainCls.length})`}
                  </button>
                ))}
              </div>
              {nEval > sampleSize && (
                <select
                  value={safeOffset}
                  onChange={(e) => setSampleOffset(Number(e.target.value))}
                  className="px-3 py-2 rounded-lg bg-[#08080A] border border-white/20 text-white font-mono text-sm"
                >
                  {Array.from({ length: Math.ceil(nEval / sampleSize) }, (_, b) => {
                    const st = b * sampleSize;
                    const en = Math.min(nEval, st + sampleSize);
                    return (
                      <option key={st} value={st}>
                        Rows #{st + 1}–#{en}
                      </option>
                    );
                  })}
                </select>
              )}
              <button
                type="button"
                onClick={() => setShowPython((v) => !v)}
                className="px-3.5 py-2 rounded-lg bg-[#08080A] border border-white/20 text-sm font-semibold text-amber-300 cursor-pointer"
              >
                {showPython ? 'Hide Python' : 'Show Python'}
              </button>
            </div>
          </div>
        </div>

        {renderStepCard(
          1,
          'Actual Labels and Predicted Probabilities',
          clsRun.classes.length === 2
            ? `z_i = \\mathbf{w}^\\top \\mathbf{x}_i + b, \\qquad \\hat{p}_i = \\sigma(z_i) = \\frac{1}{1 + e^{-z_i}}`
            : `z_{i,c} = \\mathbf{w}_c^\\top \\mathbf{x}_i + b_c, \\qquad \\hat{p}_{i,c} = \\frac{\\sigma(z_{i,c})}{\\sum_{k=1}^{${clsRun.classes.length}} \\sigma(z_{i,k})}`,
          [
            { sym: 'z_i', desc: 'Linear log-odds score computed from weights and scaled features' },
            {
              sym: 'p̂_i',
              desc:
                clsRun.classes.length === 2
                  ? `Predicted probability P(y = "${posCls}" | x_i)`
                  : `Normalized One-vs-Rest class probability across ${clsRun.classes.length} classes`,
            },
          ],
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-[16px] md:text-[18px] tabular-nums">
              <thead>
                <tr className="border-b border-white/15 text-sky-300">
                  <th className="py-2 pr-4">Row</th>
                  <th className="py-2 pr-4">Actual yᵢ</th>
                  <th className="py-2 pr-4">Logit zᵢ</th>
                  <th className="py-2">P(y={posCls})</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5">
                {sampleIdxs.map((idx) => {
                  const row = evalX[idx] ?? [];
                  const zVal = row.reduce((s, xj, j) => s + xj * (snap.weights[j] ?? 0), snap.bias);
                  const prob = evalProba[idx]?.[posCls] ?? 0;
                  return (
                    <tr key={idx}>
                      <td className="py-2 pr-4 text-slate-400">#{idx + 1}</td>
                      <td className="py-2 pr-4 text-emerald-300">{evalY[idx]}</td>
                      <td className="py-2 pr-4">{fmt(zVal, 3)}</td>
                      <td className="py-2 text-sky-300">{(prob * 100).toFixed(2)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>,
          `Showing ${sampleIdxs.length} sample rows out of ${nEval} total rows in the ${evalSplit} split.`,
          `probs = 1 / (1 + np.exp(-(X @ w + b)))`,
        )}

        {renderStepCard(
          2,
          clsRun.classes.length === 2
            ? 'Predicted Classes and Decision Threshold (τ = 0.50)'
            : `Predicted Classes via Argmax (${clsRun.classes.length} Classes)`,
          clsRun.classes.length === 2
            ? `\\hat{y}_i = \\begin{cases} \\text{${posCls}} & \\text{if } \\hat{p}_i \\ge 0.50 \\\\ \\text{${negCls}} & \\text{if } \\hat{p}_i < 0.50 \\end{cases}`
            : `\\hat{y}_i = \\arg\\max_{c \\in \\mathcal{C}} \\hat{p}_{i,c}`,
          [
            {
              sym: clsRun.classes.length === 2 ? 'τ = 0.50' : 'argmax',
              desc:
                clsRun.classes.length === 2
                  ? 'Probability threshold dividing positive and negative predictions'
                  : 'Selects whichever class holds highest predicted probability',
            },
          ],
          <div className="space-y-1 font-mono">
            {sampleIdxs.map((idx) => {
              const p = evalProba[idx]?.[posCls] ?? 0;
              return (
                <div key={idx}>
                  {clsRun.classes.length === 2 ? (
                    <>
                      Row #{idx + 1}: p̂ = {fmt(p, 4)} {p >= 0.5 ? '≥' : '<'} 0.50 → Predicted ={' '}
                    </>
                  ) : (
                    <>
                      Row #{idx + 1}: max prob class → Predicted ={' '}
                    </>
                  )}
                  <strong className={evalPreds[idx] === evalY[idx] ? 'text-emerald-300' : 'text-[#F2542D]'}>
                    {evalPreds[idx]}
                  </strong>{' '}
                  (Actual: {evalY[idx]})
                </div>
              );
            })}
          </div>,
          clsRun.classes.length === 2
            ? 'Lowering threshold τ increases Recall (fewer missed positives) while raising τ increases Precision.'
            : 'In multi-class OvR classification, argmax picks the highest-scoring class across all One-vs-Rest probabilities.',
          clsRun.classes.length === 2
            ? `y_pred = np.where(probs >= 0.5, "${posCls}", "${negCls}")`
            : `y_pred = classes[np.argmax(probs_matrix, axis=1)]`,
        )}

        {renderStepCard(
          3,
          'TP, TN, FP, FN Counts (All Evaluated Rows)',
          `n = \\text{TP} + \\text{TN} + \\text{FP} + \\text{FN} = ${nEval}`,
          [
            { sym: 'TP', desc: `Actual "${posCls}" predicted "${posCls}"` },
            { sym: 'TN', desc: `Actual "${negCls}" predicted "${negCls}"` },
            { sym: 'FP', desc: `Actual "${negCls}" wrongly predicted "${posCls}" (False Alarm)` },
            { sym: 'FN', desc: `Actual "${posCls}" missed as "${negCls}"` },
          ],
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono text-center">
            <div className="p-3 rounded-lg bg-emerald-950/40 border border-emerald-500/40">
              <div className="text-sm text-emerald-300">TP</div>
              <div className="text-2xl font-bold text-white">{evalM.tp}</div>
            </div>
            <div className="p-3 rounded-lg bg-sky-950/40 border border-sky-500/40">
              <div className="text-sm text-sky-300">TN</div>
              <div className="text-2xl font-bold text-white">{evalM.tn}</div>
            </div>
            <div className="p-3 rounded-lg bg-amber-950/40 border border-amber-500/40">
              <div className="text-sm text-amber-300">FP</div>
              <div className="text-2xl font-bold text-white">{evalM.fp}</div>
            </div>
            <div className="p-3 rounded-lg bg-rose-950/40 border border-rose-500/40">
              <div className="text-sm text-rose-300">FN</div>
              <div className="text-2xl font-bold text-white">{evalM.fn}</div>
            </div>
          </div>,
          `Out of ${nEval} rows, ${evalM.tp + evalM.tn} were classified correctly and ${evalM.fp + evalM.fn} were misclassified.`,
          `from sklearn.metrics import confusion_matrix\ncm = confusion_matrix(y_true, y_pred)`,
        )}

        {renderStepCard(
          4,
          'Confusion Matrix Table',
          `C_{r,c} = \\left|\\{i : y_i = L_r \\land \\hat{y}_i = L_c\\}\\right|`,
          [
            { sym: 'Rows', desc: 'Actual ground-truth class labels' },
            { sym: 'Columns', desc: 'Model predicted class labels' },
          ],
          <div className="overflow-x-auto">
            <table className="w-full text-center font-mono text-[16px] md:text-[18px] border border-white/15">
              <thead>
                <tr className="bg-[#0A162E] text-sky-300 border-b border-white/15">
                  <th className="py-2 px-3 text-left">Actual \ Predicted</th>
                  {evalM.labels.map((lbl) => (
                    <th key={lbl} className="py-2 px-3">{lbl}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-white/10">
                {evalM.labels.map((rowLbl, rIdx) => (
                  <tr key={rowLbl}>
                    <td className="py-2 px-3 text-left font-bold text-white">{rowLbl}</td>
                    {evalM.confusionMatrix[rIdx].map((cnt, cIdx) => (
                      <td
                        key={cIdx}
                        className={`py-2 px-3 font-bold ${
                          rIdx === cIdx ? 'bg-emerald-500/20 text-emerald-300' : 'text-rose-300'
                        }`}
                      >
                        {cnt}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>,
          'Diagonal cells show correct predictions; off-diagonal cells show exact error counts between class pairs.',
          `print(confusion_matrix(y_true, y_pred, labels=${JSON.stringify(evalM.labels)}))`,
        )}

        {renderStepCard(
          5,
          'Accuracy Calculation',
          `\\text{Accuracy} = \\frac{\\text{TP} + \\text{TN}}{\\text{TP} + \\text{TN} + \\text{FP} + \\text{FN}}`,
          [
            { sym: 'Accuracy', desc: 'Fraction of all evaluated samples predicted correctly' },
          ],
          <div className="font-mono">
            Accuracy = ({evalM.tp} + {evalM.tn}) ÷ ({evalM.tp} + {evalM.tn} + {evalM.fp} + {evalM.fn}) ={' '}
            {evalM.tp + evalM.tn} ÷ {nEval} ={' '}
            <strong className="text-emerald-300">{(evalM.accuracy * 100).toFixed(2)}%</strong>
          </div>,
          `${(evalM.accuracy * 100).toFixed(2)}% of ${evalSplit} predictions matched the true label.`,
          `acc = (tp + tn) / (tp + tn + fp + fn)  # ${fmt(evalM.accuracy, 4)}`,
        )}

        {renderStepCard(
          6,
          'Precision Calculation',
          `\\text{Precision} = \\frac{\\text{TP}}{\\text{TP} + \\text{FP}} \\quad (\\text{Macro avg across } ${evalM.labels.length} \\text{ classes})`,
          [
            { sym: 'Precision', desc: 'When model predicts a class, how often is it actually correct?' },
          ],
          <div className="font-mono space-y-1">
            {evalM.labels.length === 2 && (
              <div>
                Positive Class ({posCls}): {evalM.tp} ÷ ({evalM.tp} + {evalM.fp}) ={' '}
                {evalM.tp + evalM.fp > 0 ? fmt(evalM.tp / (evalM.tp + evalM.fp), 4) : '0.0000'}
              </div>
            )}
            <div>
              Macro Precision (all {evalM.labels.length} classes) ={' '}
              <strong className="text-sky-300">{(evalM.precision * 100).toFixed(2)}%</strong>
            </div>
          </div>,
          'High precision keeps false positive alarms rare.',
          `from sklearn.metrics import precision_score\nprec = precision_score(y_true, y_pred, average="macro")`,
        )}

        {renderStepCard(
          7,
          'Recall (Sensitivity) Calculation',
          `\\text{Recall} = \\frac{\\text{TP}}{\\text{TP} + \\text{FN}}`,
          [
            { sym: 'Recall', desc: 'Out of all actual positive cases, how many did the model catch?' },
          ],
          <div className="font-mono space-y-1">
            {evalM.labels.length === 2 && (
              <div>
                Positive Class ({posCls}): {evalM.tp} ÷ ({evalM.tp} + {evalM.fn}) ={' '}
                {evalM.tp + evalM.fn > 0 ? fmt(evalM.tp / (evalM.tp + evalM.fn), 4) : '0.0000'}
              </div>
            )}
            <div>
              Macro Recall = <strong className="text-[#E2C068]">{(evalM.recall * 100).toFixed(2)}%</strong>
            </div>
          </div>,
          'High recall ensures actual positives are rarely missed.',
          `from sklearn.metrics import recall_score\nrec = recall_score(y_true, y_pred, average="macro")`,
        )}

        {renderStepCard(
          8,
          'F1-Score Calculation',
          `\\text{F1} = 2 \\cdot \\frac{\\text{Precision} \\times \\text{Recall}}{\\text{Precision} + \\text{Recall}}`,
          [
            { sym: 'F1', desc: 'Harmonic mean balancing Precision and Recall' },
          ],
          <div className="font-mono">
            Macro F1 ≈ 2 × ({fmt(evalM.precision, 4)} × {fmt(evalM.recall, 4)}) ÷ ({fmt(evalM.precision + evalM.recall, 4)}) ={' '}
            <strong className="text-emerald-300">{(evalM.f1 * 100).toFixed(2)}%</strong>
          </div>,
          'F1 is strictly conservative: both Precision and Recall must be high to yield a high F1 score.',
          `f1 = 2 * (prec * rec) / (prec + rec)  # ${fmt(evalM.f1, 4)}`,
        )}

        {renderStepCard(
          9,
          'Log Loss & ROC-AUC Calculation',
          `\\text{LogLoss} = -\\frac{1}{n}\\sum_{i=1}^{n} \\ln\\!\\left(\\hat{p}_{i, y_i}\\right), \\qquad \\text{AUC} = \\sum_{k} \\frac{(\\text{FPR}_k - \\text{FPR}_{k-1})(\\text{TPR}_k + \\text{TPR}_{k-1})}{2}`,
          [
            { sym: 'p̂_i,y_i', desc: 'Predicted probability assigned to the true class y_i' },
            { sym: 'AUC', desc: 'Trapezoidal area under the ROC (TPR vs FPR) curve' },
          ],
          <div className="font-mono space-y-1">
            <div>
              Sample Row #{safeOffset + 1} contribution: −ln({fmt(Math.max(1e-6, evalProba[safeOffset]?.[evalY[safeOffset]] ?? 0.5), 4)}) ={' '}
              {fmt(logLossTerms[safeOffset] ?? 0, 4)}
            </div>
            <div>
              Full {evalSplit} Sum (−∑ln p̂) = {fmt(logLossSum, 4)} ÷ {nEval} ={' '}
              <strong className="text-sky-300">{fmt(evalM.logLoss ?? 0, 4)} Log Loss</strong>
            </div>
            <div>
              Trapezoidal ROC-AUC = <strong className="text-emerald-300">{fmt(snap.aucRoc, 4)}</strong> · PR-AUC ={' '}
              <strong className="text-purple-300">{fmt(snap.prAuc, 4)}</strong>
            </div>
          </div>,
          'Lower Log Loss reflects well-calibrated probability confidence; ROC-AUC near 1.0 confirms strong ranking separation across thresholds.',
          `from sklearn.metrics import log_loss, roc_auc_score\nll = log_loss(y_true, proba)\nauc = roc_auc_score(y_true, proba[:, 1])`,
        )}
      </section>
    );
  }

  return (
    <div className="p-6 rounded-2xl bg-[#0A162E] border border-amber-500/40 text-base md:text-[18px] text-amber-200 flex items-center gap-3">
      <BookOpen className="w-5 h-5 text-amber-400 shrink-0" />
      <span>
        {targetCol
          ? effectiveTask === 'regression'
            ? 'Mathematical walkthrough requires valid finite numeric target values (y) and at least 3 training rows.'
            : 'Mathematical walkthrough requires at least 2 distinct target classes in the training split.'
          : 'Select Input Features (X) and a Target Column (y) in Dataset Lab Stage 6 to generate the complete mathematical walkthrough.'}
      </span>
      <Layers className="w-4 h-4 ml-auto opacity-50" />
      <ShieldCheck className="w-4 h-4 opacity-50" />
    </div>
  );
}
