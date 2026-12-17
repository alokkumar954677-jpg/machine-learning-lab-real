import { useMemo, useState } from 'react';
import { InteractiveVisualLab } from '../components/InteractiveVisualLab';
import { MathFormula } from '../components/MathFormula';
import { computeRegressionMetrics } from '../utils/mlAlgorithms';

type EvalCategory = 'regression' | 'classification' | 'clustering';

export function EvaluationPage() {
  const [cat, setCat] = useState<EvalCategory>('regression');

  // Interactive Regression Metric Calculator
  const [yTrueStr, setYTrueStr] = useState('10, 20, 30, 40, 50');
  const [yPredStr, setYPredStr] = useState('12, 18, 33, 38, 52');
  const [numFeats, setNumFeats] = useState(1);

  // Interactive Classification Calculator
  const [tp, setTp] = useState(42);
  const [fp, setFp] = useState(8);
  const [fn, setFn] = useState(6);
  const [tn, setTn] = useState(44);
  const [logLossP, setLogLossP] = useState(0.85);

  const regCalc = useMemo(() => {
    const parse = (s: string, fb: number[]) => {
      const nums = s.split(',').map((v) => Number(v.trim())).filter((n) => Number.isFinite(n));
      return nums.length >= 2 ? nums : fb;
    };
    const yt = parse(yTrueStr, [10, 20, 30, 40, 50]);
    const yp = parse(yPredStr, [12, 18, 33, 38, 52]);
    const len = Math.min(yt.length, yp.length);
    const ytS = yt.slice(0, len);
    const ypS = yp.slice(0, len);
    const m = computeRegressionMetrics(ytS, ypS, numFeats);
    const residuals = ytS.map((y, i) => y - ypS[i]);
    return { ytS, ypS, m, residuals };
  }, [yTrueStr, yPredStr, numFeats]);

  const clsCalc = useMemo(() => {
    const tot = Math.max(1, tp + fp + fn + tn);
    const acc = (tp + tn) / tot;
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    const spec = tn + fp > 0 ? tn / (tn + fp) : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
    const logLossVal = -Math.log(Math.max(1e-6, Math.min(1, logLossP)));
    return { acc, prec, rec, spec, f1, logLossVal };
  }, [tp, fp, fn, tn, logLossP]);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="space-y-1">
          <div className="text-xs text-sky-400 font-medium">Model Evaluation Center</div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white">
            Metrics, Formulas & Live Interactive Calculators
          </h1>
        </div>

        <div className="flex flex-wrap gap-1 p-1 bg-[#11192C] rounded-lg border border-slate-800">
          {(
            [
              ['regression', 'Regression Metrics'],
              ['classification', 'Classification Metrics'],
              ['clustering', 'Clustering Metrics'],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setCat(id)}
              className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                cat === id ? 'bg-sky-500 text-slate-950 font-semibold' : 'text-slate-300 hover:text-white'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* REGRESSION METRICS */}
      {cat === 'regression' && (
        <div className="space-y-6">
          <div className="bg-[#11192C] border border-slate-800 rounded-xl p-5 space-y-4">
            <h2 className="font-display text-lg font-bold text-white">Live Regression Metric Calculator</h2>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <label className="text-xs text-slate-300 space-y-1">
                <span>Actual Y (comma-separated)</span>
                <input type="text" value={yTrueStr} onChange={(e) => setYTrueStr(e.target.value)} className="w-full px-3 py-2 rounded bg-[#090F1D] border border-slate-700 font-mono text-white" />
              </label>
              <label className="text-xs text-slate-300 space-y-1">
                <span>Predicted Ŷ (comma-separated)</span>
                <input type="text" value={yPredStr} onChange={(e) => setYPredStr(e.target.value)} className="w-full px-3 py-2 rounded bg-[#090F1D] border border-slate-700 font-mono text-white" />
              </label>
              <label className="text-xs text-slate-300 space-y-1">
                <span>Features Count p ({numFeats})</span>
                <input type="number" min="1" max="10" value={numFeats} onChange={(e) => setNumFeats(Math.max(1, Number(e.target.value)))} className="w-full px-3 py-2 rounded bg-[#090F1D] border border-slate-700 font-mono text-white" />
              </label>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
              {[
                ['MAE', regCalc.m.mae.toFixed(4)],
                ['MSE', regCalc.m.mse.toFixed(4)],
                ['RMSE', regCalc.m.rmse.toFixed(4)],
                ['R² Score', regCalc.m.r2.toFixed(4)],
                ['Adjusted R²', regCalc.m.adjustedR2.toFixed(4)],
              ].map(([k, v]) => (
                <div key={k} className="p-3.5 rounded-lg bg-[#090F1D] border border-slate-800">
                  <div className="text-xs text-slate-400">{k}</div>
                  <div className="text-xl font-mono tabular-nums font-bold text-sky-300">{v}</div>
                </div>
              ))}
            </div>

            <div className="text-xs font-mono text-slate-300">
              Residuals (y − ŷ): [{regCalc.residuals.map((r) => r.toFixed(2)).join(', ')}] — Ideal residuals scatter randomly around 0!
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {[
              {
                name: 'MAE (Mean Absolute Error)',
                formula: '\\text{MAE} = \\frac{1}{n}\\sum_{i=1}^n |y_i - \\hat{y}_i|',
                desc: 'Measures average absolute error in original units. Treats all errors linearly (robust to outliers).',
              },
              {
                name: 'MSE & RMSE',
                formula: '\\text{MSE} = \\frac{1}{n}\\sum (y_i - \\hat{y}_i)^2, \\quad \\text{RMSE} = \\sqrt{\\text{MSE}}',
                desc: 'Squaring penalizes big mistakes heavily. RMSE takes the square root back into original target units.',
              },
              {
                name: 'R² (Coefficient of Determination)',
                formula: 'R^2 = 1 - \\frac{\\sum (y_i - \\hat{y}_i)^2}{\\sum (y_i - \\bar{y})^2}',
                desc: 'Compares your model against a naive mean baseline. 1.0 = perfect; 0.0 = no better than predicting mean.',
              },
              {
                name: 'Adjusted R² & Residual Analysis',
                formula: 'R^2_{\\text{adj}} = 1 - (1 - R^2)\\frac{n - 1}{n - p - 1}',
                desc: 'Adjusted R² penalizes adding useless features. Residual plots reveal curvature or non-constant variance.',
              },
            ].map((item) => (
              <div key={item.name} className="p-5 rounded-xl bg-[#11192C] border border-slate-800 space-y-2">
                <h3 className="font-display text-base font-bold text-white">{item.name}</h3>
                <MathFormula latex={item.formula} display />
                <p className="text-xs text-slate-300 leading-relaxed">{item.desc}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* CLASSIFICATION METRICS */}
      {cat === 'classification' && (
        <div className="space-y-6">
          <div className="bg-[#11192C] border border-slate-800 rounded-xl p-5 space-y-4">
            <h2 className="font-display text-lg font-bold text-white">Confusion Matrix & Log Loss Calculator</h2>
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
              <label className="text-xs text-emerald-300 space-y-1">
                <span>TP (True Pos)</span>
                <input type="number" min="0" value={tp} onChange={(e) => setTp(Math.max(0, Number(e.target.value)))} className="w-full px-3 py-2 rounded bg-[#090F1D] border border-slate-700 font-mono text-white" />
              </label>
              <label className="text-xs text-rose-300 space-y-1">
                <span>FP (False Pos)</span>
                <input type="number" min="0" value={fp} onChange={(e) => setFp(Math.max(0, Number(e.target.value)))} className="w-full px-3 py-2 rounded bg-[#090F1D] border border-slate-700 font-mono text-white" />
              </label>
              <label className="text-xs text-amber-300 space-y-1">
                <span>FN (False Neg)</span>
                <input type="number" min="0" value={fn} onChange={(e) => setFn(Math.max(0, Number(e.target.value)))} className="w-full px-3 py-2 rounded bg-[#090F1D] border border-slate-700 font-mono text-white" />
              </label>
              <label className="text-xs text-sky-300 space-y-1">
                <span>TN (True Neg)</span>
                <input type="number" min="0" value={tn} onChange={(e) => setTn(Math.max(0, Number(e.target.value)))} className="w-full px-3 py-2 rounded bg-[#090F1D] border border-slate-700 font-mono text-white" />
              </label>
              <label className="text-xs text-indigo-300 space-y-1">
                <span>True Class Prob p̂ ({logLossP})</span>
                <input type="number" min="0.01" max="0.99" step="0.05" value={logLossP} onChange={(e) => setLogLossP(Number(e.target.value))} className="w-full px-3 py-2 rounded bg-[#090F1D] border border-slate-700 font-mono text-white" />
              </label>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-6 gap-3">
              {[
                ['Accuracy', `${(clsCalc.acc * 100).toFixed(1)}%`],
                ['Precision', `${(clsCalc.prec * 100).toFixed(1)}%`],
                ['Recall', `${(clsCalc.rec * 100).toFixed(1)}%`],
                ['Specificity', `${(clsCalc.spec * 100).toFixed(1)}%`],
                ['F1 Score', `${(clsCalc.f1 * 100).toFixed(1)}%`],
                ['Log Loss (−ln p̂)', clsCalc.logLossVal.toFixed(4)],
              ].map(([k, v]) => (
                <div key={k} className="p-3 rounded-lg bg-[#090F1D] border border-slate-800">
                  <div className="text-xs text-slate-400">{k}</div>
                  <div className="text-lg font-mono tabular-nums font-bold text-emerald-300">{v}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {[
              {
                name: 'Accuracy, Precision & Recall',
                formula: '\\text{Prec} = \\frac{TP}{TP+FP}, \\quad \\text{Recall} = \\frac{TP}{TP+FN}, \\quad \\text{Spec} = \\frac{TN}{TN+FP}',
                desc: 'Precision prevents false alarms (spam filter); Recall catches every positive case (cancer/fraud).',
              },
              {
                name: 'F1 Score, ROC-AUC & PR Curve',
                formula: 'F_1 = \\frac{2 \\cdot \\text{Prec} \\cdot \\text{Rec}}{\\text{Prec} + \\text{Rec}}, \\quad \\text{LogLoss} = -\\frac{1}{n}\\sum [y\\ln\\hat{p} + (1-y)\\ln(1-\\hat{p})]',
                desc: 'ROC plots TPR vs FPR across thresholds (AUC=1 perfect, 0.5 random). Precision-Recall Curve shines under heavy class imbalance.',
              },
            ].map((item) => (
              <div key={item.name} className="p-5 rounded-xl bg-[#11192C] border border-slate-800 space-y-2">
                <h3 className="font-display text-base font-bold text-white">{item.name}</h3>
                <MathFormula latex={item.formula} display />
                <p className="text-xs text-slate-300 leading-relaxed">{item.desc}</p>
              </div>
            ))}
          </div>

          <InteractiveVisualLab initialLabId="confusion-matrix" hideSelector />
        </div>
      )}

      {/* CLUSTERING METRICS */}
      {cat === 'clustering' && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {[
            {
              name: 'Inertia (WCSS)',
              formula: '\\text{Inertia} = \\sum_{k=1}^K \\sum_{x_i \\in C_k} \\|x_i - \\mu_k\\|^2',
              desc: 'Total squared distance from each point to its assigned centroid. Lower = tighter clusters (used in the Elbow Method).',
            },
            {
              name: 'Silhouette Score (−1 to +1)',
              formula: 's(i) = \\frac{b(i) - a(i)}{\\max(a(i), b(i))}',
              desc: 'Compares average intra-cluster distance a(i) against nearest neighbor cluster distance b(i). Near +1 = crisp well-separated clusters.',
            },
            {
              name: 'Davies-Bouldin Index',
              formula: '\\text{DB} = \\frac{1}{K}\\sum_{i=1}^K \\max_{j \\neq i}\\left(\\frac{\\sigma_i + \\sigma_j}{d(\\mu_i, \\mu_j)}\\right)',
              desc: 'Ratio of internal cluster scatter to centroid separation. LOWER values indicate better clustering.',
            },
            {
              name: 'Calinski-Harabasz Score',
              formula: '\\text{CH} = \\frac{\\text{BGSS} / (K - 1)}{\\text{WGSS} / (N - K)}',
              desc: 'Ratio of between-cluster dispersion to within-cluster dispersion. HIGHER values indicate denser, well-separated clusters.',
            },
          ].map((item) => (
            <div key={item.name} className="p-5 rounded-xl bg-[#11192C] border border-slate-800 space-y-2">
              <h3 className="font-display text-base font-bold text-white">{item.name}</h3>
              <MathFormula latex={item.formula} display />
              <p className="text-xs text-slate-300 leading-relaxed">{item.desc}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
