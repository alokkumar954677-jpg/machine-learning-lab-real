import { Pause, Play, RotateCcw, SkipBack, SkipForward } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';

type CostTab = 'linear' | 'logistic' | 'ridge' | 'lasso';
type LinearPresetKey = 'trend' | 'houses' | 'outlier';

const LINEAR_PRESETS: Record<LinearPresetKey, { label: string; pts: { x: number; y: number }[] }> = {
  trend: {
    label: 'Clean Trend (6 pts)',
    pts: [
      { x: 1, y: 2.1 },
      { x: 2, y: 3.1 },
      { x: 3, y: 3.8 },
      { x: 4, y: 5.2 },
      { x: 5, y: 5.9 },
      { x: 6, y: 7.1 },
    ],
  },
  houses: {
    label: 'House Size vs Price',
    pts: [
      { x: 1.2, y: 2.4 },
      { x: 2.1, y: 3.3 },
      { x: 2.9, y: 4.5 },
      { x: 3.8, y: 4.9 },
      { x: 4.7, y: 6.3 },
      { x: 5.8, y: 7.4 },
    ],
  },
  outlier: {
    label: 'With 1 Outlier',
    pts: [
      { x: 1, y: 2.0 },
      { x: 2, y: 3.0 },
      { x: 3, y: 4.0 },
      { x: 4, y: 5.0 },
      { x: 5, y: 9.2 },
      { x: 6, y: 7.0 },
    ],
  },
};

const LOGISTIC_DATA = [
  { x: 1.0, y: 0 },
  { x: 1.7, y: 0 },
  { x: 2.3, y: 0 },
  { x: 2.9, y: 0 },
  { x: 3.4, y: 1 },
  { x: 4.0, y: 0 },
  { x: 4.6, y: 1 },
  { x: 5.2, y: 1 },
  { x: 5.9, y: 1 },
  { x: 6.6, y: 1 },
];

// Standardized-like paired datasets for Ridge (correlated) & Lasso (signal vs noise)
const RIDGE_DATA = [
  { x1: -1.5, x2: -1.35, y: -3.2 },
  { x1: -1.0, x2: -0.95, y: -2.1 },
  { x1: -0.4, x2: -0.3, y: -0.9 },
  { x1: 0.2, x2: 0.25, y: 0.5 },
  { x1: 0.9, x2: 0.8, y: 1.9 },
  { x1: 1.8, x2: 1.55, y: 3.8 },
];

const LASSO_DATA = [
  { x1: -1.5, x2: 0.9, y: -3.1 },
  { x1: -1.0, x2: -1.1, y: -2.2 },
  { x1: -0.4, x2: 0.6, y: -0.7 },
  { x1: 0.4, x2: -0.8, y: 0.9 },
  { x1: 1.0, x2: 1.2, y: 2.1 },
  { x1: 1.5, x2: -0.8, y: 3.0 },
];

export function CostFunctionLab() {
  const [tab, setTab] = useState<CostTab>('linear');

  // Linear Regression GD & manual controls
  const [preset, setPreset] = useState<LinearPresetKey>('trend');
  const [lrM, setLrM] = useState(0.2);
  const [lrB, setLrB] = useState(0.6);
  const [lrAlpha, setLrAlpha] = useState(0.035);
  const [lrPlaying, setLrPlaying] = useState(false);
  const [lrHistory, setLrHistory] = useState<{ iter: number; m: number; b: number; mse: number }[]>([]);

  // Logistic Regression GD & manual controls
  const [logW, setLogW] = useState(0.4);
  const [logB, setLogB] = useState(-1.2);
  const [logAlpha, setLogAlpha] = useState(0.25);
  const [logPlaying, setLogPlaying] = useState(false);
  const [logHistory, setLogHistory] = useState<{ iter: number; w: number; b: number; loss: number }[]>([]);

  // Regularization parameters
  const [ridgeLambda, setRidgeLambda] = useState(2.0);
  const [lassoLambda, setLassoLambda] = useState(0.8);

  const lrPts = LINEAR_PRESETS[preset].pts;

  // Compute exact Linear Regression metrics & gradients at current (lrM, lrB)
  const lrMetrics = useMemo(() => {
    const n = lrPts.length;
    const rows = lrPts.map((p) => {
      const yHat = lrM * p.x + lrB;
      const err = p.y - yHat;
      return { ...p, yHat, err, sqErr: err * err, absErr: Math.abs(err) };
    });
    const sumSq = rows.reduce((s, r) => s + r.sqErr, 0);
    const sumAbs = rows.reduce((s, r) => s + r.absErr, 0);
    const mse = sumSq / n;
    const rmse = Math.sqrt(mse);
    const mae = sumAbs / n;
    const gradM = (-2 / n) * rows.reduce((s, r) => s + r.x * r.err, 0);
    const gradB = (-2 / n) * rows.reduce((s, r) => s + r.err, 0);

    // Exact OLS optimum for reference
    const mx = lrPts.reduce((s, p) => s + p.x, 0) / n;
    const my = lrPts.reduce((s, p) => s + p.y, 0) / n;
    const optM =
      lrPts.reduce((s, p) => s + (p.x - mx) * (p.y - my), 0) /
      (lrPts.reduce((s, p) => s + (p.x - mx) ** 2, 0) || 1);
    const optB = my - optM * mx;

    return { rows, sumSq, mse, rmse, mae, gradM, gradB, optM, optB };
  }, [lrPts, lrM, lrB]);

  const stepLinearGD = () => {
    const n = lrPts.length;
    let sumXErr = 0;
    let sumErr = 0;
    let sumSq = 0;
    lrPts.forEach((p) => {
      const err = p.y - (lrM * p.x + lrB);
      sumXErr += p.x * err;
      sumErr += err;
      sumSq += err * err;
    });
    const gradM = (-2 / n) * sumXErr;
    const gradB = (-2 / n) * sumErr;
    const nextM = Math.max(-2, Math.min(4, lrM - lrAlpha * gradM));
    const nextB = Math.max(-5, Math.min(10, lrB - lrAlpha * gradB));
    const nextMse =
      lrPts.reduce((s, p) => s + (p.y - (nextM * p.x + nextB)) ** 2, 0) / n;
    setLrHistory((prev) => [
      ...prev.slice(-24),
      { iter: (prev[prev.length - 1]?.iter ?? 0) + 1, m: nextM, b: nextB, mse: nextMse },
    ]);
    setLrM(Number(nextM.toFixed(4)));
    setLrB(Number(nextB.toFixed(4)));
    if (Math.abs(gradM) < 0.004 && Math.abs(gradB) < 0.004 && sumSq > 0) {
      setLrPlaying(false);
    }
  };

  useEffect(() => {
    if (!lrPlaying || tab !== 'linear') return;
    const id = window.setInterval(stepLinearGD, 240);
    return () => window.clearInterval(id);
  });

  const resetLinearGD = (nextPreset?: LinearPresetKey) => {
    setLrPlaying(false);
    if (nextPreset) setPreset(nextPreset);
    setLrM(0.2);
    setLrB(0.6);
    setLrHistory([]);
  };

  // Compute exact Logistic Regression BCE & gradients
  const logMetrics = useMemo(() => {
    const n = LOGISTIC_DATA.length;
    const sigmoid = (z: number) => 1 / (1 + Math.exp(-Math.max(-25, Math.min(25, z))));
    const rows = LOGISTIC_DATA.map((p) => {
      const z = logW * p.x + logB;
      const prob = Math.max(1e-7, Math.min(1 - 1e-7, sigmoid(z)));
      const loss = -(p.y * Math.log(prob) + (1 - p.y) * Math.log(1 - prob));
      const err = prob - p.y;
      return { ...p, z, prob, loss, err };
    });
    const logLoss = rows.reduce((s, r) => s + r.loss, 0) / n;
    const gradW = rows.reduce((s, r) => s + r.err * r.x, 0) / n;
    const gradB = rows.reduce((s, r) => s + r.err, 0) / n;
    const acc =
      rows.filter((r) => (r.prob >= 0.5 ? 1 : 0) === r.y).length / n;
    return { rows, logLoss, gradW, gradB, acc, sigmoid };
  }, [logW, logB]);

  const stepLogisticGD = () => {
    const n = LOGISTIC_DATA.length;
    const sigmoid = (z: number) => 1 / (1 + Math.exp(-Math.max(-25, Math.min(25, z))));
    let gW = 0;
    let gB = 0;
    LOGISTIC_DATA.forEach((p) => {
      const prob = sigmoid(logW * p.x + logB);
      gW += (prob - p.y) * p.x;
      gB += prob - p.y;
    });
    gW /= n;
    gB /= n;
    const nextW = Math.max(-1, Math.min(4, logW - logAlpha * gW));
    const nextB = Math.max(-10, Math.min(4, logB - logAlpha * gB));
    const nextLoss =
      LOGISTIC_DATA.reduce((s, p) => {
        const pr = Math.max(1e-7, Math.min(1 - 1e-7, sigmoid(nextW * p.x + nextB)));
        return s - (p.y * Math.log(pr) + (1 - p.y) * Math.log(1 - pr));
      }, 0) / n;
    setLogHistory((prev) => [
      ...prev.slice(-24),
      { iter: (prev[prev.length - 1]?.iter ?? 0) + 1, w: nextW, b: nextB, loss: nextLoss },
    ]);
    setLogW(Number(nextW.toFixed(4)));
    setLogB(Number(nextB.toFixed(4)));
    if (Math.abs(gW) < 0.005 && Math.abs(gB) < 0.005) setLogPlaying(false);
  };

  useEffect(() => {
    if (!logPlaying || tab !== 'logistic') return;
    const id = window.setInterval(stepLogisticGD, 220);
    return () => window.clearInterval(id);
  });

  const resetLogisticGD = () => {
    setLogPlaying(false);
    setLogW(0.4);
    setLogB(-1.2);
    setLogHistory([]);
  };

  // Ridge 2-feature closed form solution: (X^T X + lambda I) w = X^T y
  const ridgeCalc = useMemo(() => {
    const solve2 = (lam: number) => {
      let a11 = lam,
        a12 = 0,
        a22 = lam,
        b1 = 0,
        b2 = 0;
      RIDGE_DATA.forEach((r) => {
        a11 += r.x1 * r.x1;
        a12 += r.x1 * r.x2;
        a22 += r.x2 * r.x2;
        b1 += r.x1 * r.y;
        b2 += r.x2 * r.y;
      });
      const det = a11 * a22 - a12 * a12 || 1e-8;
      const w1 = (a22 * b1 - a12 * b2) / det;
      const w2 = (a11 * b2 - a12 * b1) / det;
      const mse =
        RIDGE_DATA.reduce((s, r) => s + (r.y - (w1 * r.x1 + w2 * r.x2)) ** 2, 0) /
        RIDGE_DATA.length;
      const l2Penalty = lam * (w1 * w1 + w2 * w2);
      return { w1, w2, mse, l2Penalty, total: mse + l2Penalty };
    };
    const ols = solve2(0);
    const curr = solve2(ridgeLambda);
    return { ols, curr };
  }, [ridgeLambda]);

  // Lasso 2-feature coordinate descent with exact soft-thresholding
  const lassoCalc = useMemo(() => {
    const solveLasso = (lam: number) => {
      const n = LASSO_DATA.length;
      const x1Sq = LASSO_DATA.reduce((s, r) => s + r.x1 * r.x1, 0) / n;
      const x2Sq = LASSO_DATA.reduce((s, r) => s + r.x2 * r.x2, 0) / n;
      let w1 = 0;
      let w2 = 0;
      const soft = (z: number, l: number) =>
        z > l ? z - l : z < -l ? z + l : 0;
      for (let it = 0; it < 60; it++) {
        const rho1 = LASSO_DATA.reduce((s, r) => s + r.x1 * (r.y - w2 * r.x2), 0) / n;
        w1 = soft(rho1, lam) / (x1Sq || 1);
        const rho2 = LASSO_DATA.reduce((s, r) => s + r.x2 * (r.y - w1 * r.x1), 0) / n;
        w2 = soft(rho2, lam) / (x2Sq || 1);
      }
      const mse =
        LASSO_DATA.reduce((s, r) => s + (r.y - (w1 * r.x1 + w2 * r.x2)) ** 2, 0) / n;
      const l1Penalty = lam * (Math.abs(w1) + Math.abs(w2));
      return { w1, w2, mse, l1Penalty, total: mse + l1Penalty };
    };
    const ols = solveLasso(0);
    const curr = solveLasso(lassoLambda);
    return { ols, curr };
  }, [lassoLambda]);

  // Helper SVG coordinates
  const lrToX = (x: number) => 42 + (x / 7) * 356;
  const lrToY = (y: number) => 245 - (y / 10.5) * 215;

  return (
    <div className="space-y-5">
      {/* Sub-mode tabs */}
      <div className="flex flex-wrap items-center gap-2 p-1.5 bg-[#08080A] border border-white/10 rounded-xl">
        {[
          { id: 'linear' as const, label: 'Linear Regression (MSE + GD)' },
          { id: 'logistic' as const, label: 'Logistic Regression (Log Loss)' },
          { id: 'ridge' as const, label: 'Ridge (L2 Regularization)' },
          { id: 'lasso' as const, label: 'Lasso (L1 Sparsity)' },
        ].map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => {
              setLrPlaying(false);
              setLogPlaying(false);
              setTab(item.id);
            }}
            className={`px-3.5 py-2 text-xs font-semibold rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              tab === item.id
                ? 'bg-[#F2542D] text-white'
                : 'text-slate-300 hover:text-white hover:bg-white/5'
            }`}
          >
            {item.label}
          </button>
        ))}
      </div>

      {/* ==================== 1. LINEAR REGRESSION COST LAB ==================== */}
      {tab === 'linear' && (
        <div className="space-y-5">
          {/* Controls bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 bg-[#08080A] border border-white/10 rounded-xl p-4">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setLrPlaying((p) => !p)}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold rounded-lg bg-[#F2542D] text-white hover:bg-[#e04722] cursor-pointer whitespace-nowrap shrink-0"
              >
                {lrPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                {lrPlaying ? 'Pause GD' : 'Play Gradient Descent'}
              </button>
              <button
                type="button"
                onClick={() => {
                  setLrPlaying(false);
                  if (lrHistory.length > 0) {
                    const prev = lrHistory[lrHistory.length - 2];
                    setLrHistory((h) => h.slice(0, -1));
                    if (prev) {
                      setLrM(prev.m);
                      setLrB(prev.b);
                    } else {
                      setLrM(0.2);
                      setLrB(0.6);
                    }
                  }
                }}
                disabled={lrHistory.length === 0}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-white/15 text-slate-200 hover:bg-white/5 disabled:opacity-40 cursor-pointer"
              >
                <SkipBack className="w-3.5 h-3.5" />
                Prev Step
              </button>
              <button
                type="button"
                onClick={() => {
                  setLrPlaying(false);
                  stepLinearGD();
                }}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-white/15 text-slate-200 hover:bg-white/5 cursor-pointer"
              >
                Next GD Step
                <SkipForward className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => resetLinearGD()}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-white/15 text-slate-300 hover:text-white hover:bg-white/5 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {(Object.keys(LINEAR_PRESETS) as LinearPresetKey[]).map((key) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => resetLinearGD(key)}
                  className={`px-2.5 py-1 text-xs rounded-md border cursor-pointer whitespace-nowrap shrink-0 ${
                    preset === key
                      ? 'bg-sky-500/20 border-sky-400 text-sky-300'
                      : 'bg-[#121216] border-white/10 text-slate-400 hover:text-white'
                  }`}
                >
                  {LINEAR_PRESETS[key].label}
                </button>
              ))}
            </div>
          </div>

          {/* Two side-by-side SVGs: Data + Residuals | Cost Function J(m) */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-[#08080A] border border-white/10 rounded-xl p-4">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-white">1. Fitted Line &amp; Residuals (y − ŷ)</span>
                <span className="text-xs font-mono tabular-nums text-sky-400">
                  ŷ = {lrM.toFixed(2)}x + {lrB.toFixed(2)}
                </span>
              </div>
              <svg viewBox="0 0 420 270" className="w-full h-auto">
                <line x1="42" y1="245" x2="398" y2="245" stroke="#334155" strokeWidth="1.5" />
                <line x1="42" y1="25" x2="42" y2="245" stroke="#334155" strokeWidth="1.5" />
                {lrMetrics.rows.map((r, i) => (
                  <g key={i}>
                    <line
                      x1={lrToX(r.x)}
                      y1={lrToY(r.y)}
                      x2={lrToX(r.x)}
                      y2={lrToY(r.yHat)}
                      stroke="#f43f5e"
                      strokeWidth="1.8"
                      strokeDasharray="3 3"
                    />
                    <circle cx={lrToX(r.x)} cy={lrToY(r.y)} r="5.5" fill="#38bdf8" stroke="#08080A" strokeWidth="1.5" />
                    <circle cx={lrToX(r.x)} cy={lrToY(r.yHat)} r="3.5" fill="#f59e0b" />
                  </g>
                ))}
                <line
                  x1={lrToX(0)}
                  y1={lrToY(lrB)}
                  x2={lrToX(6.8)}
                  y2={lrToY(lrM * 6.8 + lrB)}
                  stroke="#F2542D"
                  strokeWidth="2.8"
                />
                <text x="220" y="263" fill="#94a3b8" fontSize="10" textAnchor="middle">
                  Feature x (Blue = Actual y | Orange = Predicted ŷ | Red Dashed = Residual)
                </text>
              </svg>
            </div>

            <div className="bg-[#08080A] border border-white/10 rounded-xl p-4">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-white">2. Cost Function Bowl J(m) at b = {lrB.toFixed(2)}</span>
                <span className="text-xs font-mono tabular-nums text-[#F2542D]">
                  Iter #{lrHistory.length} • MSE = {lrMetrics.mse.toFixed(3)}
                </span>
              </div>
              <svg viewBox="0 0 420 270" className="w-full h-auto">
                <line x1="42" y1="240" x2="398" y2="240" stroke="#334155" strokeWidth="1.5" />
                <line x1="42" y1="25" x2="42" y2="240" stroke="#334155" strokeWidth="1.5" />
                {(() => {
                  const n = lrPts.length;
                  const curvePts = Array.from({ length: 61 }, (_, idx) => {
                    const mVal = -0.5 + idx * 0.05;
                    const cost = lrPts.reduce((s, p) => s + (p.y - (mVal * p.x + lrB)) ** 2, 0) / n;
                    return { mVal, cost };
                  });
                  const maxC = Math.max(25, ...curvePts.map((c) => c.cost), lrMetrics.mse);
                  const mapM = (mVal: number) => 42 + ((mVal + 0.5) / 3.0) * 356;
                  const mapC = (c: number) => 240 - (Math.min(maxC, c) / maxC) * 205;
                  const curX = mapM(lrM);
                  const curY = mapC(lrMetrics.mse);

                  return (
                    <>
                      <polyline
                        fill="none"
                        stroke="#818cf8"
                        strokeWidth="2.5"
                        points={curvePts.map((pt) => `${mapM(pt.mVal)},${mapC(pt.cost)}`).join(' ')}
                      />
                      {/* Gradient descent history dots */}
                      {lrHistory.map((h, hi) => (
                        <circle
                          key={hi}
                          cx={mapM(h.m)}
                          cy={mapC(h.mse)}
                          r="3.2"
                          fill="#f59e0b"
                          opacity="0.7"
                        />
                      ))}
                      {/* Tangent slope bar at current m */}
                      <line
                        x1={curX - 30}
                        y1={curY + (lrMetrics.gradM * 0.25) * 4}
                        x2={curX + 30}
                        y2={curY - (lrMetrics.gradM * 0.25) * 4}
                        stroke="#10b981"
                        strokeWidth="2"
                      />
                      {/* Active ball */}
                      <circle cx={curX} cy={curY} r="7" fill="#F2542D" stroke="#fff" strokeWidth="2" />
                      <text x="220" y="260" fill="#94a3b8" fontSize="10" textAnchor="middle">
                        Slope Parameter m ∈ [-0.5, 2.5] (Exact Optimum m* = {lrMetrics.optM.toFixed(2)})
                      </text>
                    </>
                  );
                })()}
              </svg>
            </div>
          </div>

          {/* Sliders + Error Formulas */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-5 bg-[#08080A] border border-white/10 rounded-xl p-4 space-y-3">
              <div className="text-xs font-semibold text-white">Manual Parameter &amp; Step Controls</div>
              <label className="block text-xs text-slate-300 space-y-1">
                <span className="flex justify-between">
                  <span>Slope m</span>
                  <span className="font-mono tabular-nums text-sky-400">{lrM.toFixed(3)}</span>
                </span>
                <input
                  type="range"
                  min="-0.5"
                  max="2.5"
                  step="0.02"
                  value={lrM}
                  onChange={(e) => {
                    setLrPlaying(false);
                    setLrM(Number(e.target.value));
                  }}
                  className="w-full accent-[#F2542D]"
                />
              </label>
              <label className="block text-xs text-slate-300 space-y-1">
                <span className="flex justify-between">
                  <span>Intercept b</span>
                  <span className="font-mono tabular-nums text-sky-400">{lrB.toFixed(3)}</span>
                </span>
                <input
                  type="range"
                  min="-2.0"
                  max="5.0"
                  step="0.05"
                  value={lrB}
                  onChange={(e) => {
                    setLrPlaying(false);
                    setLrB(Number(e.target.value));
                  }}
                  className="w-full accent-[#F2542D]"
                />
              </label>
              <label className="block text-xs text-slate-300 space-y-1">
                <span className="flex justify-between">
                  <span>Learning Rate α</span>
                  <span className="font-mono tabular-nums text-amber-300">{lrAlpha.toFixed(3)}</span>
                </span>
                <input
                  type="range"
                  min="0.005"
                  max="0.065"
                  step="0.005"
                  value={lrAlpha}
                  onChange={(e) => setLrAlpha(Number(e.target.value))}
                  className="w-full accent-sky-400"
                />
              </label>

              <div className="p-3 rounded-lg bg-[#121216] border border-white/10 text-xs font-mono tabular-nums space-y-1">
                <div className="text-slate-400 font-sans">Gradient Update Rules:</div>
                <div className="text-emerald-300">∂J/∂m = {lrMetrics.gradM.toFixed(4)} → Δm = {(-lrAlpha * lrMetrics.gradM).toFixed(4)}</div>
                <div className="text-emerald-300">∂J/∂b = {lrMetrics.gradB.toFixed(4)} → Δb = {(-lrAlpha * lrMetrics.gradB).toFixed(4)}</div>
                <div className="pt-1 border-t border-white/10 text-white">
                  MSE = {lrMetrics.mse.toFixed(4)} | RMSE = {lrMetrics.rmse.toFixed(4)} | MAE = {lrMetrics.mae.toFixed(4)}
                </div>
              </div>
            </div>

            {/* Live Point-by-Point Residual & MSE Calculation Table */}
            <div className="lg:col-span-7 bg-[#08080A] border border-white/10 rounded-xl p-4 overflow-x-auto">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-white">Live Point-by-Point Residual &amp; MSE Table</span>
                <span className="text-xs font-mono tabular-nums text-[#F2542D]">
                  J(m,b) = {lrMetrics.sumSq.toFixed(3)} / {lrPts.length} = {lrMetrics.mse.toFixed(4)}
                </span>
              </div>
              <table className="w-full text-xs font-mono tabular-nums text-left">
                <thead className="text-slate-400 border-b border-white/10">
                  <tr>
                    <th className="py-1.5 pr-3">xᵢ</th>
                    <th className="py-1.5 pr-3">Actual yᵢ</th>
                    <th className="py-1.5 pr-3">Predicted ŷᵢ</th>
                    <th className="py-1.5 pr-3">Residual (yᵢ − ŷᵢ)</th>
                    <th className="py-1.5">Squared Error (eᵢ²)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5 text-slate-200">
                  {lrMetrics.rows.map((r, i) => (
                    <tr key={i}>
                      <td className="py-1.5 pr-3">{r.x.toFixed(1)}</td>
                      <td className="py-1.5 pr-3 text-sky-300">{r.y.toFixed(2)}</td>
                      <td className="py-1.5 pr-3 text-amber-300">{r.yHat.toFixed(3)}</td>
                      <td className={`py-1.5 pr-3 ${r.err >= 0 ? 'text-emerald-300' : 'text-rose-300'}`}>
                        {r.err >= 0 ? '+' : ''}{r.err.toFixed(3)}
                      </td>
                      <td className="py-1.5 text-white">{r.sqErr.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* ==================== 2. LOGISTIC REGRESSION (BINARY CROSS-ENTROPY) ==================== */}
      {tab === 'logistic' && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 bg-[#08080A] border border-white/10 rounded-xl p-4">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setLogPlaying((p) => !p)}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold rounded-lg bg-[#F2542D] text-white hover:bg-[#e04722] cursor-pointer"
              >
                {logPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                {logPlaying ? 'Pause GD' : 'Minimize Log Loss'}
              </button>
              <button
                type="button"
                onClick={() => {
                  setLogPlaying(false);
                  stepLogisticGD();
                }}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-white/15 text-slate-200 hover:bg-white/5 cursor-pointer"
              >
                Next GD Step
                <SkipForward className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={resetLogisticGD}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-white/15 text-slate-300 hover:text-white hover:bg-white/5 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset
              </button>
            </div>
            <div className="text-xs font-mono tabular-nums text-emerald-300">
              Binary Cross-Entropy J(w,b) = {logMetrics.logLoss.toFixed(4)} | Accuracy = {(logMetrics.acc * 100).toFixed(0)}%
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-[#08080A] border border-white/10 rounded-xl p-4">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-white">1. Sigmoid Probability p̂ = σ({logW.toFixed(2)}x {logB >= 0 ? '+' : ''}{logB.toFixed(2)})</span>
              </div>
              <svg viewBox="0 0 420 260" className="w-full h-auto">
                <line x1="42" y1="225" x2="398" y2="225" stroke="#334155" strokeWidth="1.5" />
                <line x1="42" y1="25" x2="42" y2="225" stroke="#334155" strokeWidth="1.5" />
                <line x1="42" y1="125" x2="398" y2="125" stroke="#475569" strokeDasharray="4 4" />
                <polyline
                  fill="none"
                  stroke="#F2542D"
                  strokeWidth="2.8"
                  points={Array.from({ length: 65 }, (_, i) => {
                    const x = 0.5 + i * 0.1;
                    const p = logMetrics.sigmoid(logW * x + logB);
                    return `${42 + (x / 7.2) * 356},${225 - p * 200}`;
                  }).join(' ')}
                />
                {logMetrics.rows.map((r, i) => {
                  const cx = 42 + (r.x / 7.2) * 356;
                  const cy = 225 - r.y * 200;
                  const py = 225 - r.prob * 200;
                  return (
                    <g key={i}>
                      <line x1={cx} y1={cy} x2={cx} y2={py} stroke="#f43f5e" strokeDasharray="3 3" strokeWidth="1.2" />
                      <circle cx={cx} cy={cy} r="5.5" fill={r.y === 1 ? '#10b981' : '#38bdf8'} stroke="#08080A" strokeWidth="1.5" />
                    </g>
                  );
                })}
                <text x="220" y="248" fill="#94a3b8" fontSize="10" textAnchor="middle">
                  Feature x (Blue = Class 0 | Green = Class 1 | Dashed = Probability Error |y − p̂|)
                </text>
              </svg>
            </div>

            <div className="bg-[#08080A] border border-white/10 rounded-xl p-4">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-white">2. Convex Log Loss Curve J(w) at b = {logB.toFixed(2)}</span>
                <span className="text-xs font-mono tabular-nums text-[#F2542D]">Iter #{logHistory.length}</span>
              </div>
              <svg viewBox="0 0 420 260" className="w-full h-auto">
                <line x1="42" y1="225" x2="398" y2="225" stroke="#334155" strokeWidth="1.5" />
                <line x1="42" y1="25" x2="42" y2="225" stroke="#334155" strokeWidth="1.5" />
                {(() => {
                  const curve = Array.from({ length: 50 }, (_, i) => {
                    const wVal = -0.5 + i * 0.08;
                    const c =
                      LOGISTIC_DATA.reduce((s, p) => {
                        const pr = Math.max(1e-6, Math.min(1 - 1e-6, logMetrics.sigmoid(wVal * p.x + logB)));
                        return s - (p.y * Math.log(pr) + (1 - p.y) * Math.log(1 - pr));
                      }, 0) / LOGISTIC_DATA.length;
                    return { wVal, c };
                  });
                  const maxC = Math.max(2.5, ...curve.map((pt) => pt.c));
                  const mx = (w: number) => 42 + ((w + 0.5) / 4.0) * 356;
                  const my = (c: number) => 225 - (Math.min(maxC, c) / maxC) * 195;
                  return (
                    <>
                      <polyline
                        fill="none"
                        stroke="#38bdf8"
                        strokeWidth="2.5"
                        points={curve.map((pt) => `${mx(pt.wVal)},${my(pt.c)}`).join(' ')}
                      />
                      {logHistory.map((h, i) => (
                        <circle key={i} cx={mx(h.w)} cy={my(h.loss)} r="3.2" fill="#f59e0b" opacity="0.75" />
                      ))}
                      <circle cx={mx(logW)} cy={my(logMetrics.logLoss)} r="7" fill="#F2542D" stroke="#fff" strokeWidth="2" />
                      <text x="220" y="248" fill="#94a3b8" fontSize="10" textAnchor="middle">
                        Weight w ∈ [-0.5, 3.5] (Notice: Convex Bowl — Guaranteed Single Global Minimum!)
                      </text>
                    </>
                  );
                })()}
              </svg>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-5 bg-[#08080A] border border-white/10 rounded-xl p-4 space-y-3">
              <label className="block text-xs text-slate-300 space-y-1">
                <span className="flex justify-between"><span>Weight w</span><span className="font-mono text-sky-400">{logW.toFixed(3)}</span></span>
                <input type="range" min="-0.5" max="3.5" step="0.05" value={logW} onChange={(e) => { setLogPlaying(false); setLogW(Number(e.target.value)); }} className="w-full accent-[#F2542D]" />
              </label>
              <label className="block text-xs text-slate-300 space-y-1">
                <span className="flex justify-between"><span>Bias b</span><span className="font-mono text-sky-400">{logB.toFixed(3)}</span></span>
                <input type="range" min="-9.0" max="2.0" step="0.1" value={logB} onChange={(e) => { setLogPlaying(false); setLogB(Number(e.target.value)); }} className="w-full accent-[#F2542D]" />
              </label>
              <label className="block text-xs text-slate-300 space-y-1">
                <span className="flex justify-between"><span>Learning Rate α</span><span className="font-mono text-amber-300">{logAlpha.toFixed(2)}</span></span>
                <input type="range" min="0.05" max="0.6" step="0.05" value={logAlpha} onChange={(e) => setLogAlpha(Number(e.target.value))} className="w-full accent-sky-400" />
              </label>
              <div className="p-3 rounded-lg bg-[#121216] border border-white/10 text-xs font-mono tabular-nums space-y-1">
                <div className="text-emerald-300">∂J/∂w = (1/n)Σ(p̂ − y)x = {logMetrics.gradW.toFixed(4)}</div>
                <div className="text-emerald-300">∂J/∂b = (1/n)Σ(p̂ − y) = {logMetrics.gradB.toFixed(4)}</div>
              </div>
            </div>

            <div className="lg:col-span-7 bg-[#08080A] border border-white/10 rounded-xl p-4 overflow-x-auto max-h-64 overflow-y-auto">
              <table className="w-full text-xs font-mono tabular-nums text-left">
                <thead className="text-slate-400 border-b border-white/10">
                  <tr>
                    <th className="py-1.5 pr-3">xᵢ</th>
                    <th className="py-1.5 pr-3">yᵢ</th>
                    <th className="py-1.5 pr-3">z = wx+b</th>
                    <th className="py-1.5 pr-3">p̂ = σ(z)</th>
                    <th className="py-1.5">−[y ln p̂ + (1−y) ln(1−p̂)]</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5 text-slate-200">
                  {logMetrics.rows.map((r, i) => (
                    <tr key={i}>
                      <td className="py-1 pr-3">{r.x.toFixed(1)}</td>
                      <td className="py-1 pr-3">{r.y}</td>
                      <td className="py-1 pr-3 text-slate-400">{r.z.toFixed(2)}</td>
                      <td className="py-1 pr-3 text-sky-300">{r.prob.toFixed(3)}</td>
                      <td className="py-1 text-rose-300">{r.loss.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* ==================== 3. RIDGE (L2 REGULARIZATION) ==================== */}
      {tab === 'ridge' && (
        <div className="space-y-4">
          <div className="bg-[#08080A] border border-white/10 rounded-xl p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <label className="flex-1 text-xs text-slate-300 space-y-1.5">
              <div className="flex justify-between">
                <span className="font-semibold text-white">L2 Penalty Strength λ = {ridgeLambda.toFixed(1)}</span>
                <span className="font-mono text-[#F2542D]">J_Ridge(w) = MSE(w) + λ(w₁² + w₂²)</span>
              </div>
              <input
                type="range"
                min="0"
                max="15"
                step="0.5"
                value={ridgeLambda}
                onChange={(e) => setRidgeLambda(Number(e.target.value))}
                className="w-full accent-[#F2542D]"
              />
            </label>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-[#08080A] border border-white/10 rounded-xl p-4">
              <div className="text-xs font-semibold text-white mb-2">1. Objective Breakdown across w₁ (fixing w₂ = {ridgeCalc.curr.w2.toFixed(2)})</div>
              <svg viewBox="0 0 420 240" className="w-full h-auto">
                <line x1="42" y1="210" x2="398" y2="210" stroke="#334155" strokeWidth="1.5" />
                <line x1="42" y1="20" x2="42" y2="210" stroke="#334155" strokeWidth="1.5" />
                {(() => {
                  const pts = Array.from({ length: 50 }, (_, i) => {
                    const w1 = -1 + i * 0.08;
                    const mse =
                      RIDGE_DATA.reduce((s, r) => s + (r.y - (w1 * r.x1 + ridgeCalc.curr.w2 * r.x2)) ** 2, 0) /
                      RIDGE_DATA.length;
                    const pen = ridgeLambda * (w1 * w1 + ridgeCalc.curr.w2 * ridgeCalc.curr.w2);
                    return { w1, mse, pen, tot: mse + pen };
                  });
                  const maxV = Math.max(12, ...pts.map((p) => p.tot));
                  const mx = (w: number) => 42 + ((w + 1) / 4.0) * 356;
                  const my = (v: number) => 210 - (Math.min(maxV, v) / maxV) * 180;
                  return (
                    <>
                      <polyline fill="none" stroke="#38bdf8" strokeWidth="2" strokeDasharray="4 3" points={pts.map((p) => `${mx(p.w1)},${my(p.mse)}`).join(' ')} />
                      <polyline fill="none" stroke="#f59e0b" strokeWidth="2" strokeDasharray="2 3" points={pts.map((p) => `${mx(p.w1)},${my(p.pen)}`).join(' ')} />
                      <polyline fill="none" stroke="#F2542D" strokeWidth="2.8" points={pts.map((p) => `${mx(p.w1)},${my(p.tot)}`).join(' ')} />
                      <circle cx={mx(ridgeCalc.curr.w1)} cy={my(ridgeCalc.curr.total)} r="6.5" fill="#10b981" stroke="#fff" strokeWidth="2" />
                      <text x="220" y="232" fill="#94a3b8" fontSize="10" textAnchor="middle">
                        Blue Dashed = MSE | Amber = λ‖w‖₂² | Coral Solid = Total Ridge Cost
                      </text>
                    </>
                  );
                })()}
              </svg>
            </div>

            <div className="bg-[#08080A] border border-white/10 rounded-xl p-4 space-y-4">
              <div className="text-xs font-semibold text-white">2. Smooth L2 Weight Shrinkage (Correlated Features)</div>
              <div className="space-y-3 text-xs font-mono tabular-nums">
                {[
                  { name: 'w₁ (Feature 1)', ols: ridgeCalc.ols.w1, cur: ridgeCalc.curr.w1 },
                  { name: 'w₂ (Correlated Feature 2)', ols: ridgeCalc.ols.w2, cur: ridgeCalc.curr.w2 },
                ].map((bar) => (
                  <div key={bar.name} className="space-y-1">
                    <div className="flex justify-between text-slate-300">
                      <span>{bar.name}</span>
                      <span>OLS: {bar.ols.toFixed(3)} → Ridge: <strong className="text-emerald-300">{bar.cur.toFixed(3)}</strong></span>
                    </div>
                    <div className="h-3 bg-white/5 rounded overflow-hidden relative">
                      <div
                        className="h-full bg-[#F2542D] rounded transition-all"
                        style={{ width: `${Math.min(100, Math.abs(bar.cur) * 35)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
              <div className="p-3 rounded-lg bg-[#121216] border border-white/10 text-xs font-mono tabular-nums space-y-1 text-slate-200">
                <div>MSE Error: {ridgeCalc.curr.mse.toFixed(4)}</div>
                <div>L2 Penalty λ(w₁² + w₂²): {ridgeCalc.curr.l2Penalty.toFixed(4)}</div>
                <div className="text-[#F2542D] font-semibold">Total Ridge Cost: {ridgeCalc.curr.total.toFixed(4)}</div>
                <p className="font-sans text-slate-400 pt-1">
                  Notice how Ridge shrinks both correlated weights smoothly toward zero without setting them to exact zero.
                </p>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ==================== 4. LASSO (L1 REGULARIZATION) ==================== */}
      {tab === 'lasso' && (
        <div className="space-y-4">
          <div className="bg-[#08080A] border border-white/10 rounded-xl p-4">
            <label className="block text-xs text-slate-300 space-y-1.5">
              <div className="flex justify-between">
                <span className="font-semibold text-white">L1 Penalty Strength λ = {lassoLambda.toFixed(2)}</span>
                <span className="font-mono text-[#F2542D]">J_Lasso(w) = MSE(w) + λ(|w₁| + |w₂|)</span>
              </div>
              <input
                type="range"
                min="0"
                max="3.0"
                step="0.1"
                value={lassoLambda}
                onChange={(e) => setLassoLambda(Number(e.target.value))}
                className="w-full accent-[#F2542D]"
              />
            </label>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-[#08080A] border border-white/10 rounded-xl p-4">
              <div className="text-xs font-semibold text-white mb-2">1. Sharp V-Shaped L1 Kink on Noisy Weight w₂</div>
              <svg viewBox="0 0 420 240" className="w-full h-auto">
                <line x1="42" y1="210" x2="398" y2="210" stroke="#334155" strokeWidth="1.5" />
                <line x1="220" y1="20" x2="220" y2="210" stroke="#475569" strokeDasharray="3 3" />
                {(() => {
                  const pts = Array.from({ length: 61 }, (_, i) => {
                    const w2 = -1.5 + i * 0.05;
                    const mse =
                      LASSO_DATA.reduce((s, r) => s + (r.y - (lassoCalc.curr.w1 * r.x1 + w2 * r.x2)) ** 2, 0) /
                      LASSO_DATA.length;
                    const pen = lassoLambda * (Math.abs(lassoCalc.curr.w1) + Math.abs(w2));
                    return { w2, mse, pen, tot: mse + pen };
                  });
                  const maxV = Math.max(8, ...pts.map((p) => p.tot));
                  const mx = (w: number) => 42 + ((w + 1.5) / 3.0) * 356;
                  const my = (v: number) => 210 - (Math.min(maxV, v) / maxV) * 180;
                  return (
                    <>
                      <polyline fill="none" stroke="#38bdf8" strokeWidth="2" strokeDasharray="4 3" points={pts.map((p) => `${mx(p.w2)},${my(p.mse)}`).join(' ')} />
                      <polyline fill="none" stroke="#f59e0b" strokeWidth="2" strokeDasharray="2 3" points={pts.map((p) => `${mx(p.w2)},${my(p.pen)}`).join(' ')} />
                      <polyline fill="none" stroke="#F2542D" strokeWidth="2.8" points={pts.map((p) => `${mx(p.w2)},${my(p.tot)}`).join(' ')} />
                      <circle cx={mx(lassoCalc.curr.w2)} cy={my(lassoCalc.curr.total)} r="6.5" fill="#10b981" stroke="#fff" strokeWidth="2" />
                      <text x="220" y="232" fill="#94a3b8" fontSize="10" textAnchor="middle">
                        Noisy Weight w₂ ∈ [-1.5, +1.5] (Center line w₂ = 0: Sharp V-corner traps weak features at exact 0!)
                      </text>
                    </>
                  );
                })()}
              </svg>
            </div>

            <div className="bg-[#08080A] border border-white/10 rounded-xl p-4 space-y-4">
              <div className="text-xs font-semibold text-white">2. Automatic Feature Selection (L1 Sparsity)</div>
              <div className="space-y-3 text-xs font-mono tabular-nums">
                {[
                  { name: 'w₁ (Strong Signal Feature)', ols: lassoCalc.ols.w1, cur: lassoCalc.curr.w1 },
                  { name: 'w₂ (Irrelevant Noise Feature)', ols: lassoCalc.ols.w2, cur: lassoCalc.curr.w2 },
                ].map((bar) => (
                  <div key={bar.name} className="space-y-1">
                    <div className="flex justify-between text-slate-300">
                      <span>{bar.name}</span>
                      <span>
                        OLS: {bar.ols.toFixed(3)} → Lasso:{' '}
                        <strong className={Math.abs(bar.cur) < 1e-6 ? 'text-[#F2542D]' : 'text-emerald-300'}>
                          {bar.cur.toFixed(3)} {Math.abs(bar.cur) < 1e-6 ? '(DROPPED TO 0!)' : ''}
                        </strong>
                      </span>
                    </div>
                    <div className="h-3 bg-white/5 rounded overflow-hidden">
                      <div
                        className={`h-full rounded transition-all ${Math.abs(bar.cur) < 1e-6 ? 'bg-slate-600' : 'bg-emerald-400'}`}
                        style={{ width: `${Math.min(100, Math.abs(bar.cur) * 40)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              <div className="p-3 rounded-lg bg-[#121216] border border-white/10 text-xs font-mono tabular-nums space-y-1 text-slate-200">
                <div>MSE Error: {lassoCalc.curr.mse.toFixed(4)}</div>
                <div>L1 Penalty λ(|w₁| + |w₂|): {lassoCalc.curr.l1Penalty.toFixed(4)}</div>
                <div className="text-[#F2542D] font-semibold">Total Lasso Cost: {lassoCalc.curr.total.toFixed(4)}</div>
                <p className="font-sans text-slate-400 pt-1">
                  Increase λ past ~0.3 and watch Soft Thresholding snap the irrelevant noise feature w₂ to exact 0.000!
                </p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
