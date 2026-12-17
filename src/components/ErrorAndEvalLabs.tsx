import { useState } from 'react';
import { DatasetSession } from '../hooks/useDatasetSession';
import { runPCA } from '../utils/mlAlgorithms';
import { InteractiveChartFrame } from './InteractiveChartFrame';
import { MathFormula } from './MathFormula';

interface ErrorAndEvalLabsProps {
  session: DatasetSession;
}

const CLUSTER_COLORS = ['#38bdf8', '#F2542D', '#10b981', '#f59e0b', '#a855f7'];

function buildHistogram(values: number[], bins = 6) {
  if (values.length === 0) return [];
  const min = Math.min(...values);
  const max = Math.max(...values);
  const width = (max - min || 1) / bins;
  const counts = Array(bins).fill(0);
  values.forEach((v) => {
    const idx = Math.min(bins - 1, Math.floor((v - min) / width));
    counts[idx]++;
  });
  const maxC = Math.max(...counts, 1);
  return counts.map((count, i) => ({
    label: `${(min + i * width).toFixed(1)}..${(min + (i + 1) * width).toFixed(1)}`,
    count,
    pct: (count / maxC) * 100,
  }));
}

export function ErrorAndEvalLabs({ session }: ErrorAndEvalLabsProps) {
  const {
    effectiveTask,
    targetCol,
    trainedResults,
    evalModel,
    evalModelDiagnostics,
    activeEvalModelIdx,
    setActiveEvalModelIdx,
    kmeansK,
    matrices,
  } = session;

  const [hoverPointIdx, setHoverPointIdx] = useState<number | null>(null);
  const [hoverRocIdx, setHoverRocIdx] = useState<number | null>(null);
  const [hoverPrIdx, setHoverPrIdx] = useState<number | null>(null);
  const [hoverCmCell, setHoverCmCell] = useState<{ actual: string; pred: string; count: number; pct: number } | null>(null);
  const [hoverLcIdx, setHoverLcIdx] = useState<number | null>(null);
  const [hoverFeatIdx, setHoverFeatIdx] = useState<number | null>(null);

  if (!evalModel) {
    return (
      <div className="p-5 rounded-xl bg-[#08080A] border border-white/10 text-sm text-slate-300">
        Select Input Features (X), Target (y) if supervised, and run at least one compatible model to view error calculations and diagnostic graphs.
      </div>
    );
  }

  const renderFeatureImportanceCard = () => {
    const items = evalModelDiagnostics.featureImportances.slice(0, 10);
    if (items.length === 0) return null;
    const maxPct = Math.max(1, ...items.map((x) => x.importancePct));
    return (
      <InteractiveChartFrame
        title="12. Permutation Feature Importance (Test Split)"
        subtitle={`Score drop when shuffling each feature on held-out Test data (${evalModel.name})`}
        fileNameSlug={`feature_importance_${evalModel.name}`}
      >
        <div className="space-y-1.5">
          <svg viewBox="0 0 460 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
            {items.map((item, idx) => {
              const y = 14 + idx * 19;
              const barW = Math.max(4, (item.importancePct / maxPct) * 240);
              const active = hoverFeatIdx === idx;
              return (
                <g
                  key={item.feature}
                  onMouseEnter={() => setHoverFeatIdx(idx)}
                  onMouseLeave={() => setHoverFeatIdx(null)}
                  className="cursor-pointer"
                >
                  <text x="8" y={y + 11} fill={active ? '#fff' : '#cbd5e1'} fontSize="9.5" fontFamily="monospace">
                    {item.feature.slice(0, 18)}
                  </text>
                  <rect x="148" y={y + 2} width="245" height="12" rx="2" fill="rgba(255,255,255,0.04)" />
                  <rect x="148" y={y + 2} width={barW} height="12" rx="2" fill={active ? '#34d399' : '#10b981'} />
                  <text x="450" y={y + 11} fill="#a7f3d0" fontSize="9.5" textAnchor="end" fontFamily="monospace">
                    {item.importancePct.toFixed(1)}%
                  </text>
                </g>
              );
            })}
            <text x="230" y="212" fill="#94a3b8" fontSize="8.5" textAnchor="middle">
              Normalized Permutation Importance (%)
            </text>
          </svg>
          {hoverFeatIdx !== null && items[hoverFeatIdx] && (
            <div className="text-[11px] font-mono text-emerald-200 bg-[#121216] border border-emerald-500/30 rounded px-2.5 py-1">
              {items[hoverFeatIdx].feature}: Importance {items[hoverFeatIdx].importancePct.toFixed(1)}% (Score drop = {items[hoverFeatIdx].rawDrop.toFixed(4)})
            </div>
          )}
        </div>
      </InteractiveChartFrame>
    );
  };

  const renderLearningCurveCard = (metricLabel: string) => {
    const pts = evalModelDiagnostics.learningCurve;
    if (pts.length < 2) return null;
    const allScores = pts.flatMap((p) => [p.trainScore, p.testScore]);
    const minS = Math.min(0, ...allScores);
    const maxS = Math.max(1, ...allScores);
    const mx = (i: number) => 46 + (i / Math.max(1, pts.length - 1)) * 370;
    const my = (s: number) => 176 - ((s - minS) / (maxS - minS || 1)) * 144;
    return (
      <InteractiveChartFrame
        title={`15. Learning Curve (${metricLabel} vs Training Size)`}
        subtitle={`Real Train vs Held-out Test generalization across 25% → 100% of Train rows`}
        fileNameSlug={`learning_curve_${evalModel.name}`}
        legend={[
          { label: `Train ${metricLabel}`, color: '#38bdf8' },
          { label: `Test ${metricLabel}`, color: '#F2542D' },
        ]}
      >
        <div className="space-y-1.5">
          <svg viewBox="0 0 460 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
            <line x1="46" y1="176" x2="424" y2="176" stroke="#334155" />
            <line x1="46" y1="22" x2="46" y2="176" stroke="#334155" />
            <text x="38" y="32" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">{maxS.toFixed(2)}</text>
            <text x="38" y="176" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">{minS.toFixed(2)}</text>
            <polyline
              fill="none"
              stroke="#38bdf8"
              strokeWidth="2.4"
              points={pts.map((p, i) => `${mx(i)},${my(p.trainScore)}`).join(' ')}
            />
            <polyline
              fill="none"
              stroke="#F2542D"
              strokeWidth="2.4"
              points={pts.map((p, i) => `${mx(i)},${my(p.testScore)}`).join(' ')}
            />
            {pts.map((p, i) => (
              <g
                key={p.fractionPct}
                onMouseEnter={() => setHoverLcIdx(i)}
                onMouseLeave={() => setHoverLcIdx(null)}
                className="cursor-pointer"
              >
                <circle cx={mx(i)} cy={my(p.trainScore)} r={hoverLcIdx === i ? 6 : 4} fill="#38bdf8" stroke="#08080A" />
                <circle cx={mx(i)} cy={my(p.testScore)} r={hoverLcIdx === i ? 6 : 4} fill="#F2542D" stroke="#08080A" />
                <text x={mx(i)} y="192" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="middle">
                  {p.trainSize} ({p.fractionPct}%)
                </text>
              </g>
            ))}
            <text x="235" y="211" fill="#cbd5e1" fontSize="9" textAnchor="middle">
              Training Samples Used
            </text>
          </svg>
          {hoverLcIdx !== null && pts[hoverLcIdx] && (
            <div className="text-[11px] font-mono text-sky-200 bg-[#121216] border border-sky-500/30 rounded px-2.5 py-1">
              Train Size {pts[hoverLcIdx].trainSize} ({pts[hoverLcIdx].fractionPct}%): Train {metricLabel}={pts[hoverLcIdx].trainScore.toFixed(4)} | Test {metricLabel}={pts[hoverLcIdx].testScore.toFixed(4)}
            </div>
          )}
        </div>
      </InteractiveChartFrame>
    );
  };

  // ===================== REGRESSION ERROR CALCULATION LAB =====================
  if (effectiveTask === 'regression' && evalModel.regMetrics && evalModel.yTrueNumeric) {
    const yt = evalModel.yTrueNumeric;
    const yp = evalModel.predictions.map(Number);
    const n = yt.length;
    const residuals = yt.map((y, i) => y - yp[i]);
    const absErrors = residuals.map((e) => Math.abs(e));
    const sqErrors = residuals.map((e) => e * e);
    const sse = sqErrors.reduce((a, b) => a + b, 0);
    const sae = absErrors.reduce((a, b) => a + b, 0);
    const meanY = yt.reduce((a, b) => a + b, 0) / Math.max(1, n);
    const sst = yt.reduce((s, y) => s + (y - meanY) ** 2, 0);

    const resHist = buildHistogram(residuals, 6);
    const absHist = buildHistogram(absErrors, 6);

    return (
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="font-display text-lg font-bold text-white">
              Regression Error Calculation Lab — {evalModel.name}
            </h3>
            <p className="text-xs text-slate-300">
              Every residual, squared error, feature importance, and learning curve is computed directly from your {n} held-out test rows ({targetCol}).
            </p>
          </div>
          <select
            value={activeEvalModelIdx}
            onChange={(e) => setActiveEvalModelIdx(Number(e.target.value))}
            className="px-3 py-2 rounded-lg bg-[#08080A] border border-white/15 text-xs text-white"
          >
            {trainedResults.map((r, i) => (
              <option key={r.name} value={i}>{r.name}</option>
            ))}
          </select>
        </div>

        {/* Exact Formula + Step-by-Step Numeric Substitution Cards */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-2">
            <div className="text-xs text-slate-400">SSE (Sum of Squared Errors)</div>
            <div className="text-xl font-mono tabular-nums font-bold text-white">{sse.toFixed(3)}</div>
            <MathFormula latex={`\\text{SSE} = \\sum_{i=1}^{${n}} (y_i - \\hat{y}_i)^2 = ${sse.toFixed(2)}`} />
          </div>

          <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-2">
            <div className="text-xs text-slate-400">MSE (Mean Squared Error)</div>
            <div className="text-xl font-mono tabular-nums font-bold text-amber-300">{evalModel.regMetrics.mse.toFixed(3)}</div>
            <MathFormula latex={`\\text{MSE} = \\frac{\\text{SSE}}{${n}} = \\frac{${sse.toFixed(2)}}{${n}} = ${evalModel.regMetrics.mse.toFixed(3)}`} />
          </div>

          <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-2">
            <div className="text-xs text-slate-400">RMSE (Root Mean Squared Error)</div>
            <div className="text-xl font-mono tabular-nums font-bold text-sky-400">{evalModel.regMetrics.rmse.toFixed(3)}</div>
            <MathFormula latex={`\\text{RMSE} = \\sqrt{${evalModel.regMetrics.mse.toFixed(3)}} = ${evalModel.regMetrics.rmse.toFixed(3)}`} />
          </div>

          <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-2">
            <div className="text-xs text-slate-400">MAE (Mean Absolute Error)</div>
            <div className="text-xl font-mono tabular-nums font-bold text-white">{evalModel.regMetrics.mae.toFixed(3)}</div>
            <MathFormula latex={`\\text{MAE} = \\frac{${sae.toFixed(2)}}{${n}} = ${evalModel.regMetrics.mae.toFixed(3)}`} />
          </div>

          <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-2">
            <div className="text-xs text-slate-400">R² Score (Variance Explained)</div>
            <div className="text-xl font-mono tabular-nums font-bold text-emerald-400">{evalModel.regMetrics.r2.toFixed(4)}</div>
            <MathFormula latex={`R^2 = 1 - \\frac{${sse.toFixed(2)}}{${sst.toFixed(2)}} = ${evalModel.regMetrics.r2.toFixed(4)}`} />
          </div>

          <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-2">
            <div className="text-xs text-slate-400">Adjusted R²</div>
            <div className="text-xl font-mono tabular-nums font-bold text-[#F2542D]">{evalModel.regMetrics.adjustedR2.toFixed(4)}</div>
            <MathFormula latex={`R_{adj}^2 = 1 - \\frac{(1 - R^2)(n-1)}{n-p-1} = ${evalModel.regMetrics.adjustedR2.toFixed(4)}`} />
          </div>
        </div>

        {/* Interactive SVG Regression Diagnostics Row 1 */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <InteractiveChartFrame
            title="14. Actual vs Predicted Scatter"
            subtitle="Dashed green line = perfect prediction (y = ŷ) · Hover any point"
            fileNameSlug={`actual_vs_predicted_${evalModel.name}`}
            legend={[
              { label: 'Test Predictions', color: '#38bdf8' },
              { label: 'Ideal Fit (y = ŷ)', color: '#10b981' },
            ]}
          >
            {(() => {
              const allV = [...yt, ...yp];
              const minV = Math.min(...allV);
              const maxV = Math.max(...allV);
              const span = maxV - minV || 1;
              const mx = (v: number) => 46 + ((v - minV) / span) * 370;
              const my = (v: number) => 180 - ((v - minV) / span) * 155;
              return (
                <div className="space-y-1.5">
                  <svg viewBox="0 0 460 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                    <line x1="46" y1="180" x2="424" y2="180" stroke="#334155" />
                    <line x1="46" y1="20" x2="46" y2="180" stroke="#334155" />
                    <line x1={mx(minV)} y1={my(minV)} x2={mx(maxV)} y2={my(maxV)} stroke="#10b981" strokeDasharray="4 3" strokeWidth="1.8" />
                    <text x="46" y="194" fill="#94a3b8" fontSize="8.5" fontFamily="monospace">{minV.toFixed(1)}</text>
                    <text x="416" y="194" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">{maxV.toFixed(1)}</text>
                    {yt.slice(0, 500).map((y, i) => (
                      <circle
                        key={i}
                        cx={mx(y)}
                        cy={my(yp[i])}
                        r={hoverPointIdx === i ? 6 : 4}
                        fill="#38bdf8"
                        opacity="0.88"
                        stroke={hoverPointIdx === i ? '#fff' : '#08080A'}
                        onMouseEnter={() => setHoverPointIdx(i)}
                        onMouseLeave={() => setHoverPointIdx(null)}
                        className="cursor-pointer"
                      />
                    ))}
                    <text x="235" y="212" fill="#cbd5e1" fontSize="9" textAnchor="middle">
                      Actual {targetCol} (y) vs Predicted (ŷ)
                    </text>
                  </svg>
                  {hoverPointIdx !== null && yt[hoverPointIdx] !== undefined && (
                    <div className="text-[11px] font-mono text-sky-200 bg-[#121216] border border-sky-500/30 rounded px-2.5 py-1">
                      Test Row #{hoverPointIdx + 1}: Actual={yt[hoverPointIdx].toFixed(3)} | Predicted={yp[hoverPointIdx].toFixed(3)} | Residual={(yt[hoverPointIdx] - yp[hoverPointIdx]).toFixed(3)}
                    </div>
                  )}
                </div>
              );
            })()}
          </InteractiveChartFrame>

          <InteractiveChartFrame
            title="13. Residual Plot (e = y − ŷ)"
            subtitle="Healthy regression residuals scatter symmetrically around e = 0 · Hover any stem"
            fileNameSlug={`residual_plot_${evalModel.name}`}
            legend={[
              { label: 'Residuals (y − ŷ)', color: '#F2542D' },
              { label: 'Zero Error Line', color: '#10b981' },
            ]}
          >
            {(() => {
              const minP = Math.min(...yp);
              const maxP = Math.max(...yp);
              const maxAbs = Math.max(1e-3, ...residuals.map(Math.abs));
              const mx = (p: number) => 46 + ((p - minP) / (maxP - minP || 1)) * 370;
              const my = (r: number) => 100 - (r / maxAbs) * 74;
              return (
                <div className="space-y-1.5">
                  <svg viewBox="0 0 460 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                    <line x1="46" y1="100" x2="424" y2="100" stroke="#10b981" strokeDasharray="4 3" strokeWidth="1.5" />
                    <line x1="46" y1="20" x2="46" y2="180" stroke="#334155" />
                    <text x="40" y="30" fill="#94a3b8" fontSize="8" fontFamily="monospace" textAnchor="end">+{maxAbs.toFixed(1)}</text>
                    <text x="40" y="103" fill="#10b981" fontSize="8" fontFamily="monospace" textAnchor="end">0</text>
                    <text x="40" y="178" fill="#94a3b8" fontSize="8" fontFamily="monospace" textAnchor="end">-{maxAbs.toFixed(1)}</text>
                    {residuals.slice(0, 400).map((r, i) => (
                      <g
                        key={i}
                        onMouseEnter={() => setHoverPointIdx(i)}
                        onMouseLeave={() => setHoverPointIdx(null)}
                        className="cursor-pointer"
                      >
                        <line x1={mx(yp[i])} y1={100} x2={mx(yp[i])} y2={my(r)} stroke="#f43f5e" opacity="0.5" />
                        <circle cx={mx(yp[i])} cy={my(r)} r={hoverPointIdx === i ? 6 : 3.8} fill="#F2542D" stroke={hoverPointIdx === i ? '#fff' : '#08080A'} />
                      </g>
                    ))}
                    <text x="235" y="210" fill="#cbd5e1" fontSize="9" textAnchor="middle">
                      Predicted ŷ vs Residual (y − ŷ)
                    </text>
                  </svg>
                  {hoverPointIdx !== null && residuals[hoverPointIdx] !== undefined && (
                    <div className="text-[11px] font-mono text-rose-200 bg-[#121216] border border-rose-500/30 rounded px-2.5 py-1">
                      Test Row #{hoverPointIdx + 1}: ŷ={yp[hoverPointIdx].toFixed(3)} | Residual={residuals[hoverPointIdx].toFixed(3)} | Sq Error={sqErrors[hoverPointIdx].toFixed(3)}
                    </div>
                  )}
                </div>
              );
            })()}
          </InteractiveChartFrame>
        </div>

        {/* Row 2: Feature Importance & Learning Curve */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {renderFeatureImportanceCard()}
          {renderLearningCurveCard('R²')}
        </div>

        {/* Row 3: Cost Curve, Error Histograms & Model Comparison */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <InteractiveChartFrame
            title="Optimization Cost Function Curve"
            subtitle="Training loss reduction over optimization steps"
            fileNameSlug={`cost_curve_${evalModel.name}`}
          >
            <svg viewBox="0 0 320 185" className="w-full h-auto bg-[#121216] rounded border border-white/10">
              <line x1="34" y1="158" x2="296" y2="158" stroke="#334155" />
              <line x1="34" y1="16" x2="34" y2="158" stroke="#334155" />
              {evalModel.lossHistory && evalModel.lossHistory.length > 1 ? (() => {
                const lh = evalModel.lossHistory!;
                const minC = Math.min(...lh.map((p) => p.cost));
                const maxC = Math.max(minC + 1e-4, ...lh.map((p) => p.cost));
                const mx = (idx: number) => 36 + (idx / Math.max(1, lh.length - 1)) * 256;
                const my = (c: number) => 154 - ((c - minC) / (maxC - minC)) * 130;
                return (
                  <polyline
                    fill="none"
                    stroke="#F2542D"
                    strokeWidth="2.4"
                    points={lh.map((p, idx) => `${mx(idx)},${my(p.cost)}`).join(' ')}
                  />
                );
              })() : (
                <text x="165" y="92" fill="#94a3b8" fontSize="9.5" textAnchor="middle">
                  Non-parametric model (tree splits / KNN distance)
                </text>
              )}
              <text x="165" y="176" fill="#94a3b8" fontSize="8.5" textAnchor="middle">Step → Converged Cost</text>
            </svg>
          </InteractiveChartFrame>

          <InteractiveChartFrame
            title="Residual & Absolute Error Distribution"
            subtitle="Histogram of (y − ŷ) and |y − ŷ| across Test rows"
            fileNameSlug="residual_error_histogram"
          >
            <div className="space-y-3">
              <div className="space-y-1">
                <div className="text-[11px] font-semibold text-sky-300">Signed Residuals (y − ŷ)</div>
                {resHist.map((b) => (
                  <div key={b.label} className="flex items-center gap-2 text-[11px] font-mono tabular-nums">
                    <span className="w-20 text-slate-400 truncate">{b.label}</span>
                    <div className="flex-1 h-3 bg-white/5 rounded overflow-hidden">
                      <div className="h-full bg-sky-400 rounded" style={{ width: `${b.pct}%` }} />
                    </div>
                    <span className="w-6 text-right text-slate-200">{b.count}</span>
                  </div>
                ))}
              </div>
              <div className="space-y-1">
                <div className="text-[11px] font-semibold text-amber-300">Absolute Error |y − ŷ|</div>
                {absHist.map((b) => (
                  <div key={b.label} className="flex items-center gap-2 text-[11px] font-mono tabular-nums">
                    <span className="w-20 text-slate-400 truncate">{b.label}</span>
                    <div className="flex-1 h-3 bg-white/5 rounded overflow-hidden">
                      <div className="h-full bg-amber-400 rounded" style={{ width: `${b.pct}%` }} />
                    </div>
                    <span className="w-6 text-right text-slate-200">{b.count}</span>
                  </div>
                ))}
              </div>
            </div>
          </InteractiveChartFrame>

          <InteractiveChartFrame
            title="Squared Error (y − ŷ)² by Test Row"
            subtitle="Highlights high-leverage test errors that dominate RMSE"
            fileNameSlug="squared_error_bars"
          >
            <svg viewBox="0 0 320 185" className="w-full h-auto bg-[#121216] rounded border border-white/10">
              <line x1="25" y1="154" x2="296" y2="154" stroke="#334155" />
              {(() => {
                const slice = sqErrors.slice(0, 14);
                const maxSq = Math.max(1e-4, ...slice);
                const bw = Math.min(18, 250 / Math.max(1, slice.length));
                return slice.map((sq, i) => {
                  const h = (sq / maxSq) * 124;
                  return (
                    <rect
                      key={i}
                      x={28 + i * (bw + 4)}
                      y={154 - h}
                      width={bw}
                      height={h}
                      fill="#f43f5e"
                      rx="1.5"
                    />
                  );
                });
              })()}
              <text x="160" y="174" fill="#94a3b8" fontSize="8.5" textAnchor="middle">
                First {Math.min(14, sqErrors.length)} Test Rows
              </text>
            </svg>
          </InteractiveChartFrame>
        </div>

        {/* 16. Model Comparison Chart */}
        {trainedResults.length > 1 && (
          <InteractiveChartFrame
            title="16. Model Comparison Chart (Test RMSE & R² across Regressors)"
            subtitle="Shorter RMSE bar = lower error · Coral bar highlights active inspected model"
            fileNameSlug="regression_model_comparison"
          >
            {(() => {
              const maxRmse = Math.max(1e-4, ...trainedResults.map((r) => r.regMetrics?.rmse ?? 0));
              const h = Math.max(160, trainedResults.length * 24 + 26);
              return (
                <svg viewBox={`0 0 640 ${h}`} className="w-full h-auto bg-[#121216] rounded border border-white/10">
                  {trainedResults.map((r, idx) => {
                    const rmse = r.regMetrics?.rmse ?? 0;
                    const r2 = r.regMetrics?.r2 ?? 0;
                    const barW = Math.max(4, (rmse / maxRmse) * 280);
                    const y = 12 + idx * 24;
                    const active = idx === activeEvalModelIdx;
                    return (
                      <g key={r.name}>
                        <text x="10" y={y + 12} fill={active ? '#F2542D' : '#e2e8f0'} fontSize="10" fontWeight={active ? '700' : '400'} fontFamily="monospace">
                          {r.name.slice(0, 28)}
                        </text>
                        <rect x="215" y={y + 3} width="285" height="12" rx="2" fill="rgba(255,255,255,0.04)" />
                        <rect x="215" y={y + 3} width={barW} height="12" rx="2" fill={active ? '#F2542D' : '#10b981'} />
                        <text x="630" y={y + 12} fill="#cbd5e1" fontSize="9.5" textAnchor="end" fontFamily="monospace">
                          RMSE {rmse.toFixed(3)} · R² {r2.toFixed(3)}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              );
            })()}
          </InteractiveChartFrame>
        )}

        {/* Row-by-row exact substitution table */}
        <div className="p-4 rounded-xl bg-[#08080A] border border-white/10 overflow-x-auto space-y-2">
          <div className="text-xs font-semibold text-amber-400">
            Row-by-Row Error Calculation Table (Actual y, Predicted ŷ, Residual, |e|, e²)
          </div>
          <table className="w-full text-left text-xs font-mono tabular-nums">
            <thead>
              <tr className="border-b border-white/10 text-slate-400">
                <th className="py-2 pr-3">Test Row</th>
                <th className="py-2 pr-3">Actual y</th>
                <th className="py-2 pr-3">Predicted ŷ</th>
                <th className="py-2 pr-3">Residual (y − ŷ)</th>
                <th className="py-2 pr-3">Abs Error |y − ŷ|</th>
                <th className="py-2">Squared Error (y − ŷ)²</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5 text-slate-200">
              {yt.slice(0, 12).map((y, i) => (
                <tr key={i}>
                  <td className="py-1.5 pr-3">#{i + 1}</td>
                  <td className="py-1.5 pr-3">{y.toFixed(3)}</td>
                  <td className="py-1.5 pr-3 text-sky-300">{yp[i].toFixed(3)}</td>
                  <td className="py-1.5 pr-3">{residuals[i].toFixed(3)}</td>
                  <td className="py-1.5 pr-3">{absErrors[i].toFixed(3)}</td>
                  <td className="py-1.5 text-rose-300">{sqErrors[i].toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    );
  }

  // ===================== CLASSIFICATION EVALUATION LAB =====================
  if (effectiveTask === 'classification' && evalModel.clsMetrics) {
    const cm = evalModel.clsMetrics;
    const totalPredictions = Math.max(1, cm.confusionMatrix.flat().reduce((a, b) => a + b, 0));
    const maxCell = Math.max(1, ...cm.confusionMatrix.flat());

    return (
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="font-display text-lg font-bold text-white">
              Classification Evaluation Lab — {evalModel.name}
            </h3>
            <p className="text-xs text-slate-300">
              Confusion Matrix, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC, Feature Importance &amp; Learning Curve computed from Test split.
            </p>
          </div>
          <select
            value={activeEvalModelIdx}
            onChange={(e) => setActiveEvalModelIdx(Number(e.target.value))}
            className="px-3 py-2 rounded-lg bg-[#08080A] border border-white/15 text-xs text-white"
          >
            {trainedResults.map((r, i) => (
              <option key={r.name} value={i}>{r.name}</option>
            ))}
          </select>
        </div>

        {/* TP / TN / FP / FN & Core Metrics */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          {[
            ['Accuracy', `${(cm.accuracy * 100).toFixed(1)}%`],
            ['Precision', `${(cm.precision * 100).toFixed(1)}%`],
            ['Recall', `${(cm.recall * 100).toFixed(1)}%`],
            ['Specificity', `${(cm.specificity * 100).toFixed(1)}%`],
            ['F1 Score', `${(cm.f1 * 100).toFixed(1)}%`],
            ['Log Loss', cm.logLoss !== undefined ? cm.logLoss.toFixed(4) : 'N/A'],
          ].map(([label, val]) => (
            <div key={label} className="p-3.5 rounded-xl bg-[#08080A] border border-white/10">
              <div className="text-xs text-slate-400">{label}</div>
              <div className="text-xl font-mono tabular-nums font-bold text-emerald-400 mt-0.5">{val}</div>
            </div>
          ))}
        </div>

        {/* 9. Confusion Matrix SVG Heatmap + 10. ROC Curve + 11. Precision-Recall Curve */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <InteractiveChartFrame
            title="9. Confusion Matrix"
            subtitle={`TP=${cm.tp}, TN=${cm.tn}, FP=${cm.fp}, FN=${cm.fn} · Hover cells for share %`}
            fileNameSlug={`confusion_matrix_${evalModel.name}`}
          >
            {(() => {
              const k = cm.labels.length;
              const left = 72;
              const top = 36;
              const cw = Math.max(48, Math.floor(230 / Math.max(1, k)));
              const svgW = left + k * cw + 16;
              const svgH = top + k * cw + 28;
              return (
                <div className="space-y-1.5">
                  <svg viewBox={`0 0 ${svgW} ${svgH}`} className="w-full h-auto bg-[#121216] rounded border border-white/10">
                    <text x={left + (k * cw) / 2} y="16" fill="#94a3b8" fontSize="9" textAnchor="middle">Predicted Label</text>
                    {cm.labels.map((lbl, ci) => (
                      <text key={`p-${lbl}`} x={left + ci * cw + cw / 2} y="30" fill="#7dd3fc" fontSize="9" fontFamily="monospace" textAnchor="middle">
                        {lbl.slice(0, 8)}
                      </text>
                    ))}
                    {cm.confusionMatrix.map((row, ri) => (
                      <g key={`a-${ri}`}>
                        <text x={left - 8} y={top + ri * cw + cw / 2 + 3} fill="#cbd5e1" fontSize="9" fontFamily="monospace" textAnchor="end">
                          {cm.labels[ri].slice(0, 9)}
                        </text>
                        {row.map((cnt, ci) => {
                          const isDiag = ri === ci;
                          const alpha = Math.max(0.14, (cnt / maxCell) * 0.72 + 0.12);
                          const fill = isDiag
                            ? `rgba(16, 185, 129, ${alpha.toFixed(2)})`
                            : cnt > 0
                            ? `rgba(242, 84, 45, ${alpha.toFixed(2)})`
                            : 'rgba(255,255,255,0.03)';
                          return (
                            <g
                              key={`${ri}-${ci}`}
                              onMouseEnter={() =>
                                setHoverCmCell({
                                  actual: cm.labels[ri],
                                  pred: cm.labels[ci],
                                  count: cnt,
                                  pct: (cnt / totalPredictions) * 100,
                                })
                              }
                              onMouseLeave={() => setHoverCmCell(null)}
                              className="cursor-pointer"
                            >
                              <rect
                                x={left + ci * cw + 2}
                                y={top + ri * cw + 2}
                                width={cw - 4}
                                height={cw - 4}
                                rx="4"
                                fill={fill}
                                stroke="rgba(255,255,255,0.12)"
                              />
                              <text
                                x={left + ci * cw + cw / 2}
                                y={top + ri * cw + cw / 2 + 4}
                                fill="#ffffff"
                                fontSize="12"
                                fontWeight="700"
                                fontFamily="monospace"
                                textAnchor="middle"
                              >
                                {cnt}
                              </text>
                            </g>
                          );
                        })}
                      </g>
                    ))}
                  </svg>
                  {hoverCmCell && (
                    <div className="text-[11px] font-mono text-emerald-200 bg-[#121216] border border-emerald-500/30 rounded px-2.5 py-1">
                      Actual &ldquo;{hoverCmCell.actual}&rdquo; → Pred &ldquo;{hoverCmCell.pred}&rdquo;: {hoverCmCell.count} row(s) ({hoverCmCell.pct.toFixed(1)}%)
                    </div>
                  )}
                </div>
              );
            })()}
          </InteractiveChartFrame>

          <InteractiveChartFrame
            title="10. ROC Curve"
            subtitle={`AUC-ROC = ${(evalModel.aucRoc ?? 0).toFixed(4)} (${evalModel.positiveClass ?? 'Positive'})`}
            fileNameSlug={`roc_curve_${evalModel.name}`}
          >
            <div className="space-y-1.5">
              <svg viewBox="0 0 320 205" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                <line x1="36" y1="170" x2="292" y2="170" stroke="#334155" />
                <line x1="36" y1="16" x2="36" y2="170" stroke="#334155" />
                <line x1="36" y1="170" x2="292" y2="16" stroke="#475569" strokeDasharray="4 4" />
                {evalModel.rocCurve && (
                  <>
                    <polygon
                      fill="rgba(56, 189, 248, 0.14)"
                      points={[
                        '36,170',
                        ...evalModel.rocCurve.map((pt) => `${36 + pt.x * 256},${170 - pt.y * 154}`),
                        '292,170',
                      ].join(' ')}
                    />
                    <polyline
                      fill="none"
                      stroke="#38bdf8"
                      strokeWidth="2.4"
                      points={evalModel.rocCurve.map((pt) => `${36 + pt.x * 256},${170 - pt.y * 154}`).join(' ')}
                    />
                    {evalModel.rocCurve.map((pt, idx) => (
                      <circle
                        key={idx}
                        cx={36 + pt.x * 256}
                        cy={170 - pt.y * 154}
                        r={hoverRocIdx === idx ? 5 : 2.6}
                        fill="#38bdf8"
                        onMouseEnter={() => setHoverRocIdx(idx)}
                        onMouseLeave={() => setHoverRocIdx(null)}
                        className="cursor-pointer"
                      />
                    ))}
                  </>
                )}
                <text x="164" y="192" fill="#cbd5e1" fontSize="9" textAnchor="middle">False Positive Rate (FPR) vs TPR</text>
              </svg>
              {hoverRocIdx !== null && evalModel.rocCurve?.[hoverRocIdx] && (
                <div className="text-[11px] font-mono text-sky-200 bg-[#121216] border border-sky-500/30 rounded px-2.5 py-1">
                  FPR = {evalModel.rocCurve[hoverRocIdx].x.toFixed(3)} · TPR (Recall) = {evalModel.rocCurve[hoverRocIdx].y.toFixed(3)}
                </div>
              )}
            </div>
          </InteractiveChartFrame>

          <InteractiveChartFrame
            title="11. Precision-Recall Curve"
            subtitle={`PR-AUC = ${(evalModel.prAuc ?? 0).toFixed(4)}`}
            fileNameSlug={`pr_curve_${evalModel.name}`}
          >
            <div className="space-y-1.5">
              <svg viewBox="0 0 320 205" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                <line x1="36" y1="170" x2="292" y2="170" stroke="#334155" />
                <line x1="36" y1="16" x2="36" y2="170" stroke="#334155" />
                {evalModel.prCurve && (
                  <>
                    <polyline
                      fill="none"
                      stroke="#F2542D"
                      strokeWidth="2.4"
                      points={evalModel.prCurve.map((pt) => `${36 + pt.x * 256},${170 - pt.y * 154}`).join(' ')}
                    />
                    {evalModel.prCurve.map((pt, idx) => (
                      <circle
                        key={idx}
                        cx={36 + pt.x * 256}
                        cy={170 - pt.y * 154}
                        r={hoverPrIdx === idx ? 5 : 2.6}
                        fill="#F2542D"
                        onMouseEnter={() => setHoverPrIdx(idx)}
                        onMouseLeave={() => setHoverPrIdx(null)}
                        className="cursor-pointer"
                      />
                    ))}
                  </>
                )}
                <text x="164" y="192" fill="#cbd5e1" fontSize="9" textAnchor="middle">Recall vs Precision</text>
              </svg>
              {hoverPrIdx !== null && evalModel.prCurve?.[hoverPrIdx] && (
                <div className="text-[11px] font-mono text-rose-200 bg-[#121216] border border-rose-500/30 rounded px-2.5 py-1">
                  Recall = {evalModel.prCurve[hoverPrIdx].x.toFixed(3)} · Precision = {evalModel.prCurve[hoverPrIdx].y.toFixed(3)}
                </div>
              )}
            </div>
          </InteractiveChartFrame>
        </div>

        {/* Feature Importance + Learning Curve */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {renderFeatureImportanceCard()}
          {renderLearningCurveCard('Accuracy')}
        </div>

        {/* 16. Classifier Comparison Chart */}
        {trainedResults.length > 1 && (
          <InteractiveChartFrame
            title="16. Model Comparison Chart (Accuracy, F1 & ROC-AUC across Classifiers)"
            subtitle="Hover or click rows in leaderboard to inspect individual curves"
            fileNameSlug="classification_model_comparison"
          >
            {(() => {
              const h = Math.max(160, trainedResults.length * 24 + 26);
              return (
                <svg viewBox={`0 0 640 ${h}`} className="w-full h-auto bg-[#121216] rounded border border-white/10">
                  {trainedResults.map((r, idx) => {
                    const acc = (r.clsMetrics?.accuracy ?? 0) * 100;
                    const f1 = (r.clsMetrics?.f1 ?? 0) * 100;
                    const auc = (r.aucRoc ?? 0).toFixed(3);
                    const y = 12 + idx * 24;
                    const active = idx === activeEvalModelIdx;
                    return (
                      <g key={r.name}>
                        <text x="10" y={y + 12} fill={active ? '#F2542D' : '#e2e8f0'} fontSize="10" fontWeight={active ? '700' : '400'} fontFamily="monospace">
                          {r.name.slice(0, 26)}
                        </text>
                        <rect x="200" y={y + 3} width="240" height="12" rx="2" fill="rgba(255,255,255,0.04)" />
                        <rect x="200" y={y + 3} width={(acc / 100) * 240} height="12" rx="2" fill={active ? '#F2542D' : '#10b981'} />
                        <text x="630" y={y + 12} fill="#cbd5e1" fontSize="9.5" textAnchor="end" fontFamily="monospace">
                          Acc {acc.toFixed(1)}% · F1 {f1.toFixed(1)}% · AUC {auc}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              );
            })()}
          </InteractiveChartFrame>
        )}
      </div>
    );
  }

  // ===================== CLUSTERING EVALUATION LAB =====================
  const clusterPca =
    matrices.XTrain.length >= 3 && (matrices.XTrain[0]?.length ?? 0) >= 2
      ? runPCA(matrices.XTrain, 2)
      : null;

  return (
    <div className="space-y-5">
      <h3 className="font-display text-lg font-bold text-white">
        Unsupervised Clustering Diagnostics (K={kmeansK})
      </h3>
      {evalModel.clustMetrics && (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          {[
            ['Inertia (SSE)', evalModel.clustMetrics.inertia.toFixed(2)],
            ['Silhouette Score', evalModel.clustMetrics.silhouette.toFixed(4)],
            ['Davies-Bouldin', evalModel.clustMetrics.daviesBouldin.toFixed(4)],
            ['Calinski-Harabasz', evalModel.clustMetrics.calinskiHarabasz.toFixed(2)],
          ].map(([lbl, val]) => (
            <div key={lbl} className="p-4 rounded-xl bg-[#08080A] border border-white/10">
              <div className="text-xs text-slate-400">{lbl}</div>
              <div className="text-xl font-mono tabular-nums font-bold text-sky-400 mt-0.5">{val}</div>
            </div>
          ))}
        </div>
      )}

      {evalModel.clusterAssignments && matrices.XTrain.length >= 2 && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <InteractiveChartFrame
            title={`Cluster Scatter (${matrices.featureNames[0]} vs ${matrices.featureNames[1] ?? matrices.featureNames[0]})`}
            subtitle={`Color-coded by K=${kmeansK} learned cluster assignments`}
            fileNameSlug="kmeans_cluster_scatter"
          >
            <svg viewBox="0 0 360 215" className="w-full h-auto bg-[#121216] rounded border border-white/10">
              <line x1="36" y1="184" x2="335" y2="184" stroke="#334155" />
              <line x1="36" y1="18" x2="36" y2="184" stroke="#334155" />
              {(() => {
                const pts = matrices.XTrain.map((r) => [r[0] ?? 0, r[1] ?? 0]);
                const minX = Math.min(...pts.map((p) => p[0]));
                const maxX = Math.max(...pts.map((p) => p[0]));
                const minY = Math.min(...pts.map((p) => p[1]));
                const maxY = Math.max(...pts.map((p) => p[1]));
                const mx = (v: number) => 38 + ((v - minX) / (maxX - minX || 1)) * 292;
                const my = (v: number) => 180 - ((v - minY) / (maxY - minY || 1)) * 155;
                return (
                  <>
                    {pts.map((p, i) => (
                      <circle
                        key={i}
                        cx={mx(p[0])}
                        cy={my(p[1])}
                        r="4"
                        fill={CLUSTER_COLORS[(evalModel.clusterAssignments?.[i] ?? 0) % CLUSTER_COLORS.length]}
                        stroke="#08080A"
                        strokeWidth="0.8"
                      />
                    ))}
                    {evalModel.centroids?.map((c, ci) => (
                      <circle
                        key={`c-${ci}`}
                        cx={mx(c[0] ?? 0)}
                        cy={my(c[1] ?? 0)}
                        r="7.5"
                        fill="none"
                        stroke="#ffffff"
                        strokeWidth="2"
                      />
                    ))}
                  </>
                );
              })()}
              <text x="185" y="205" fill="#cbd5e1" fontSize="9" textAnchor="middle">
                {matrices.featureNames[0]} vs {matrices.featureNames[1] ?? matrices.featureNames[0]}
              </text>
            </svg>
          </InteractiveChartFrame>

          {evalModel.elbowCurve && (
            <InteractiveChartFrame
              title="Elbow Inertia Curve (K=1..6)"
              subtitle={`Active K=${kmeansK} highlighted in coral`}
              fileNameSlug="kmeans_elbow_curve"
            >
              <svg viewBox="0 0 360 215" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                <line x1="40" y1="180" x2="330" y2="180" stroke="#334155" />
                <line x1="40" y1="18" x2="40" y2="180" stroke="#334155" />
                {(() => {
                  const ec = evalModel.elbowCurve!;
                  const maxI = Math.max(1, ...ec.map((p) => p.inertia));
                  const mx = (k: number) => 44 + ((k - 1) / Math.max(1, ec.length - 1)) * 276;
                  const my = (v: number) => 176 - (v / maxI) * 146;
                  return (
                    <>
                      <polyline
                        fill="none"
                        stroke="#38bdf8"
                        strokeWidth="2.4"
                        points={ec.map((p) => `${mx(p.k)},${my(p.inertia)}`).join(' ')}
                      />
                      {ec.map((p) => (
                        <g key={p.k}>
                          <circle
                            cx={mx(p.k)}
                            cy={my(p.inertia)}
                            r={p.k === kmeansK ? 6 : 3.8}
                            fill={p.k === kmeansK ? '#F2542D' : '#38bdf8'}
                          />
                          <text x={mx(p.k)} y="196" fill="#94a3b8" fontSize="9" fontFamily="monospace" textAnchor="middle">
                            K={p.k}
                          </text>
                        </g>
                      ))}
                    </>
                  );
                })()}
              </svg>
            </InteractiveChartFrame>
          )}

          {clusterPca && (
            <InteractiveChartFrame
              title="8. PCA 2D Cluster Projection"
              subtitle={`Color-coded by K=${kmeansK} learned clusters`}
              fileNameSlug="pca_cluster_projection"
              className="lg:col-span-2"
            >
              <svg viewBox="0 0 640 210" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                <line x1="44" y1="180" x2="610" y2="180" stroke="#334155" />
                <line x1="44" y1="18" x2="44" y2="180" stroke="#334155" />
                {(() => {
                  const xs = clusterPca.projected.map((p) => p[0] ?? 0);
                  const ys = clusterPca.projected.map((p) => p[1] ?? 0);
                  const minX = Math.min(...xs, -1);
                  const maxX = Math.max(...xs, 1);
                  const minY = Math.min(...ys, -1);
                  const maxY = Math.max(...ys, 1);
                  return clusterPca.projected.map((p, i) => {
                    const sx = 46 + (((p[0] ?? 0) - minX) / (maxX - minX || 1)) * 556;
                    const sy = 178 - (((p[1] ?? 0) - minY) / (maxY - minY || 1)) * 150;
                    return (
                      <circle
                        key={i}
                        cx={sx}
                        cy={sy}
                        r="4"
                        fill={CLUSTER_COLORS[(evalModel.clusterAssignments?.[i] ?? 0) % CLUSTER_COLORS.length]}
                        stroke="#08080A"
                        strokeWidth="0.8"
                      />
                    );
                  });
                })()}
                <text x="325" y="200" fill="#cbd5e1" fontSize="9" textAnchor="middle">
                  PC1 ({(clusterPca.explainedVarianceRatio[0] * 100).toFixed(1)}%) vs PC2 ({((clusterPca.explainedVarianceRatio[1] ?? 0) * 100).toFixed(1)}%)
                </text>
              </svg>
            </InteractiveChartFrame>
          )}
        </div>
      )}
    </div>
  );
}
