import { useState } from 'react';
import { DatasetSession } from '../hooks/useDatasetSession';
import { computeKDECurve, CorrelationMethod } from '../utils/datasetEngine';
import { InteractiveChartFrame } from './InteractiveChartFrame';

interface EdaVisualGridProps {
  session: DatasetSession;
  compact?: boolean;
}

const PALETTE = ['#38bdf8', '#F2542D', '#10b981', '#f59e0b', '#a855f7', '#ec4899', '#14b8a6', '#eab308'];

export function EdaVisualGrid({ session, compact = false }: EdaVisualGridProps) {
  const {
    rawProfiles,
    workingRows,
    numericCols,
    categoricalCols,
    histCol,
    setEdaHistCol,
    histBins,
    barCol,
    setEdaBarCol,
    barStats,
    scatterX,
    setEdaScatterX,
    scatterY,
    setEdaScatterY,
    targetCol,
    activeProfiles,
    boxPlots,
    corrNumericCols,
    corrMatrix,
    correlationMethod,
    setCorrelationMethod,
    pcaPreview,
    splitResult,
  } = session;

  const [distMode, setDistMode] = useState<'both' | 'hist' | 'kde'>('both');
  const [spreadMode, setSpreadMode] = useState<'violin-box' | 'box'>('violin-box');

  const [hoverMissing, setHoverMissing] = useState<string | null>(null);
  const [hoverHistIdx, setHoverHistIdx] = useState<number | null>(null);
  const [hoverBarIdx, setHoverBarIdx] = useState<number | null>(null);
  const [hoverScatter, setHoverScatter] = useState<{ idx: number; x: number; y: number; cls?: string } | null>(null);
  const [hoverBoxIdx, setHoverBoxIdx] = useState<number | null>(null);
  const [hoverCorr, setHoverCorr] = useState<{ r: string; c: string; val: number } | null>(null);
  const [hoverPca, setHoverPca] = useState<{ idx: number; pc1: number; pc2: number; cls?: string } | null>(null);

  const missingCols = rawProfiles.filter((p) => p.missingCount > 0);
  const pairCols = numericCols.slice(0, 4);

  // Histogram + Silverman KDE values
  const histRawVals = histCol
    ? workingRows.map((r) => Number(r[histCol])).filter((v) => Number.isFinite(v))
    : [];
  const kdePts = histRawVals.length >= 2 ? computeKDECurve(histRawVals, 48) : [];
  const histProfile = activeProfiles.find((p) => p.name === histCol);

  // Target coloring info for Scatterplot, Pairplot & PCA
  const targetProf = targetCol ? activeProfiles.find((p) => p.name === targetCol) : undefined;
  const isDiscreteTarget = Boolean(targetProf && (targetProf.type !== 'numeric' || targetProf.uniqueCount <= 8));
  const targetClasses = isDiscreteTarget && targetCol
    ? Array.from(new Set(workingRows.map((r) => String(r[targetCol] ?? 'Missing')))).sort().slice(0, 8)
    : [];

  const getColorForRow = (row: Record<string, string | number | null>): string => {
    if (!targetCol || !isDiscreteTarget) return '#38bdf8';
    const idx = targetClasses.indexOf(String(row[targetCol] ?? 'Missing'));
    return idx >= 0 ? PALETTE[idx % PALETTE.length] : '#38bdf8';
  };

  return (
    <div className="space-y-5">
      {/* Row 1: Missing Value Bar Chart + Univariate Histogram / KDE Curve */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <InteractiveChartFrame
          title="1. Missing Value Analysis by Column"
          subtitle={`${missingCols.length} of ${rawProfiles.length} columns have missing cells · Hover bar for exact %`}
          fileNameSlug="missing_value_analysis"
          legend={[
            { label: 'Has Missing Values', color: '#fbbf24' },
            { label: 'Complete (0 missing)', color: '#10b981' },
          ]}
        >
          {(() => {
            const colsToShow = [...rawProfiles]
              .sort((a, b) => b.missingCount - a.missingCount)
              .slice(0, 10);
            const maxMiss = Math.max(1, ...colsToShow.map((c) => c.missingCount));
            return (
              <div className="space-y-1.5">
                <svg viewBox="0 0 460 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                  {colsToShow.map((p, idx) => {
                    const y = 14 + idx * 19;
                    const barW = p.missingCount > 0 ? Math.max(6, (p.missingCount / maxMiss) * 240) : 4;
                    const active = hoverMissing === p.name;
                    return (
                      <g
                        key={p.name}
                        onMouseEnter={() => setHoverMissing(p.name)}
                        onMouseLeave={() => setHoverMissing(null)}
                        className="cursor-pointer"
                      >
                        <text x="8" y={y + 11} fill={active ? '#fff' : '#cbd5e1'} fontSize="9.5" fontFamily="monospace">
                          {p.name.slice(0, 18)}
                        </text>
                        <rect x="148" y={y + 2} width="245" height="12" rx="2" fill="rgba(255,255,255,0.04)" />
                        <rect
                          x="148"
                          y={y + 2}
                          width={barW}
                          height="12"
                          rx="2"
                          fill={p.missingCount > 0 ? '#fbbf24' : 'rgba(16,185,129,0.5)'}
                          opacity={active ? 1 : 0.88}
                        />
                        <text x="450" y={y + 11} fill={p.missingCount > 0 ? '#fde68a' : '#64748b'} fontSize="9" textAnchor="end" fontFamily="monospace">
                          {p.missingCount} ({p.missingPct.toFixed(1)}%)
                        </text>
                      </g>
                    );
                  })}
                  <text x="230" y="213" fill="#94a3b8" fontSize="8.5" textAnchor="middle">
                    Raw Missing Cell Count &amp; Percentage per Column (Showing top {colsToShow.length})
                  </text>
                </svg>
                {hoverMissing && (() => {
                  const hp = rawProfiles.find((x) => x.name === hoverMissing);
                  return hp ? (
                    <div className="text-[11px] font-mono text-amber-200 bg-[#121216] border border-amber-500/30 rounded px-2.5 py-1">
                      {hp.name}: {hp.missingCount} missing / {hp.count} rows ({hp.missingPct.toFixed(2)}%) · Type: {hp.type}
                    </div>
                  ) : null;
                })()}
              </div>
            );
          })()}
        </InteractiveChartFrame>

        <InteractiveChartFrame
          title="2. Histogram & KDE Distribution Curve"
          subtitle={histProfile ? `Mean = ${histProfile.mean?.toFixed(2)} · Median = ${histProfile.median?.toFixed(2)} · Skew = ${histProfile.skewness?.toFixed(2)}` : 'Select a numeric column'}
          fileNameSlug={`histogram_kde_${histCol}`}
          legend={[
            { label: 'Frequency Histogram', color: '#F2542D' },
            { label: 'Gaussian KDE Density', color: '#38bdf8' },
            { label: 'Mean', color: '#10b981' },
          ]}
          controls={
            <div className="flex items-center gap-1.5">
              <select
                value={histCol}
                onChange={(e) => setEdaHistCol(e.target.value)}
                className="px-2 py-1 rounded bg-[#121216] border border-white/15 text-xs text-white max-w-[140px]"
              >
                {numericCols.map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
              <select
                value={distMode}
                onChange={(e) => setDistMode(e.target.value as 'both' | 'hist' | 'kde')}
                className="px-2 py-1 rounded bg-[#121216] border border-white/15 text-xs text-slate-200"
              >
                <option value="both">Hist + KDE</option>
                <option value="hist">Histogram</option>
                <option value="kde">KDE Only</option>
              </select>
            </div>
          }
        >
          {histBins.length > 0 ? (
            <div className="space-y-1.5">
              <svg viewBox="0 0 460 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                <line x1="42" y1="180" x2="435" y2="180" stroke="#334155" />
                <line x1="42" y1="18" x2="42" y2="180" stroke="#334155" />
                {(() => {
                  const xMin = kdePts.length > 0 && distMode !== 'hist'
                    ? Math.min(histBins[0].xStart, kdePts[0].x)
                    : histBins[0].xStart;
                  const xMax = kdePts.length > 0 && distMode !== 'hist'
                    ? Math.max(histBins[histBins.length - 1].xEnd, kdePts[kdePts.length - 1].x)
                    : histBins[histBins.length - 1].xEnd;
                  const xSpan = xMax - xMin || 1;
                  const mx = (v: number) => 44 + ((v - xMin) / xSpan) * 386;
                  const maxCnt = Math.max(1, ...histBins.map((b) => b.count));
                  const maxDensity = Math.max(1e-6, ...kdePts.map((p) => p.density));

                  return (
                    <>
                      {distMode !== 'kde' &&
                        histBins.map((b, i) => {
                          const x1 = mx(b.xStart);
                          const x2 = mx(b.xEnd);
                          const h = (b.count / maxCnt) * 148;
                          const active = hoverHistIdx === i;
                          return (
                            <rect
                              key={i}
                              x={x1 + 1}
                              y={180 - h}
                              width={Math.max(4, x2 - x1 - 2)}
                              height={h}
                              fill={active ? '#fb923c' : '#F2542D'}
                              opacity={distMode === 'both' ? 0.65 : 0.9}
                              rx="2"
                              onMouseEnter={() => setHoverHistIdx(i)}
                              onMouseLeave={() => setHoverHistIdx(null)}
                              className="cursor-pointer"
                            />
                          );
                        })}

                      {distMode !== 'hist' && kdePts.length > 1 && (
                        <>
                          <polygon
                            fill="rgba(56, 189, 248, 0.16)"
                            points={[
                              `${mx(kdePts[0].x)},180`,
                              ...kdePts.map((p) => `${mx(p.x)},${180 - (p.density / maxDensity) * 145}`),
                              `${mx(kdePts[kdePts.length - 1].x)},180`,
                            ].join(' ')}
                          />
                          <polyline
                            fill="none"
                            stroke="#38bdf8"
                            strokeWidth="2.3"
                            points={kdePts.map((p) => `${mx(p.x)},${180 - (p.density / maxDensity) * 145}`).join(' ')}
                          />
                        </>
                      )}

                      {histProfile?.mean !== undefined && Number.isFinite(histProfile.mean) && (
                        <line
                          x1={mx(histProfile.mean)}
                          y1="20"
                          x2={mx(histProfile.mean)}
                          y2="180"
                          stroke="#10b981"
                          strokeDasharray="4 3"
                          strokeWidth="1.6"
                        />
                      )}

                      {/* Axis ticks */}
                      <text x="44" y="194" fill="#94a3b8" fontSize="8.5" fontFamily="monospace">{xMin.toFixed(1)}</text>
                      <text x="237" y="194" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="middle">{((xMin + xMax) / 2).toFixed(1)}</text>
                      <text x="430" y="194" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">{xMax.toFixed(1)}</text>
                      <text x="36" y="34" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">{maxCnt}</text>
                      <text x="36" y="180" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">0</text>
                    </>
                  );
                })()}
                <text x="238" y="212" fill="#cbd5e1" fontSize="9" textAnchor="middle">
                  {histCol} ({histRawVals.length} valid values)
                </text>
              </svg>
              {hoverHistIdx !== null && histBins[hoverHistIdx] && (
                <div className="text-[11px] font-mono text-sky-200 bg-[#121216] border border-sky-500/30 rounded px-2.5 py-1">
                  Bin [{histBins[hoverHistIdx].range}]: {histBins[hoverHistIdx].count} row(s) ({((histBins[hoverHistIdx].count / Math.max(1, histRawVals.length)) * 100).toFixed(1)}%)
                </div>
              )}
            </div>
          ) : (
            <p className="text-xs text-slate-400">No numeric columns available for histogram &amp; KDE.</p>
          )}
        </InteractiveChartFrame>
      </div>

      {/* Row 2: Value Frequency Bar Chart + Target-Colored Bivariate Scatterplot */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <InteractiveChartFrame
          title="3. Categorical / Value Frequency Bar Chart"
          subtitle={`Top ${barStats.length} distinct values in "${barCol}"`}
          fileNameSlug={`value_frequency_${barCol}`}
          controls={
            <select
              value={barCol}
              onChange={(e) => setEdaBarCol(e.target.value)}
              className="px-2 py-1 rounded bg-[#121216] border border-white/15 text-xs text-white max-w-[150px]"
            >
              {[...categoricalCols, ...numericCols].slice(0, 14).map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          }
        >
          {barStats.length > 0 ? (
            <div className="space-y-1.5">
              <svg viewBox="0 0 460 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                {barStats.map((b, idx) => {
                  const y = 14 + idx * 19;
                  const barW = Math.max(4, (b.pct / 100) * 260);
                  const active = hoverBarIdx === idx;
                  return (
                    <g
                      key={b.label}
                      onMouseEnter={() => setHoverBarIdx(idx)}
                      onMouseLeave={() => setHoverBarIdx(null)}
                      className="cursor-pointer"
                    >
                      <text x="8" y={y + 11} fill={active ? '#fff' : '#cbd5e1'} fontSize="9.5" fontFamily="monospace">
                        {b.label.slice(0, 18)}
                      </text>
                      <rect x="145" y={y + 2} width="265" height="12" rx="2" fill="rgba(255,255,255,0.04)" />
                      <rect
                        x="145"
                        y={y + 2}
                        width={barW}
                        height="12"
                        rx="2"
                        fill={active ? '#7dd3fc' : '#38bdf8'}
                      />
                      <text x="450" y={y + 11} fill="#e2e8f0" fontSize="9.5" textAnchor="end" fontFamily="monospace">
                        {b.count}
                      </text>
                    </g>
                  );
                })}
                <text x="230" y="212" fill="#94a3b8" fontSize="8.5" textAnchor="middle">
                  Frequency Count for {barCol}
                </text>
              </svg>
              {hoverBarIdx !== null && barStats[hoverBarIdx] && (
                <div className="text-[11px] font-mono text-sky-200 bg-[#121216] border border-sky-500/30 rounded px-2.5 py-1">
                  &ldquo;{barStats[hoverBarIdx].label}&rdquo;: {barStats[hoverBarIdx].count} row(s) ({((barStats[hoverBarIdx].count / Math.max(1, workingRows.length)) * 100).toFixed(1)}%)
                </div>
              )}
            </div>
          ) : (
            <p className="text-xs text-slate-400">Select a column to display value counts.</p>
          )}
        </InteractiveChartFrame>

        <InteractiveChartFrame
          title="4. Bivariate Scatter Plot (Target-Aware)"
          subtitle={isDiscreteTarget && targetCol ? `Points color-coded by target "${targetCol}" · Hover any point` : `${scatterX} vs ${scatterY} · Hover any point`}
          fileNameSlug={`scatter_${scatterX}_vs_${scatterY}`}
          legend={
            isDiscreteTarget && targetClasses.length > 0
              ? targetClasses.map((cls, i) => ({ label: `${targetCol}=${cls}`, color: PALETTE[i % PALETTE.length] }))
              : [{ label: `${scatterX} vs ${scatterY}`, color: '#38bdf8' }]
          }
          controls={
            <div className="flex items-center gap-1.5 text-xs">
              <select
                value={scatterX}
                onChange={(e) => setEdaScatterX(e.target.value)}
                className="px-2 py-1 rounded bg-[#121216] border border-white/15 text-white max-w-[110px]"
              >
                {numericCols.map((c) => <option key={c} value={c}>X: {c}</option>)}
              </select>
              <select
                value={scatterY}
                onChange={(e) => setEdaScatterY(e.target.value)}
                className="px-2 py-1 rounded bg-[#121216] border border-white/15 text-white max-w-[110px]"
              >
                {numericCols.map((c) => <option key={c} value={c}>Y: {c}</option>)}
              </select>
            </div>
          }
        >
          {(() => {
            const pts = workingRows
              .map((r, idx) => ({
                idx: idx + 1,
                x: Number(r[scatterX]),
                y: Number(r[scatterY]),
                color: getColorForRow(r),
                cls: targetCol ? String(r[targetCol] ?? '') : undefined,
              }))
              .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
            if (pts.length === 0) return <p className="text-xs text-slate-400">Need numeric columns.</p>;
            const minX = Math.min(...pts.map((p) => p.x));
            const maxX = Math.max(...pts.map((p) => p.x));
            const minY = Math.min(...pts.map((p) => p.y));
            const maxY = Math.max(...pts.map((p) => p.y));
            const mx = (v: number) => 44 + ((v - minX) / (maxX - minX || 1)) * 390;
            const my = (v: number) => 180 - ((v - minY) / (maxY - minY || 1)) * 155;
            return (
              <div className="space-y-1.5">
                <svg viewBox="0 0 460 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                  <line x1="44" y1="180" x2="438" y2="180" stroke="#334155" />
                  <line x1="44" y1="20" x2="44" y2="180" stroke="#334155" />
                  <text x="44" y="194" fill="#94a3b8" fontSize="8.5" fontFamily="monospace">{minX.toFixed(1)}</text>
                  <text x="434" y="194" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">{maxX.toFixed(1)}</text>
                  <text x="38" y="28" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">{maxY.toFixed(1)}</text>
                  <text x="38" y="180" fill="#94a3b8" fontSize="8.5" fontFamily="monospace" textAnchor="end">{minY.toFixed(1)}</text>
                  {pts.slice(0, 800).map((p) => (
                    <circle
                      key={p.idx}
                      cx={mx(p.x)}
                      cy={my(p.y)}
                      r={hoverScatter?.idx === p.idx ? 6 : 3.6}
                      fill={p.color}
                      opacity={0.85}
                      stroke={hoverScatter?.idx === p.idx ? '#fff' : '#08080A'}
                      strokeWidth="0.9"
                      onMouseEnter={() => setHoverScatter({ idx: p.idx, x: p.x, y: p.y, cls: p.cls })}
                      onMouseLeave={() => setHoverScatter(null)}
                      className="cursor-pointer"
                    />
                  ))}
                  <text x="240" y="212" fill="#cbd5e1" fontSize="9" textAnchor="middle">
                    {scatterX} (X) vs {scatterY} (Y) · {pts.length} rows
                  </text>
                </svg>
                {hoverScatter && (
                  <div className="text-[11px] font-mono text-sky-200 bg-[#121216] border border-sky-500/30 rounded px-2.5 py-1">
                    Row #{hoverScatter.idx}: {scatterX}={hoverScatter.x.toFixed(3)}, {scatterY}={hoverScatter.y.toFixed(3)}
                    {hoverScatter.cls ? ` · ${targetCol}=${hoverScatter.cls}` : ''}
                  </div>
                )}
              </div>
            );
          })()}
        </InteractiveChartFrame>
      </div>

      {/* Row 3: Box Plots & Violin Plots */}
      {boxPlots.length > 0 && (
        <InteractiveChartFrame
          title="5. Box Plots & Violin Distribution Plots"
          subtitle="Mirrored Gaussian KDE density (Violin) overlaid with Q1–Q3 box, green median, 1.5×IQR whiskers & coral outliers"
          fileNameSlug="boxplot_violin_spread"
          legend={[
            { label: 'Violin KDE Silhouette', color: '#a855f7' },
            { label: 'IQR Box (Q1–Q3)', color: '#38bdf8' },
            { label: 'Median', color: '#10b981' },
            { label: 'IQR Outliers', color: '#F2542D' },
          ]}
          controls={
            <select
              value={spreadMode}
              onChange={(e) => setSpreadMode(e.target.value as 'violin-box' | 'box')}
              className="px-2.5 py-1 rounded bg-[#121216] border border-white/15 text-xs text-white"
            >
              <option value="violin-box">Violin + Box Plot</option>
              <option value="box">Box Plot Only</option>
            </select>
          }
        >
          <div className="space-y-2">
            <svg viewBox="0 0 760 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
              {boxPlots.map((bp, idx) => {
                const colW = 730 / boxPlots.length;
                const cx = 15 + idx * colW + colW / 2;
                const span = bp.max - bp.min || 1;
                const my = (v: number) => 176 - ((v - bp.min) / span) * 144;
                const maxDens = Math.max(1e-6, ...bp.kdeCurve.map((k) => k.density));
                const halfViolinW = Math.min(36, colW * 0.36);

                const rightPath = bp.kdeCurve.map((pt) => `${cx + (pt.density / maxDens) * halfViolinW},${my(pt.x)}`);
                const leftPath = [...bp.kdeCurve].reverse().map((pt) => `${cx - (pt.density / maxDens) * halfViolinW},${my(pt.x)}`);
                const violinPolygon = [...rightPath, ...leftPath].join(' ');
                const active = hoverBoxIdx === idx;

                return (
                  <g
                    key={bp.column}
                    onMouseEnter={() => setHoverBoxIdx(idx)}
                    onMouseLeave={() => setHoverBoxIdx(null)}
                    className="cursor-pointer"
                  >
                    <rect
                      x={15 + idx * colW + 4}
                      y="16"
                      width={colW - 8}
                      height="170"
                      rx="6"
                      fill={active ? 'rgba(255,255,255,0.04)' : 'transparent'}
                      stroke={active ? 'rgba(255,255,255,0.2)' : 'rgba(255,255,255,0.05)'}
                    />
                    {spreadMode === 'violin-box' && bp.kdeCurve.length > 2 && (
                      <polygon
                        points={violinPolygon}
                        fill="rgba(168, 85, 247, 0.22)"
                        stroke="#a855f7"
                        strokeWidth="1.2"
                      />
                    )}
                    <line x1={cx} y1={my(bp.whiskerHigh)} x2={cx} y2={my(bp.whiskerLow)} stroke="#94a3b8" strokeWidth="1.4" />
                    <line x1={cx - 10} y1={my(bp.whiskerHigh)} x2={cx + 10} y2={my(bp.whiskerHigh)} stroke="#94a3b8" strokeWidth="1.4" />
                    <line x1={cx - 10} y1={my(bp.whiskerLow)} x2={cx + 10} y2={my(bp.whiskerLow)} stroke="#94a3b8" strokeWidth="1.4" />

                    <rect
                      x={cx - 13}
                      y={my(bp.q3)}
                      width="26"
                      height={Math.max(4, my(bp.q1) - my(bp.q3))}
                      fill="rgba(56, 189, 248, 0.32)"
                      stroke="#38bdf8"
                      strokeWidth="1.5"
                    />
                    <line x1={cx - 14} y1={my(bp.median)} x2={cx + 14} y2={my(bp.median)} stroke="#10b981" strokeWidth="2.4" />

                    {bp.outliers.slice(0, 15).map((o, oi) => (
                      <circle key={oi} cx={cx + ((oi % 3) - 1) * 4} cy={my(o)} r="2.8" fill="#F2542D" />
                    ))}

                    <text x={cx} y="201" fill="#e2e8f0" fontSize="9.5" textAnchor="middle" fontFamily="monospace">
                      {bp.column.slice(0, 13)}
                    </text>
                    <text x={cx} y="213" fill="#94a3b8" fontSize="8" textAnchor="middle" fontFamily="monospace">
                      Med {bp.median.toFixed(1)} · {bp.outliers.length} out
                    </text>
                  </g>
                );
              })}
            </svg>
            {hoverBoxIdx !== null && boxPlots[hoverBoxIdx] && (
              <div className="text-[11px] font-mono text-purple-200 bg-[#121216] border border-purple-500/30 rounded px-2.5 py-1">
                {boxPlots[hoverBoxIdx].column}: Min={boxPlots[hoverBoxIdx].min.toFixed(2)} | Q1={boxPlots[hoverBoxIdx].q1.toFixed(2)} | Median={boxPlots[hoverBoxIdx].median.toFixed(2)} | Q3={boxPlots[hoverBoxIdx].q3.toFixed(2)} | Max={boxPlots[hoverBoxIdx].max.toFixed(2)} | Outliers={boxPlots[hoverBoxIdx].outliers.length}
              </div>
            )}
          </div>
        </InteractiveChartFrame>
      )}

      {/* Row 4: Interactive SVG Correlation Heatmap (Pearson, Spearman, Kendall) */}
      {corrNumericCols.length >= 2 && (
        <InteractiveChartFrame
          title={`6. Correlation Heatmap (${correlationMethod.toUpperCase()})`}
          subtitle="Green = positive correlation (+r) · Coral = negative correlation (−r) · Hover any cell for exact coefficient"
          fileNameSlug={`correlation_heatmap_${correlationMethod}`}
          controls={
            <div className="flex gap-1.5">
              {(['pearson', 'spearman', 'kendall'] as CorrelationMethod[]).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setCorrelationMethod(m)}
                  className={`px-2.5 py-1 rounded text-xs font-medium capitalize cursor-pointer ${
                    correlationMethod === m
                      ? 'bg-[#F2542D] text-white font-semibold'
                      : 'bg-[#121216] border border-white/15 text-slate-300 hover:text-white'
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
          }
        >
          {(() => {
            const k = corrNumericCols.length;
            const leftPad = 115;
            const topPad = 48;
            const cellSize = Math.max(38, Math.min(60, Math.floor(540 / k)));
            const totalW = leftPad + k * cellSize + 18;
            const totalH = topPad + k * cellSize + 24;
            return (
              <div className="space-y-2">
                <svg viewBox={`0 0 ${totalW} ${totalH}`} className="w-full h-auto bg-[#121216] rounded border border-white/10">
                  {corrNumericCols.map((c, j) => (
                    <text
                      key={`ch-${c}`}
                      x={leftPad + j * cellSize + cellSize / 2}
                      y={topPad - 10}
                      fill="#94a3b8"
                      fontSize="8.5"
                      fontFamily="monospace"
                      textAnchor="middle"
                    >
                      {c.slice(0, 8)}
                    </text>
                  ))}
                  {corrNumericCols.map((rowName, i) => (
                    <g key={`row-${rowName}`}>
                      <text
                        x={leftPad - 8}
                        y={topPad + i * cellSize + cellSize / 2 + 3}
                        fill="#cbd5e1"
                        fontSize="9"
                        fontFamily="monospace"
                        textAnchor="end"
                      >
                        {rowName.slice(0, 15)}
                      </text>
                      {corrMatrix[i].map((val, j) => {
                        const alpha = Math.min(0.85, Math.abs(val) * 0.78 + 0.08);
                        const fill =
                          val >= 0
                            ? `rgba(16, 185, 129, ${alpha.toFixed(2)})`
                            : `rgba(242, 84, 45, ${alpha.toFixed(2)})`;
                        const hovered = hoverCorr?.r === rowName && hoverCorr?.c === corrNumericCols[j];
                        return (
                          <g
                            key={`${i}-${j}`}
                            onMouseEnter={() => setHoverCorr({ r: rowName, c: corrNumericCols[j], val })}
                            onMouseLeave={() => setHoverCorr(null)}
                            className="cursor-pointer"
                          >
                            <rect
                              x={leftPad + j * cellSize + 1}
                              y={topPad + i * cellSize + 1}
                              width={cellSize - 2}
                              height={cellSize - 2}
                              rx="3"
                              fill={fill}
                              stroke={hovered ? '#fff' : '#08080A'}
                              strokeWidth={hovered ? 1.8 : 0.8}
                            />
                            <text
                              x={leftPad + j * cellSize + cellSize / 2}
                              y={topPad + i * cellSize + cellSize / 2 + 3.5}
                              fill="#ffffff"
                              fontSize="9.5"
                              fontWeight="600"
                              fontFamily="monospace"
                              textAnchor="middle"
                            >
                              {val.toFixed(2)}
                            </text>
                          </g>
                        );
                      })}
                    </g>
                  ))}
                </svg>
                {hoverCorr && (
                  <div className="text-[11px] font-mono text-emerald-200 bg-[#121216] border border-emerald-500/30 rounded px-2.5 py-1">
                    {correlationMethod.toUpperCase()}({hoverCorr.r}, {hoverCorr.c}) = {hoverCorr.val.toFixed(4)}
                  </div>
                )}
              </div>
            );
          })()}
        </InteractiveChartFrame>
      )}

      {/* Row 5: Pairwise Feature Analysis + PCA 2D Projection */}
      <div className={`grid grid-cols-1 ${!compact && pairCols.length >= 2 && pcaPreview ? 'lg:grid-cols-2' : ''} gap-5`}>
        {!compact && pairCols.length >= 2 && (
          <InteractiveChartFrame
            title={`7. Pairwise Feature Analysis (Top ${pairCols.length} Numeric Cols)`}
            subtitle="Diagonal = univariate histogram · Off-diagonal = bivariate scatterplots"
            fileNameSlug="pairwise_feature_matrix"
            legend={
              isDiscreteTarget && targetClasses.length > 0
                ? targetClasses.map((cls, i) => ({ label: `${targetCol}=${cls}`, color: PALETTE[i % PALETTE.length] }))
                : undefined
            }
          >
            {(() => {
              const k = pairCols.length;
              const cell = 112;
              const gap = 8;
              const size = k * cell + (k - 1) * gap + 16;
              return (
                <svg viewBox={`0 0 ${size} ${size}`} className="w-full h-auto bg-[#121216] rounded border border-white/10">
                  {pairCols.map((rowCol, ri) =>
                    pairCols.map((colCol, ci) => {
                      const x0 = 8 + ci * (cell + gap);
                      const y0 = 8 + ri * (cell + gap);

                      if (ri === ci) {
                        const vals = workingRows.map((r) => Number(r[rowCol])).filter((v) => Number.isFinite(v));
                        const min = Math.min(...vals, 0);
                        const max = Math.max(...vals, 1);
                        const w = (max - min || 1) / 6;
                        const cnts = Array(6).fill(0);
                        vals.forEach((v) => {
                          cnts[Math.min(5, Math.floor((v - min) / w))]++;
                        });
                        const maxC = Math.max(1, ...cnts);
                        return (
                          <g key={`${ri}-${ci}`}>
                            <rect x={x0} y={y0} width={cell} height={cell} rx="4" fill="#08080A" stroke="rgba(56,189,248,0.35)" />
                            {cnts.map((c, bi) => {
                              const bh = (c / maxC) * (cell - 34);
                              return (
                                <rect
                                  key={bi}
                                  x={x0 + 10 + bi * ((cell - 20) / 6)}
                                  y={y0 + cell - 10 - bh}
                                  width={(cell - 28) / 6}
                                  height={bh}
                                  fill="rgba(56,189,248,0.6)"
                                />
                              );
                            })}
                            <text x={x0 + cell / 2} y={y0 + 15} fill="#7dd3fc" fontSize="8.5" fontFamily="monospace" textAnchor="middle">
                              {rowCol.slice(0, 14)}
                            </text>
                          </g>
                        );
                      }

                      const pts = workingRows
                        .slice(0, 300)
                        .map((r) => ({
                          x: Number(r[colCol]),
                          y: Number(r[rowCol]),
                          color: getColorForRow(r),
                        }))
                        .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
                      const minX = Math.min(...pts.map((p) => p.x), 0);
                      const maxX = Math.max(...pts.map((p) => p.x), 1);
                      const minY = Math.min(...pts.map((p) => p.y), 0);
                      const maxY = Math.max(...pts.map((p) => p.y), 1);

                      return (
                        <g key={`${ri}-${ci}`}>
                          <rect x={x0} y={y0} width={cell} height={cell} rx="4" fill="#08080A" stroke="rgba(255,255,255,0.1)" />
                          {pts.map((p, idx) => {
                            const sx = x0 + 8 + ((p.x - minX) / (maxX - minX || 1)) * (cell - 16);
                            const sy = y0 + cell - 8 - ((p.y - minY) / (maxY - minY || 1)) * (cell - 16);
                            return <circle key={idx} cx={sx} cy={sy} r="2.1" fill={p.color} opacity="0.8" />;
                          })}
                        </g>
                      );
                    }),
                  )}
                </svg>
              );
            })()}
          </InteractiveChartFrame>
        )}

        {pcaPreview && (
          <InteractiveChartFrame
            title="8. PCA 2D Projection (Scaled Train Split)"
            subtitle={`Variance Retained: PC1 ${(pcaPreview.explainedVarianceRatio[0] * 100).toFixed(1)}% + PC2 ${((pcaPreview.explainedVarianceRatio[1] ?? 0) * 100).toFixed(1)}% = ${(pcaPreview.explainedVarianceRatio.reduce((a, b) => a + b, 0) * 100).toFixed(1)}%`}
            fileNameSlug="pca_2d_projection"
            legend={
              isDiscreteTarget && targetClasses.length > 0
                ? targetClasses.map((cls, i) => ({ label: `${targetCol}=${cls}`, color: PALETTE[i % PALETTE.length] }))
                : [{ label: 'Scaled Train Samples', color: '#F2542D' }]
            }
          >
            {(() => {
              const xs = pcaPreview.projected.map((p) => p[0] ?? 0);
              const ys = pcaPreview.projected.map((p) => p[1] ?? 0);
              const minX = Math.min(...xs, -1);
              const maxX = Math.max(...xs, 1);
              const minY = Math.min(...ys, -1);
              const maxY = Math.max(...ys, 1);
              const mx = (v: number) => 44 + ((v - minX) / (maxX - minX || 1)) * 390;
              const my = (v: number) => 180 - ((v - minY) / (maxY - minY || 1)) * 155;
              return (
                <div className="space-y-1.5">
                  <svg viewBox="0 0 460 220" className="w-full h-auto bg-[#121216] rounded border border-white/10">
                    <line x1="44" y1="180" x2="438" y2="180" stroke="#334155" />
                    <line x1="44" y1="20" x2="44" y2="180" stroke="#334155" />
                    {pcaPreview.projected.slice(0, 600).map((p, i) => {
                      const trainRow = splitResult.trainRows[i];
                      const color = trainRow && isDiscreteTarget ? getColorForRow(trainRow) : '#F2542D';
                      const cls = trainRow && targetCol ? String(trainRow[targetCol] ?? '') : undefined;
                      const active = hoverPca?.idx === i + 1;
                      return (
                        <circle
                          key={i}
                          cx={mx(p[0] ?? 0)}
                          cy={my(p[1] ?? 0)}
                          r={active ? 6 : 3.8}
                          fill={color}
                          opacity="0.88"
                          stroke={active ? '#fff' : '#08080A'}
                          strokeWidth="0.9"
                          onMouseEnter={() => setHoverPca({ idx: i + 1, pc1: p[0] ?? 0, pc2: p[1] ?? 0, cls })}
                          onMouseLeave={() => setHoverPca(null)}
                          className="cursor-pointer"
                        />
                      );
                    })}
                    <text x="240" y="212" fill="#cbd5e1" fontSize="9" textAnchor="middle">
                      PC1 ({(pcaPreview.explainedVarianceRatio[0] * 100).toFixed(1)}%) vs PC2 ({((pcaPreview.explainedVarianceRatio[1] ?? 0) * 100).toFixed(1)}%)
                    </text>
                  </svg>
                  {hoverPca && (
                    <div className="text-[11px] font-mono text-sky-200 bg-[#121216] border border-sky-500/30 rounded px-2.5 py-1">
                      Train Sample #{hoverPca.idx}: PC1={hoverPca.pc1.toFixed(3)}, PC2={hoverPca.pc2.toFixed(3)}
                      {hoverPca.cls ? ` · ${targetCol}=${hoverPca.cls}` : ''}
                    </div>
                  )}
                </div>
              );
            })()}
          </InteractiveChartFrame>
        )}
      </div>
    </div>
  );
}
