import { Pause, Play } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';

type LabMode = 'regression' | 'classification' | 'clustering';

interface Point2D {
  x: number;
  y: number;
  cls: number;
}

const BASE_POINTS: Point2D[] = [
  { x: 14, y: 20, cls: 0 },
  { x: 22, y: 28, cls: 0 },
  { x: 28, y: 24, cls: 0 },
  { x: 33, y: 36, cls: 0 },
  { x: 40, y: 34, cls: 0 },
  { x: 48, y: 49, cls: 0 },
  { x: 54, y: 58, cls: 1 },
  { x: 61, y: 55, cls: 1 },
  { x: 67, y: 69, cls: 1 },
  { x: 74, y: 74, cls: 1 },
  { x: 82, y: 79, cls: 1 },
  { x: 88, y: 86, cls: 1 },
  { x: 19, y: 72, cls: 2 },
  { x: 25, y: 80, cls: 2 },
  { x: 31, y: 75, cls: 2 },
  { x: 36, y: 84, cls: 2 },
];

export function HeroMLAnimation() {
  const [mode, setMode] = useState<LabMode>('regression');
  const [playing, setPlaying] = useState(true);
  const [step, setStep] = useState(0);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setStep((s) => (s + 1) % 100);
    }, 80);
    return () => window.clearInterval(id);
  }, [playing]);

  const regStats = useMemo(() => {
    const pts = BASE_POINTS.filter((p) => p.cls !== 2);
    const n = pts.length;
    const mx = pts.reduce((s, p) => s + p.x, 0) / n;
    const my = pts.reduce((s, p) => s + p.y, 0) / n;
    const num = pts.reduce((s, p) => s + (p.x - mx) * (p.y - my), 0);
    const den = pts.reduce((s, p) => s + (p.x - mx) ** 2, 0);
    const targetM = num / den;
    const targetB = my - targetM * mx;

    const t = Math.min(1, (step % 50) / 35);
    const ease = 1 - (1 - t) ** 3;
    const m = 0.1 + (targetM - 0.1) * ease;
    const b = 45 + (targetB - 45) * ease;

    const mse =
      pts.reduce((s, p) => {
        const pred = m * p.x + b;
        return s + (p.y - pred) ** 2;
      }, 0) / n;

    return { pts, m, b, mse, targetM, targetB };
  }, [step]);

  const clusterState = useMemo(() => {
    const pts = BASE_POINTS;
    const phase = Math.floor((step % 60) / 20);
    const initCentroids = [
      { x: 45, y: 45 },
      { x: 55, y: 55 },
      { x: 50, y: 60 },
    ];
    let centroids = initCentroids.map((c) => ({ ...c }));
    let assignments = pts.map(() => 0);

    for (let iter = 0; iter <= phase; iter++) {
      assignments = pts.map((p) => {
        let best = 0;
        let bestD = Infinity;
        centroids.forEach((c, idx) => {
          const d = (p.x - c.x) ** 2 + (p.y - c.y) ** 2;
          if (d < bestD) {
            bestD = d;
            best = idx;
          }
        });
        return best;
      });
      if (iter < phase) {
        centroids = centroids.map((c, idx) => {
          const members = pts.filter((_, i) => assignments[i] === idx);
          if (members.length === 0) return c;
          return {
            x: members.reduce((s, m) => s + m.x, 0) / members.length,
            y: members.reduce((s, m) => s + m.y, 0) / members.length,
          };
        });
      }
    }
    return { pts, centroids, assignments, iter: phase + 1 };
  }, [step]);

  const toSvgX = (x: number) => 36 + (x / 100) * 380;
  const toSvgY = (y: number) => 256 - (y / 100) * 220;

  return (
    <div className="bg-[#121216] border border-white/15 rounded-2xl p-4 sm:p-5 flex flex-col justify-between h-full shadow-2xl">
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-white/10">
        <div className="flex items-center gap-1 p-1 bg-[#08080A] rounded-lg border border-white/10">
          {(
            [
              ['regression', 'Regression'],
              ['classification', 'Classification'],
              ['clustering', 'Clustering'],
            ] as [LabMode, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setMode(id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                mode === id
                  ? 'bg-[#F2542D] text-white font-semibold'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={() => setPlaying((p) => !p)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-white/15 text-slate-200 hover:bg-white/5 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          {playing ? 'Pause' : 'Play'}
        </button>
      </div>

      {/* Live SVG Coordinate Plane */}
      <div className="relative my-3">
        <svg viewBox="0 0 440 284" className="w-full h-auto rounded-xl bg-[#08080A] border border-white/10">
          {[20, 40, 60, 80].map((v) => (
            <g key={v}>
              <line x1={toSvgX(v)} y1={24} x2={toSvgX(v)} y2={256} stroke="rgba(255, 255, 255, 0.05)" strokeWidth="1" />
              <line x1={36} y1={toSvgY(v)} x2={416} y2={toSvgY(v)} stroke="rgba(255, 255, 255, 0.05)" strokeWidth="1" />
            </g>
          ))}

          <line x1="36" y1="256" x2="416" y2="256" stroke="#334155" strokeWidth="1.5" />
          <line x1="36" y1="24" x2="36" y2="256" stroke="#334155" strokeWidth="1.5" />
          <text x="226" y="274" fill="#94a3b8" fontSize="11" textAnchor="middle">
            Feature X₁
          </text>
          <text x="16" y="140" fill="#94a3b8" fontSize="11" textAnchor="middle" transform="rotate(-90, 16, 140)">
            Feature X₂ / Y
          </text>

          {mode === 'regression' && (
            <>
              {regStats.pts.map((p, idx) => {
                const predY = regStats.m * p.x + regStats.b;
                return (
                  <line
                    key={`res-${idx}`}
                    x1={toSvgX(p.x)}
                    y1={toSvgY(p.y)}
                    x2={toSvgX(p.x)}
                    y2={toSvgY(predY)}
                    stroke="#f43f5e"
                    strokeWidth="1.5"
                    strokeDasharray="3 3"
                    opacity="0.75"
                  />
                );
              })}

              <line
                x1={toSvgX(5)}
                y1={toSvgY(regStats.m * 5 + regStats.b)}
                x2={toSvgX(95)}
                y2={toSvgY(regStats.m * 95 + regStats.b)}
                stroke="#F2542D"
                strokeWidth="2.8"
              />

              {regStats.pts.map((p, idx) => (
                <circle
                  key={`pt-${idx}`}
                  cx={toSvgX(p.x)}
                  cy={toSvgY(p.y)}
                  r="5.5"
                  fill="#38bdf8"
                  stroke="#08080A"
                  strokeWidth="1.5"
                />
              ))}
            </>
          )}

          {mode === 'classification' && (
            <>
              <polygon
                points={`${toSvgX(0)},${toSvgY(100)} ${toSvgX(100)},${toSvgY(100)} ${toSvgX(100)},${toSvgY(0)} ${toSvgX(42)},${toSvgY(0)}`}
                fill="rgba(56, 189, 248, 0.08)"
              />
              <polygon
                points={`${toSvgX(0)},${toSvgY(0)} ${toSvgX(42)},${toSvgY(0)} ${toSvgX(58)},${toSvgY(100)} ${toSvgX(0)},${toSvgY(100)}`}
                fill="rgba(242, 84, 45, 0.08)"
              />
              <line
                x1={toSvgX(42)}
                y1={toSvgY(0)}
                x2={toSvgX(58)}
                y2={toSvgY(100)}
                stroke="#F2542D"
                strokeWidth="2.5"
                strokeDasharray="6 4"
              />
              <line x1={toSvgX(34)} y1={toSvgY(0)} x2={toSvgX(50)} y2={toSvgY(100)} stroke="#64748b" strokeWidth="1" strokeDasharray="2 4" />
              <line x1={toSvgX(50)} y1={toSvgY(0)} x2={toSvgX(66)} y2={toSvgY(100)} stroke="#64748b" strokeWidth="1" strokeDasharray="2 4" />
              {BASE_POINTS.filter((p) => p.cls !== 2).map((p, idx) => (
                <circle
                  key={`cls-${idx}`}
                  cx={toSvgX(p.x)}
                  cy={toSvgY(p.y)}
                  r="6"
                  fill={p.cls === 0 ? '#F2542D' : '#38bdf8'}
                  stroke="#08080A"
                  strokeWidth="1.5"
                />
              ))}
            </>
          )}

          {mode === 'clustering' && (
            <>
              {clusterState.pts.map((p, idx) => {
                const c = clusterState.centroids[clusterState.assignments[idx]];
                const colors = ['#38bdf8', '#F2542D', '#10b981'];
                return (
                  <line
                    key={`cl-line-${idx}`}
                    x1={toSvgX(p.x)}
                    y1={toSvgY(p.y)}
                    x2={toSvgX(c.x)}
                    y2={toSvgY(c.y)}
                    stroke={colors[clusterState.assignments[idx]]}
                    strokeWidth="1"
                    opacity="0.45"
                  />
                );
              })}

              {clusterState.pts.map((p, idx) => {
                const colors = ['#38bdf8', '#F2542D', '#10b981'];
                return (
                  <circle
                    key={`cl-pt-${idx}`}
                    cx={toSvgX(p.x)}
                    cy={toSvgY(p.y)}
                    r="5"
                    fill={colors[clusterState.assignments[idx]]}
                    stroke="#08080A"
                    strokeWidth="1.5"
                  />
                );
              })}

              {clusterState.centroids.map((c, idx) => {
                const colors = ['#38bdf8', '#F2542D', '#10b981'];
                return (
                  <g key={`cent-${idx}`}>
                    <circle cx={toSvgX(c.x)} cy={toSvgY(c.y)} r="9" fill="none" stroke={colors[idx]} strokeWidth="2.5" />
                    <circle cx={toSvgX(c.x)} cy={toSvgY(c.y)} r="3.5" fill="#ffffff" />
                  </g>
                );
              })}
            </>
          )}
        </svg>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-white/10 text-xs text-slate-300 font-mono tabular-nums">
        {mode === 'regression' && (
          <>
            <span>ŷ = {regStats.m.toFixed(2)}x + {regStats.b.toFixed(1)}</span>
            <span className="text-[#F2542D]">MSE = {regStats.mse.toFixed(1)}</span>
            <span className="text-slate-400">Dashed lines = Residuals</span>
          </>
        )}
        {mode === 'classification' && (
          <>
            <span>Hyperplane separates Class A vs B</span>
            <span className="text-[#F2542D]">Margin maximized</span>
            <span className="text-slate-400">2 classes · 12 points</span>
          </>
        )}
        {mode === 'clustering' && (
          <>
            <span>K = 3 Centroids · Iteration {clusterState.iter}</span>
            <span className="text-emerald-400">Unlabeled discovery</span>
            <span className="text-slate-400">Rings = Centroids</span>
          </>
        )}
      </div>
    </div>
  );
}
