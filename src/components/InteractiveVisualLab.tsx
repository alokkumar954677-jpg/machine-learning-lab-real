import { Pause, Play, RotateCcw, SkipBack, SkipForward } from 'lucide-react';
import { type ReactElement, useEffect, useMemo, useState } from 'react';
import { VisualLabId } from '../types';
import { type DendrogramNode, runDBSCANWithHistory, runHierarchicalClustering, runKMeans, runPCA } from '../utils/mlAlgorithms';
import { CostFunctionLab } from './CostFunctionLab';

interface InteractiveVisualLabProps {
  initialLabId?: VisualLabId;
  hideSelector?: boolean;
}

const LAB_LIST: { id: VisualLabId; label: string }[] = [
  { id: 'linear-regression', label: 'Linear Regression' },
  { id: 'cost-function', label: 'Cost Function Lab' },
  { id: 'gradient-descent', label: 'Gradient Descent' },
  { id: 'knn', label: 'KNN Neighbors' },
  { id: 'decision-tree', label: 'Decision Tree Split' },
  { id: 'kmeans', label: 'K-Means Clustering' },
  { id: 'hierarchical', label: 'Hierarchical Dendrogram' },
  { id: 'pca', label: 'PCA Projection' },
  { id: 'confusion-matrix', label: 'Confusion Matrix & ROC' },
  { id: 'dbscan', label: 'DBSCAN Density' },
  { id: 'q-learning', label: 'Q-Learning GridWorld' },
];

const DT_CANDIDATES = [1.6, 2.4, 3.2, 4.0, 4.65, 5.4, 6.2, 7.1, 4.65];
const CM_THRESHOLDS = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1];

export function InteractiveVisualLab({ initialLabId = 'linear-regression', hideSelector = false }: InteractiveVisualLabProps) {
  const [labId, setLabId] = useState<VisualLabId>(initialLabId);
  const [playing, setPlaying] = useState(false);
  const [speedMs, setSpeedMs] = useState(700);
  const [step, setStep] = useState(0);

  // Simulator Parameters
  // 1. Linear Regression
  const [lrPoints, setLrPoints] = useState([
    { x: 1.5, y: 2.2 },
    { x: 2.8, y: 3.9 },
    { x: 4.0, y: 4.6 },
    { x: 5.5, y: 6.4 },
    { x: 7.0, y: 7.5 },
    { x: 8.5, y: 8.9 },
  ]);
  const [lrQueryX, setLrQueryX] = useState(6.2);

  // 2. Gradient Descent
  const [gdAlpha, setGdAlpha] = useState(0.2);
  const [gdStartW, setGdStartW] = useState(7.5);

  // 3. KNN
  const [knnK, setKnnK] = useState(3);
  const [knnQx, setKnnQx] = useState(4.8);
  const [knnQy, setKnnQy] = useState(4.8);

  // 4. Decision Tree Split
  const [dtSplitX, setDtSplitX] = useState(4.5);
  const [dtSweepMode, setDtSweepMode] = useState(true);

  // 5. K-Means
  const [kmK, setKmK] = useState(3);

  // 6. Hierarchical
  const [hierLinkage, setHierLinkage] = useState<'ward' | 'complete' | 'average' | 'single'>('ward');
  const [hierK, setHierK] = useState(3);

  // 7. PCA
  const [pcaAngleDeg, setPcaAngleDeg] = useState(35);

  // 8. Confusion Matrix Threshold
  const [cmThreshold, setCmThreshold] = useState(0.5);
  const [cmSweepMode, setCmSweepMode] = useState(true);

  // 9. DBSCAN
  const [dbEps, setDbEps] = useState(1.6);
  const [dbMinPts, setDbMinPts] = useState(3);

  // 10. Q-Learning
  const [qlAlpha, setQlAlpha] = useState(0.5);
  const [qlGamma, setQlGamma] = useState(0.9);
  const [qlEps, setQlEps] = useState(0.25);

  useEffect(() => {
    setLabId(initialLabId);
    setStep(0);
    setPlaying(false);
  }, [initialLabId]);

  // ==================== REAL COMPUTATIONS FOR EACH SIMULATOR ====================

  // 1. Linear Regression Trajectory
  const lrCalc = useMemo(() => {
    const n = lrPoints.length;
    const mx = lrPoints.reduce((s, p) => s + p.x, 0) / n;
    const my = lrPoints.reduce((s, p) => s + p.y, 0) / n;
    const num = lrPoints.reduce((s, p) => s + (p.x - mx) * (p.y - my), 0);
    const den = lrPoints.reduce((s, p) => s + (p.x - mx) ** 2, 0) || 1;
    const optM = num / den;
    const optB = my - optM * mx;

    const frac = step / 12;
    const m = optM * frac;
    const b = my - m * mx;
    const preds = lrPoints.map((p) => m * p.x + b);
    const residuals = lrPoints.map((p, i) => p.y - preds[i]);
    const mse = residuals.reduce((s, r) => s + r * r, 0) / n;
    const sst = lrPoints.reduce((s, p) => s + (p.y - my) ** 2, 0) || 1;
    const r2 = 1 - (mse * n) / sst;
    const queryPred = m * lrQueryX + b;
    return { mx, my, m, b, optM, optB, mse, r2, residuals, queryPred };
  }, [lrPoints, step, lrQueryX]);

  // 2. Gradient Descent Trajectory on J(w) = (w - 2)^2 + 1
  const gdCalc = useMemo(() => {
    const history: { t: number; w: number; cost: number; grad: number }[] = [];
    let w = gdStartW;
    for (let t = 0; t <= step; t++) {
      const cost = (w - 2) ** 2 + 1;
      const grad = 2 * (w - 2);
      history.push({ t, w, cost, grad });
      w = w - gdAlpha * grad;
      if (!Number.isFinite(w) || Math.abs(w) > 50) break;
    }
    return { history, current: history[history.length - 1] };
  }, [gdStartW, gdAlpha, step]);

  // 3. KNN Data & Distances
  const knnData = useMemo(() => {
    const pts = [
      { x: 1.5, y: 2.0, label: 'Class A' },
      { x: 2.5, y: 3.0, label: 'Class A' },
      { x: 3.2, y: 1.8, label: 'Class A' },
      { x: 4.0, y: 3.2, label: 'Class A' },
      { x: 6.2, y: 6.5, label: 'Class B' },
      { x: 7.4, y: 5.8, label: 'Class B' },
      { x: 8.2, y: 7.6, label: 'Class B' },
      { x: 6.0, y: 8.0, label: 'Class B' },
    ];
    const withDist = pts.map((p, idx) => ({
      ...p,
      id: idx + 1,
      dist: Math.sqrt((p.x - knnQx) ** 2 + (p.y - knnQy) ** 2),
    }));
    const sorted = [...withDist].sort((a, b) => a.dist - b.dist);
    const kPts = sorted.slice(0, knnK);
    const radius = kPts[kPts.length - 1]?.dist ?? 1;
    const votesA = kPts.filter((p) => p.label === 'Class A').length;
    const votesB = kPts.filter((p) => p.label === 'Class B').length;
    const winner = votesA >= votesB ? 'Class A' : 'Class B';
    return { withDist, sorted, kPts, radius, votesA, votesB, winner };
  }, [knnQx, knnQy, knnK]);

  // 4. Decision Tree Split Metrics (sweeps candidates with `step` unless slider adjusted manually)
  const activeDtX = dtSweepMode && step > 0 ? DT_CANDIDATES[Math.min(step, DT_CANDIDATES.length - 1)] : dtSplitX;
  const dtCalc = useMemo(() => {
    const pts = [
      { x: 1.2, y: 2.0, cls: 0 },
      { x: 2.0, y: 3.1, cls: 0 },
      { x: 2.8, y: 1.5, cls: 0 },
      { x: 3.6, y: 4.2, cls: 0 },
      { x: 4.2, y: 2.5, cls: 0 },
      { x: 5.1, y: 6.0, cls: 1 },
      { x: 5.8, y: 7.2, cls: 1 },
      { x: 6.7, y: 5.5, cls: 1 },
      { x: 7.5, y: 8.1, cls: 1 },
      { x: 8.4, y: 6.8, cls: 1 },
      { x: 3.9, y: 7.4, cls: 1 },
      { x: 6.1, y: 2.8, cls: 0 },
    ];
    const gini = (arr: typeof pts) => {
      if (arr.length === 0) return 0;
      const p1 = arr.filter((p) => p.cls === 1).length / arr.length;
      const p0 = 1 - p1;
      return 1 - (p1 * p1 + p0 * p0);
    };
    const entropy = (arr: typeof pts) => {
      if (arr.length === 0) return 0;
      const p1 = arr.filter((p) => p.cls === 1).length / arr.length;
      const p0 = 1 - p1;
      return (p1 > 0 ? -p1 * Math.log2(p1) : 0) + (p0 > 0 ? -p0 * Math.log2(p0) : 0);
    };
    const left = pts.filter((p) => p.x <= activeDtX);
    const right = pts.filter((p) => p.x > activeDtX);
    const gParent = gini(pts);
    const hParent = entropy(pts);
    const gWeighted = (left.length / pts.length) * gini(left) + (right.length / pts.length) * gini(right);
    const hWeighted = (left.length / pts.length) * entropy(left) + (right.length / pts.length) * entropy(right);
    return {
      pts,
      left,
      right,
      gParent,
      hParent,
      gLeft: gini(left),
      gRight: gini(right),
      gWeighted,
      giniGain: gParent - gWeighted,
      infoGain: hParent - hWeighted,
    };
  }, [activeDtX]);

  // 5. K-Means Simulation
  const kmCalc = useMemo(() => {
    const pts = [
      [1.5, 2.0], [2.0, 1.5], [2.4, 2.6], [1.8, 3.0],
      [7.2, 7.8], [8.0, 8.2], [7.6, 8.6], [8.5, 7.5],
      [2.2, 7.8], [3.0, 8.2], [2.5, 8.8], [1.8, 8.1],
    ];
    const res = runKMeans(pts, kmK, 12);
    const idx = Math.min(step, Math.max(0, res.history.length - 1));
    const frame = res.history[idx] ?? { centroids: res.centroids, assignments: res.assignments, inertia: res.inertia };
    return { pts, frame, totalIters: res.history.length };
  }, [kmK, step]);

  // 6. Hierarchical Clustering Simulation
  const hierCalc = useMemo(() => {
    const pts = [
      [1.5, 2.0], [2.2, 2.5], [1.9, 1.4],
      [7.3, 7.6], [8.1, 8.3], [7.8, 7.1],
      [2.3, 7.9], [3.0, 8.4], [1.8, 8.5],
    ];
    const res = runHierarchicalClustering(pts, hierLinkage, hierK);
    const frameIdx = Math.min(step, Math.max(0, res.steps.length - 1));
    const frame = res.steps[frameIdx];

    // Precompute leaf X positions for SVG dendrogram
    const leafPositions: Record<number, number> = {};
    let maxHeight = 1;
    if (res.root) {
      maxHeight = Math.max(1, res.root.height);
      const leaves: number[] = [];
      const collect = (node: DendrogramNode) => {
        if (!node.left && !node.right) {
          leaves.push(node.id);
          return;
        }
        if (node.left) collect(node.left);
        if (node.right) collect(node.right);
      };
      collect(res.root);
      leaves.forEach((id, idx) => {
        leafPositions[id] = 35 + (idx / Math.max(1, leaves.length - 1)) * 230;
      });
    }
    return { pts, res, frame, leafPositions, maxHeight };
  }, [hierLinkage, hierK, step]);

  // 7. PCA Simulation
  const pcaCalc = useMemo(() => {
    const rad = (pcaAngleDeg * Math.PI) / 180;
    const raw = [
      [-3.0, -0.5], [-2.0, 0.3], [-1.2, -0.4], [-0.4, 0.6],
      [0.5, -0.5], [1.3, 0.4], [2.2, -0.3], [3.1, 0.5],
    ];
    const rotated = raw.map(([u, v]) => [
      5 + u * Math.cos(rad) - v * Math.sin(rad),
      5 + u * Math.sin(rad) + v * Math.cos(rad),
    ]);
    const res = runPCA(rotated, 2);
    return { rotated, res };
  }, [pcaAngleDeg]);

  // 8. Confusion Matrix & ROC (sweeps threshold across ROC when stepping)
  const activeCmThresh = cmSweepMode && step > 0 ? CM_THRESHOLDS[Math.min(step, CM_THRESHOLDS.length - 1)] : cmThreshold;
  const cmCalc = useMemo(() => {
    const samples = [
      { id: 1, y: 1, p: 0.94 }, { id: 2, y: 1, p: 0.88 }, { id: 3, y: 1, p: 0.81 },
      { id: 4, y: 1, p: 0.72 }, { id: 5, y: 1, p: 0.63 }, { id: 6, y: 1, p: 0.47 },
      { id: 7, y: 1, p: 0.38 }, { id: 8, y: 1, p: 0.21 },
      { id: 9, y: 0, p: 0.76 }, { id: 10, y: 0, p: 0.58 }, { id: 11, y: 0, p: 0.44 },
      { id: 12, y: 0, p: 0.35 }, { id: 13, y: 0, p: 0.29 }, { id: 14, y: 0, p: 0.19 },
      { id: 15, y: 0, p: 0.12 }, { id: 16, y: 0, p: 0.06 },
    ];
    let tp = 0, tn = 0, fp = 0, fn = 0;
    samples.forEach((s) => {
      const pred = s.p >= activeCmThresh ? 1 : 0;
      if (s.y === 1 && pred === 1) tp++;
      else if (s.y === 0 && pred === 0) tn++;
      else if (s.y === 0 && pred === 1) fp++;
      else fn++;
    });
    const acc = (tp + tn) / samples.length;
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    const spec = tn + fp > 0 ? tn / (tn + fp) : 0;
    const fpr = 1 - spec;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;

    const rocPts = [1.01, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0].map((th) => {
      let t = 0, f = 0, totP = 8, totN = 8;
      samples.forEach((s) => {
        if (s.p >= th) {
          if (s.y === 1) t++;
          else f++;
        }
      });
      return { tpr: t / totP, fpr: f / totN };
    });

    return { tp, tn, fp, fn, acc, prec, rec, spec, fpr, f1, rocPts };
  }, [activeCmThresh]);

  // 9. DBSCAN Step-by-Step Expansion
  const dbCalc = useMemo(() => {
    const pts = [
      [1.8, 2.2], [2.4, 2.8], [3.0, 2.1], [2.2, 1.6], [1.5, 1.5],
      [7.0, 7.2], [7.8, 7.6], [8.2, 6.8], [7.4, 6.4], [8.5, 7.4],
      [5.0, 2.0], [1.2, 8.5],
    ];
    const res = runDBSCANWithHistory(pts, dbEps, dbMinPts);
    const frame = res.history[Math.min(step, res.history.length - 1)] ?? res.history[0];
    return { pts, frame, totalFrames: res.history.length };
  }, [dbEps, dbMinPts, step]);

  // 10. Q-Learning 4x4 GridWorld
  const qlCalc = useMemo(() => {
    const actions = ['U', 'R', 'D', 'L'] as const;
    const Q: number[][][] = Array.from({ length: 4 }, () =>
      Array.from({ length: 4 }, () => [0, 0, 0, 0]),
    );
    let r = 0, c = 0;
    let seed = 77;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };
    let lastEvent = 'Agent waiting at Start (0, 0). Click Play or Next Step!';

    for (let t = 0; t < step; t++) {
      let aIdx = 0;
      if (rand() < qlEps) {
        aIdx = Math.floor(rand() * 4);
      } else {
        const rowQ = Q[r][c];
        let best = -Infinity;
        rowQ.forEach((val, idx) => {
          if (val > best) {
            best = val;
            aIdx = idx;
          }
        });
      }
      let nr = r, nc = c;
      if (aIdx === 0) nr = Math.max(0, r - 1);
      if (aIdx === 1) nc = Math.min(3, c + 1);
      if (aIdx === 2) nr = Math.min(3, r + 1);
      if (aIdx === 3) nc = Math.max(0, c - 1);
      if ((nr === 1 && nc === 1) || (nr === 2 && nc === 2)) {
        nr = r;
        nc = c;
      }

      let reward = -0.2;
      let terminal = false;
      if (nr === 3 && nc === 3) {
        reward = 10;
        terminal = true;
      } else if (nr === 1 && nc === 3) {
        reward = -10;
        terminal = true;
      }

      const maxNext = terminal ? 0 : Math.max(...Q[nr][nc]);
      const oldQ = Q[r][c][aIdx];
      Q[r][c][aIdx] = oldQ + qlAlpha * (reward + qlGamma * maxNext - oldQ);
      lastEvent = `Step ${t + 1}: (${r},${c}) --${actions[aIdx]}--> (${nr},${nc}) | r=${reward} | Q: ${oldQ.toFixed(2)} → ${Q[r][c][aIdx].toFixed(2)}`;

      if (terminal) {
        r = 0;
        c = 0;
      } else {
        r = nr;
        c = nc;
      }
    }
    return { Q, agentPos: [r, c] as [number, number], lastEvent, actions };
  }, [step, qlAlpha, qlGamma, qlEps]);

  const maxStep = useMemo(() => {
    switch (labId) {
      case 'linear-regression':
        return 12;
      case 'cost-function':
        return 1;
      case 'gradient-descent':
        return 15;
      case 'knn':
        return 4;
      case 'decision-tree':
        return DT_CANDIDATES.length - 1;
      case 'kmeans':
        return Math.max(1, kmCalc.totalIters - 1);
      case 'hierarchical':
        return Math.max(1, hierCalc.res.steps.length - 1);
      case 'pca':
        return 4;
      case 'confusion-matrix':
        return CM_THRESHOLDS.length - 1;
      case 'dbscan':
        return Math.max(1, dbCalc.totalFrames - 1);
      case 'q-learning':
        return 30;
    }
  }, [labId, kmCalc.totalIters, hierCalc.res.steps.length, dbCalc.totalFrames]);

  useEffect(() => {
    if (!playing || labId === 'cost-function') return;
    const id = window.setInterval(() => {
      setStep((prev) => {
        if (prev >= maxStep) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, speedMs);
    return () => window.clearInterval(id);
  }, [playing, speedMs, maxStep, labId]);

  const handleReset = () => {
    setPlaying(false);
    setStep(0);
    setLrPoints([
      { x: 1.5, y: 2.2 },
      { x: 2.8, y: 3.9 },
      { x: 4.0, y: 4.6 },
      { x: 5.5, y: 6.4 },
      { x: 7.0, y: 7.5 },
      { x: 8.5, y: 8.9 },
    ]);
    setLrQueryX(6.2);
    setGdAlpha(0.2);
    setGdStartW(7.5);
    setKnnK(3);
    setKnnQx(4.8);
    setKnnQy(4.8);
    setDtSplitX(4.5);
    setDtSweepMode(true);
    setKmK(3);
    setHierLinkage('ward');
    setHierK(3);
    setPcaAngleDeg(35);
    setCmThreshold(0.5);
    setCmSweepMode(true);
    setDbEps(1.6);
    setDbMinPts(3);
    setQlAlpha(0.5);
    setQlGamma(0.9);
    setQlEps(0.25);
  };

  const toX = (val: number) => 40 + (val / 10) * 380;
  const toY = (val: number) => 260 - (val / 10) * 230;

  // Helper to compute dendrogram node x-position and draw SVG branches recursively
  const renderDendrogramNode = (
    node: DendrogramNode,
    activeMergeIds: Set<number>,
  ): { x: number; y: number; elements: ReactElement[] } => {
    const mapY = (h: number) => 195 - (h / Math.max(0.5, hierCalc.maxHeight)) * 165;
    if (!node.left || !node.right) {
      const lx = hierCalc.leafPositions[node.id] ?? 150;
      const ly = mapY(0);
      return {
        x: lx,
        y: ly,
        elements: [
          <g key={`leaf-${node.id}`}>
            <circle cx={lx} cy={ly} r="4" fill="#38bdf8" />
            <text x={lx} y={ly + 14} fill="#94a3b8" fontSize="9" textAnchor="middle">
              #{node.id + 1}
            </text>
          </g>,
        ],
      };
    }

    const leftRes = renderDendrogramNode(node.left, activeMergeIds);
    const rightRes = renderDendrogramNode(node.right, activeMergeIds);
    const nx = (leftRes.x + rightRes.x) / 2;
    const ny = mapY(node.height);
    const isMerged = activeMergeIds.has(node.id);
    const stroke = isMerged ? '#F2542D' : '#334155';
    const width = isMerged ? 2.2 : 1.2;

    return {
      x: nx,
      y: ny,
      elements: [
        ...leftRes.elements,
        ...rightRes.elements,
        <g key={`branch-${node.id}`}>
          <line x1={leftRes.x} y1={leftRes.y} x2={leftRes.x} y2={ny} stroke={stroke} strokeWidth={width} />
          <line x1={rightRes.x} y1={rightRes.y} x2={rightRes.x} y2={ny} stroke={stroke} strokeWidth={width} />
          <line x1={leftRes.x} y1={ny} x2={rightRes.x} y2={ny} stroke={stroke} strokeWidth={width} />
        </g>,
      ],
    };
  };

  const clusterColors = ['#38bdf8', '#F2542D', '#10b981', '#f59e0b'];

  return (
    <div className="bg-[#121216] border border-white/10 rounded-xl p-4 sm:p-6 space-y-5">
      {/* Lab Selector */}
      {!hideSelector && (
        <div className="flex flex-wrap items-center gap-1.5 p-1.5 bg-[#08080A] rounded-lg border border-white/10">
          {LAB_LIST.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                setLabId(item.id);
                setStep(0);
                setPlaying(false);
              }}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                labId === item.id
                  ? 'bg-[#F2542D] text-white font-semibold'
                  : 'text-slate-300 hover:text-white hover:bg-white/5'
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      )}

      {/* Render Dedicated Cost Function Lab when selected */}
      {labId === 'cost-function' ? (
        <CostFunctionLab />
      ) : (
        <>
          {/* Playback Toolbar (Play, Pause, Next Step, Previous Step, Reset, Speed Control) */}
          <div className="flex flex-wrap items-center justify-between gap-3 bg-[#08080A] border border-white/10 rounded-lg px-4 py-3">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  if (labId === 'decision-tree') setDtSweepMode(true);
                  if (labId === 'confusion-matrix') setCmSweepMode(true);
                  if (step >= maxStep) setStep(0);
                  setPlaying((p) => !p);
                }}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold rounded-lg bg-[#F2542D] text-white hover:bg-[#e04722] cursor-pointer whitespace-nowrap shrink-0"
              >
                {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                {playing ? 'Pause' : 'Play'}
              </button>

              <button
                type="button"
                disabled={step === 0}
                onClick={() => {
                  setPlaying(false);
                  if (labId === 'decision-tree') setDtSweepMode(true);
                  if (labId === 'confusion-matrix') setCmSweepMode(true);
                  setStep((s) => Math.max(0, s - 1));
                }}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-white/15 text-slate-200 hover:bg-white/5 disabled:opacity-40 cursor-pointer"
              >
                <SkipBack className="w-3.5 h-3.5" />
                Prev Step
              </button>

              <button
                type="button"
                disabled={step >= maxStep}
                onClick={() => {
                  setPlaying(false);
                  if (labId === 'decision-tree') setDtSweepMode(true);
                  if (labId === 'confusion-matrix') setCmSweepMode(true);
                  setStep((s) => Math.min(maxStep, s + 1));
                }}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-white/15 text-slate-200 hover:bg-white/5 disabled:opacity-40 cursor-pointer"
              >
                Next Step
                <SkipForward className="w-3.5 h-3.5" />
              </button>

              <button
                type="button"
                onClick={handleReset}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-white/15 text-slate-300 hover:text-white hover:bg-white/5 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset
              </button>
            </div>

            <div className="flex items-center gap-4 text-xs text-slate-300">
              <label className="inline-flex items-center gap-2">
                <span>Speed:</span>
                <select
                  value={speedMs}
                  onChange={(e) => setSpeedMs(Number(e.target.value))}
                  className="px-2 py-1 rounded bg-[#121216] border border-white/15 text-xs text-white"
                >
                  <option value={1100}>0.5× Slow</option>
                  <option value={700}>1.0× Normal</option>
                  <option value={300}>2.5× Fast</option>
                </select>
              </label>
              <span className="font-mono tabular-nums text-[#F2542D] font-semibold">
                Step {step} / {maxStep}
              </span>
            </div>
          </div>

          {/* Two-Zone Sandbox Layout: Left Interactive Stage (65%) + Right Controls & Calculations (35%) */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
            {/* LEFT STAGE */}
            <div className="lg:col-span-7 bg-[#08080A] border border-white/10 rounded-xl p-4 flex flex-col justify-center">
              {labId === 'linear-regression' && (
                <svg viewBox="0 0 440 290" className="w-full h-auto">
                  <line x1="40" y1="260" x2="420" y2="260" stroke="#334155" strokeWidth="1.5" />
                  <line x1="40" y1="30" x2="40" y2="260" stroke="#334155" strokeWidth="1.5" />
                  {lrPoints.map((p, idx) => (
                    <line
                      key={`res-${idx}`}
                      x1={toX(p.x)}
                      y1={toY(p.y)}
                      x2={toX(p.x)}
                      y2={toY(lrCalc.m * p.x + lrCalc.b)}
                      stroke="#f43f5e"
                      strokeWidth="1.5"
                      strokeDasharray="3 3"
                    />
                  ))}
                  <line
                    x1={toX(0)}
                    y1={toY(lrCalc.b)}
                    x2={toX(10)}
                    y2={toY(lrCalc.m * 10 + lrCalc.b)}
                    stroke="#F2542D"
                    strokeWidth="3"
                  />
                  {lrPoints.map((p, idx) => (
                    <circle key={idx} cx={toX(p.x)} cy={toY(p.y)} r="5.5" fill="#38bdf8" stroke="#08080A" strokeWidth="1.5" />
                  ))}
                  <circle cx={toX(lrQueryX)} cy={toY(lrCalc.queryPred)} r="6.5" fill="#10b981" stroke="#fff" strokeWidth="1.5" />
                </svg>
              )}

              {labId === 'gradient-descent' && (
                <svg viewBox="0 0 440 290" className="w-full h-auto">
                  <line x1="40" y1="255" x2="420" y2="255" stroke="#334155" strokeWidth="1.5" />
                  <line x1="40" y1="25" x2="40" y2="255" stroke="#334155" strokeWidth="1.5" />
                  <text x="230" y="278" fill="#94a3b8" fontSize="11" textAnchor="middle">Weight w (Global Minimum at w* = 2)</text>
                  <polyline
                    fill="none"
                    stroke="#38bdf8"
                    strokeWidth="2.5"
                    points={Array.from({ length: 61 }, (_, i) => {
                      const w = -4 + i * 0.2;
                      const c = (w - 2) ** 2 + 1;
                      const sx = 40 + ((w + 4) / 12) * 380;
                      const sy = 255 - Math.min(40, c) * 5.2;
                      return `${sx},${sy}`;
                    }).join(' ')}
                  />
                  {gdCalc.history.map((pt, i) => {
                    const sx = 40 + ((pt.w + 4) / 12) * 380;
                    const sy = 255 - Math.min(40, pt.cost) * 5.2;
                    const isLast = i === gdCalc.history.length - 1;
                    return (
                      <circle
                        key={i}
                        cx={sx}
                        cy={sy}
                        r={isLast ? 7 : 3.5}
                        fill={isLast ? '#F2542D' : '#f59e0b'}
                        stroke="#08080A"
                        strokeWidth="1.5"
                      />
                    );
                  })}
                </svg>
              )}

              {/* Step-by-step KNN (5 real execution stages 0..4) */}
              {labId === 'knn' && (
                <svg viewBox="0 0 440 290" className="w-full h-auto">
                  <line x1="40" y1="260" x2="420" y2="260" stroke="#334155" strokeWidth="1.5" />
                  <line x1="40" y1="30" x2="40" y2="260" stroke="#334155" strokeWidth="1.5" />
                  {/* Step >= 1: Measure distance to ALL training points */}
                  {step === 1 &&
                    knnData.withDist.map((p) => (
                      <g key={`all-${p.id}`}>
                        <line x1={toX(knnQx)} y1={toY(knnQy)} x2={toX(p.x)} y2={toY(p.y)} stroke="#475569" strokeWidth="1.2" strokeDasharray="3 3" />
                        <text
                          x={(toX(knnQx) + toX(p.x)) / 2}
                          y={(toY(knnQy) + toY(p.y)) / 2 - 4}
                          fill="#94a3b8"
                          fontSize="9"
                          textAnchor="middle"
                        >
                          {p.dist.toFixed(1)}
                        </text>
                      </g>
                    ))}
                  {/* Step >= 2: Draw K-neighborhood ring & nearest lines */}
                  {step >= 2 && (
                    <>
                      <circle
                        cx={toX(knnQx)}
                        cy={toY(knnQy)}
                        r={(knnData.radius / 10) * 380}
                        fill="rgba(242, 84, 45, 0.08)"
                        stroke="#F2542D"
                        strokeDasharray="4 4"
                        strokeWidth="1.8"
                      />
                      {knnData.kPts.map((p) => (
                        <g key={`l-${p.id}`}>
                          <line x1={toX(knnQx)} y1={toY(knnQy)} x2={toX(p.x)} y2={toY(p.y)} stroke="#38bdf8" strokeWidth="1.8" />
                          <circle cx={toX(p.x)} cy={toY(p.y)} r="9.5" fill="none" stroke="#F2542D" strokeWidth="1.5" />
                        </g>
                      ))}
                    </>
                  )}
                  {knnData.withDist.map((p) => (
                    <circle
                      key={p.id}
                      cx={toX(p.x)}
                      cy={toY(p.y)}
                      r="6"
                      fill={p.label === 'Class A' ? '#38bdf8' : '#10b981'}
                      stroke="#08080A"
                      strokeWidth="1.5"
                    />
                  ))}
                  {/* Query Point: yellow until Step 4 where it adopts winning class color */}
                  <circle
                    cx={toX(knnQx)}
                    cy={toY(knnQy)}
                    r="8"
                    fill={step >= 4 ? (knnData.winner === 'Class A' ? '#38bdf8' : '#10b981') : '#f59e0b'}
                    stroke="#fff"
                    strokeWidth="2"
                  />
                  <text x="230" y="280" fill="#94a3b8" fontSize="10" textAnchor="middle">
                    {step === 0 && 'Step 0: Query placed. Press Next Step to measure Euclidean distances.'}
                    {step === 1 && 'Step 1: Compute distance from Query to all 8 labeled samples.'}
                    {step === 2 && `Step 2: Draw radius enclosing the K=${knnK} nearest neighbors.`}
                    {step === 3 && `Step 3: Count neighbor votes → Class A: ${knnData.votesA}, Class B: ${knnData.votesB}.`}
                    {step >= 4 && `Step 4: Majority Vote Winner = ${knnData.winner}!`}
                  </text>
                </svg>
              )}

              {/* Step-by-step Decision Tree Candidate Threshold Search */}
              {labId === 'decision-tree' && (
                <svg viewBox="0 0 440 290" className="w-full h-auto">
                  <rect x={toX(0)} y={toY(10)} width={Math.max(0, toX(activeDtX) - toX(0))} height={230} fill="rgba(56, 189, 248, 0.08)" />
                  <rect x={toX(activeDtX)} y={toY(10)} width={Math.max(0, toX(10) - toX(activeDtX))} height={230} fill="rgba(16, 185, 129, 0.08)" />
                  <line x1="40" y1="260" x2="420" y2="260" stroke="#334155" strokeWidth="1.5" />
                  <line x1="40" y1="30" x2="40" y2="260" stroke="#334155" strokeWidth="1.5" />
                  <line x1={toX(activeDtX)} y1={toY(10)} x2={toX(activeDtX)} y2={toY(0)} stroke="#F2542D" strokeWidth="2.5" strokeDasharray="5 4" />
                  {dtCalc.pts.map((p, i) => (
                    <circle key={i} cx={toX(p.x)} cy={toY(p.y)} r="6" fill={p.cls === 0 ? '#38bdf8' : '#10b981'} stroke="#08080A" strokeWidth="1.5" />
                  ))}
                  <text x="230" y="280" fill="#94a3b8" fontSize="10" textAnchor="middle">
                    Testing Split X ≤ {activeDtX.toFixed(2)} | Gini Gain = {dtCalc.giniGain.toFixed(4)} {step === maxStep ? '(Best Split Found!)' : ''}
                  </text>
                </svg>
              )}

              {/* K-Means Step-by-Step */}
              {labId === 'kmeans' && (
                <svg viewBox="0 0 440 290" className="w-full h-auto">
                  <line x1="40" y1="260" x2="420" y2="260" stroke="#334155" strokeWidth="1.5" />
                  <line x1="40" y1="30" x2="40" y2="260" stroke="#334155" strokeWidth="1.5" />
                  {kmCalc.pts.map((p, i) => {
                    const cid = kmCalc.frame.assignments[i] ?? 0;
                    const cent = kmCalc.frame.centroids[cid];
                    return (
                      <g key={i}>
                        {cent && (
                          <line x1={toX(p[0])} y1={toY(p[1])} x2={toX(cent[0])} y2={toY(cent[1])} stroke={clusterColors[cid % 4]} opacity="0.4" strokeWidth="1.3" />
                        )}
                        <circle cx={toX(p[0])} cy={toY(p[1])} r="5.5" fill={clusterColors[cid % 4]} stroke="#08080A" strokeWidth="1.5" />
                      </g>
                    );
                  })}
                  {kmCalc.frame.centroids.map((c, ci) => (
                    <g key={`c-${ci}`}>
                      <circle cx={toX(c[0])} cy={toY(c[1])} r="10.5" fill="none" stroke={clusterColors[ci % 4]} strokeWidth="2.5" />
                      <circle cx={toX(c[0])} cy={toY(c[1])} r="3.5" fill="#fff" />
                    </g>
                  ))}
                  <text x="230" y="280" fill="#94a3b8" fontSize="10" textAnchor="middle">
                    Iteration {step}: Assign each point to nearest centroid, then recenter mean (SSE = {kmCalc.frame.inertia.toFixed(2)})
                  </text>
                </svg>
              )}

              {/* Hierarchical Agglomerative Clustering + Live Dendrogram */}
              {labId === 'hierarchical' && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <svg viewBox="0 0 300 230" className="w-full h-auto bg-[#0D0D11] rounded-lg border border-white/10">
                    <line x1="25" y1="200" x2="280" y2="200" stroke="#334155" />
                    <line x1="25" y1="20" x2="25" y2="200" stroke="#334155" />
                    {hierCalc.pts.map((p, i) => {
                      const hx = 25 + (p[0] / 10) * 255;
                      const hy = 200 - (p[1] / 10) * 180;
                      const cid = hierCalc.frame?.assignments[i] ?? i;
                      const col = clusterColors[cid % clusterColors.length];
                      return (
                        <g key={i}>
                          <circle cx={hx} cy={hy} r="6.5" fill={col} stroke="#08080A" strokeWidth="1.5" />
                          <text x={hx} y={hy - 9} fill="#cbd5e1" fontSize="9" textAnchor="middle">#{i + 1}</text>
                        </g>
                      );
                    })}
                    <text x="150" y="220" fill="#94a3b8" fontSize="9.5" textAnchor="middle">
                      Active Clusters: {hierCalc.frame?.clusterCount ?? hierCalc.pts.length} ({hierLinkage.toUpperCase()} Linkage)
                    </text>
                  </svg>

                  <svg viewBox="0 0 300 230" className="w-full h-auto bg-[#0D0D11] rounded-lg border border-white/10">
                    {hierCalc.res.root && (() => {
                      const activeMergeIds = new Set(
                        hierCalc.res.steps.slice(1, step + 1).map((s) => s.newClusterId),
                      );
                      const rendered = renderDendrogramNode(hierCalc.res.root, activeMergeIds);
                      const cutStep = hierCalc.res.steps[Math.max(0, hierCalc.res.steps.length - hierK)];
                      const cutH = cutStep?.distance ?? 0;
                      const cutY = 195 - (cutH / Math.max(0.5, hierCalc.maxHeight)) * 165;
                      return (
                        <>
                          {rendered.elements}
                          <line x1="15" y1={cutY} x2="285" y2={cutY} stroke="#10b981" strokeDasharray="4 3" strokeWidth="1.5" />
                          <text x="282" y={cutY - 4} fill="#10b981" fontSize="8.5" textAnchor="end">
                            Cut K={hierK}
                          </text>
                        </>
                      );
                    })()}
                    <text x="150" y="222" fill="#94a3b8" fontSize="9.5" textAnchor="middle">
                      Dendrogram (Coral Branches = Merged up to Step {step})
                    </text>
                  </svg>
                </div>
              )}

              {/* Step-by-step PCA (5 stages 0..4) */}
              {labId === 'pca' && (
                <svg viewBox="0 0 440 290" className="w-full h-auto">
                  <line x1="40" y1="260" x2="420" y2="260" stroke="#334155" strokeWidth="1.5" />
                  <line x1="40" y1="30" x2="40" y2="260" stroke="#334155" strokeWidth="1.5" />
                  {(() => {
                    const mx = pcaCalc.res.mean[0] ?? 5;
                    const my = pcaCalc.res.mean[1] ?? 5;
                    const v1 = pcaCalc.res.components[0] ?? [1, 0];
                    const v2 = pcaCalc.res.components[1] ?? [0, 1];
                    return (
                      <>
                        {step >= 2 && (
                          <>
                            <line
                              x1={toX(mx - 4.2 * v1[0])}
                              y1={toY(my - 4.2 * v1[1])}
                              x2={toX(mx + 4.2 * v1[0])}
                              y2={toY(my + 4.2 * v1[1])}
                              stroke="#F2542D"
                              strokeWidth="2.6"
                            />
                            <line
                              x1={toX(mx - 2.0 * v2[0])}
                              y1={toY(my - 2.0 * v2[1])}
                              x2={toX(mx + 2.0 * v2[0])}
                              y2={toY(my + 2.0 * v2[1])}
                              stroke="#475569"
                              strokeDasharray="4 4"
                              strokeWidth="1.5"
                            />
                          </>
                        )}
                        {pcaCalc.rotated.map((p, idx) => {
                          const z = pcaCalc.res.projected[idx]?.[0] ?? 0;
                          const px = mx + z * v1[0];
                          const py = my + z * v1[1];
                          return (
                            <g key={idx}>
                              {step >= 3 && (
                                <line x1={toX(p[0])} y1={toY(p[1])} x2={toX(px)} y2={toY(py)} stroke="#f59e0b" strokeDasharray="3 3" strokeWidth="1.3" />
                              )}
                              <circle cx={toX(p[0])} cy={toY(p[1])} r="5" fill="#38bdf8" opacity={step >= 4 ? 0.35 : 1} />
                              {step >= 4 && (
                                <circle cx={toX(px)} cy={toY(py)} r="4.5" fill="#10b981" stroke="#fff" strokeWidth="1.2" />
                              )}
                            </g>
                          );
                        })}
                        {step >= 1 && (
                          <g>
                            <circle cx={toX(mx)} cy={toY(my)} r="6" fill="none" stroke="#f59e0b" strokeWidth="2" />
                            <circle cx={toX(mx)} cy={toY(my)} r="2.2" fill="#f59e0b" />
                          </g>
                        )}
                        <text x="230" y="280" fill="#94a3b8" fontSize="10" textAnchor="middle">
                          {step === 0 && 'Step 0: Original 2D correlated data cloud.'}
                          {step === 1 && 'Step 1: Center data by computing mean (μx, μy).'}
                          {step === 2 && 'Step 2: Solve covariance eigenvectors → PC1 (Max Variance) & PC2.'}
                          {step === 3 && 'Step 3: Drop orthogonal shadows onto Principal Component 1.'}
                          {step >= 4 && `Step 4: 1D compressed representation retains ${((pcaCalc.res.explainedVarianceRatio[0] ?? 0) * 100).toFixed(1)}% variance!`}
                        </text>
                      </>
                    );
                  })()}
                </svg>
              )}

              {labId === 'confusion-matrix' && (
                <div className="space-y-4">
                  <div className="grid grid-cols-2 gap-3 text-center">
                    <div className="p-4 rounded-lg bg-emerald-950/35 border border-emerald-500/40">
                      <div className="text-xs text-emerald-300">True Positive (TP)</div>
                      <div className="text-2xl font-mono tabular-nums font-bold text-white">{cmCalc.tp}</div>
                    </div>
                    <div className="p-4 rounded-lg bg-rose-950/35 border border-rose-500/40">
                      <div className="text-xs text-rose-300">False Positive (FP)</div>
                      <div className="text-2xl font-mono tabular-nums font-bold text-white">{cmCalc.fp}</div>
                    </div>
                    <div className="p-4 rounded-lg bg-amber-950/35 border border-amber-500/40">
                      <div className="text-xs text-amber-300">False Negative (FN)</div>
                      <div className="text-2xl font-mono tabular-nums font-bold text-white">{cmCalc.fn}</div>
                    </div>
                    <div className="p-4 rounded-lg bg-sky-950/35 border border-sky-500/40">
                      <div className="text-xs text-sky-300">True Negative (TN)</div>
                      <div className="text-2xl font-mono tabular-nums font-bold text-white">{cmCalc.tn}</div>
                    </div>
                  </div>
                  <svg viewBox="0 0 320 150" className="w-full h-auto bg-[#0D0D11] rounded-lg border border-white/10">
                    <line x1="35" y1="125" x2="295" y2="125" stroke="#334155" />
                    <line x1="35" y1="15" x2="35" y2="125" stroke="#334155" />
                    <line x1="35" y1="125" x2="295" y2="15" stroke="#475569" strokeDasharray="3 3" />
                    <polyline
                      fill="none"
                      stroke="#38bdf8"
                      strokeWidth="2.5"
                      points={cmCalc.rocPts.map((pt) => `${35 + pt.fpr * 260},${125 - pt.tpr * 110}`).join(' ')}
                    />
                    <circle cx={35 + cmCalc.fpr * 260} cy={125 - cmCalc.rec * 110} r="6" fill="#F2542D" stroke="#fff" strokeWidth="1.5" />
                    <text x="165" y="142" fill="#94a3b8" fontSize="10" textAnchor="middle">
                      Threshold = {activeCmThresh.toFixed(2)} | FPR = {cmCalc.fpr.toFixed(2)} | TPR = {cmCalc.rec.toFixed(2)}
                    </text>
                  </svg>
                </div>
              )}

              {/* Step-by-Step DBSCAN Expansion */}
              {labId === 'dbscan' && (
                <svg viewBox="0 0 440 290" className="w-full h-auto">
                  <line x1="40" y1="260" x2="420" y2="260" stroke="#334155" strokeWidth="1.5" />
                  <line x1="40" y1="30" x2="40" y2="260" stroke="#334155" strokeWidth="1.5" />
                  {dbCalc.pts.map((p, i) => {
                    const lbl = dbCalc.frame.labels[i];
                    const ptType = dbCalc.frame.pointTypes[i];
                    const isActive = dbCalc.frame.activeIdx === i;
                    const fill =
                      ptType === 'unvisited'
                        ? '#475569'
                        : lbl === -1
                        ? '#f43f5e'
                        : clusterColors[lbl % clusterColors.length];
                    return (
                      <g key={i}>
                        {(ptType === 'core' || isActive) && (
                          <circle
                            cx={toX(p[0])}
                            cy={toY(p[1])}
                            r={(dbEps / 10) * 380}
                            fill={isActive ? 'rgba(242,84,45,0.12)' : 'rgba(56,189,248,0.05)'}
                            stroke={isActive ? '#F2542D' : fill}
                            strokeOpacity={isActive ? 0.9 : 0.35}
                            strokeDasharray="3 3"
                          />
                        )}
                        <circle
                          cx={toX(p[0])}
                          cy={toY(p[1])}
                          r={isActive ? 7.5 : ptType === 'core' ? 6.5 : 5}
                          fill={fill}
                          stroke={isActive ? '#fff' : '#08080A'}
                          strokeWidth={isActive ? 2 : 1.5}
                        />
                      </g>
                    );
                  })}
                  <text x="230" y="280" fill="#94a3b8" fontSize="9.5" textAnchor="middle">
                    {dbCalc.frame.note}
                  </text>
                </svg>
              )}

              {labId === 'q-learning' && (
                <div className="grid grid-cols-4 gap-2 max-w-md mx-auto w-full">
                  {Array.from({ length: 4 }, (_, r) =>
                    Array.from({ length: 4 }, (_, c) => {
                      const isWall = (r === 1 && c === 1) || (r === 2 && c === 2);
                      const isGoal = r === 3 && c === 3;
                      const isTrap = r === 1 && c === 3;
                      const isAgent = qlCalc.agentPos[0] === r && qlCalc.agentPos[1] === c;
                      const qRow = qlCalc.Q[r][c];
                      const maxQ = Math.max(...qRow);
                      const bestIdx = qRow.indexOf(maxQ);
                      const arrows = ['↑', '→', '↓', '←'];
                      return (
                        <div
                          key={`${r}-${c}`}
                          className={`h-16 rounded-lg border flex flex-col items-center justify-center text-xs font-mono tabular-nums ${
                            isWall
                              ? 'bg-white/5 border-white/10 text-slate-500'
                              : isGoal
                              ? 'bg-emerald-950/60 border-emerald-500 text-emerald-300'
                              : isTrap
                              ? 'bg-rose-950/60 border-rose-500 text-rose-300'
                              : isAgent
                              ? 'bg-[#F2542D]/25 border-[#F2542D] text-white'
                              : 'bg-[#121216] border-white/10 text-slate-300'
                          }`}
                        >
                          {isWall ? (
                            <span>WALL</span>
                          ) : isGoal ? (
                            <span>GOAL +10</span>
                          ) : isTrap ? (
                            <span>TRAP -10</span>
                          ) : (
                            <>
                              <span className="font-bold text-sm">{isAgent ? 'AGENT' : arrows[bestIdx]}</span>
                              <span className="text-[11px] text-slate-400">V={maxQ.toFixed(1)}</span>
                            </>
                          )}
                        </div>
                      );
                    }),
                  )}
                </div>
              )}
            </div>

            {/* RIGHT CONTROL & LIVE INTERMEDIATE CALCULATION DECK */}
            <div className="lg:col-span-5 bg-[#08080A] border border-white/10 rounded-xl p-4 flex flex-col justify-between space-y-4">
              <div className="space-y-3">
                <h4 className="font-display text-sm font-bold text-white">Adjustable Parameters</h4>

                {labId === 'linear-regression' && (
                  <label className="block text-xs text-slate-300 space-y-1">
                    <span>Predict Target at Query X = {lrQueryX.toFixed(1)}</span>
                    <input type="range" min="0.5" max="9.5" step="0.1" value={lrQueryX} onChange={(e) => setLrQueryX(Number(e.target.value))} className="w-full accent-[#F2542D]" />
                  </label>
                )}

                {labId === 'gradient-descent' && (
                  <>
                    <label className="block text-xs text-slate-300 space-y-1">
                      <span>Learning Rate α = {gdAlpha.toFixed(2)} {gdAlpha > 0.9 ? '(High — watch oscillation!)' : ''}</span>
                      <input type="range" min="0.05" max="1.05" step="0.05" value={gdAlpha} onChange={(e) => setGdAlpha(Number(e.target.value))} className="w-full accent-[#F2542D]" />
                    </label>
                    <label className="block text-xs text-slate-300 space-y-1">
                      <span>Starting Weight w₀ = {gdStartW.toFixed(1)}</span>
                      <input type="range" min="-3.5" max="7.5" step="0.5" value={gdStartW} onChange={(e) => setGdStartW(Number(e.target.value))} className="w-full accent-[#F2542D]" />
                    </label>
                  </>
                )}

                {labId === 'knn' && (
                  <>
                    <label className="block text-xs text-slate-300 space-y-1">
                      <span>Neighbors K = {knnK}</span>
                      <input type="range" min="1" max="7" step="2" value={knnK} onChange={(e) => setKnnK(Number(e.target.value))} className="w-full accent-[#F2542D]" />
                    </label>
                    <label className="block text-xs text-slate-300 space-y-1">
                      <span>Query X = {knnQx.toFixed(1)}</span>
                      <input type="range" min="1" max="9" step="0.2" value={knnQx} onChange={(e) => setKnnQx(Number(e.target.value))} className="w-full accent-[#F2542D]" />
                    </label>
                    <label className="block text-xs text-slate-300 space-y-1">
                      <span>Query Y = {knnQy.toFixed(1)}</span>
                      <input type="range" min="1" max="9" step="0.2" value={knnQy} onChange={(e) => setKnnQy(Number(e.target.value))} className="w-full accent-[#F2542D]" />
                    </label>
                  </>
                )}

                {labId === 'decision-tree' && (
                  <label className="block text-xs text-slate-300 space-y-1">
                    <span>Manual Split Threshold X ≤ {activeDtX.toFixed(2)}</span>
                    <input
                      type="range"
                      min="1.5"
                      max="8.0"
                      step="0.1"
                      value={activeDtX}
                      onChange={(e) => {
                        setPlaying(false);
                        setDtSweepMode(false);
                        setDtSplitX(Number(e.target.value));
                      }}
                      className="w-full accent-[#F2542D]"
                    />
                  </label>
                )}

                {labId === 'kmeans' && (
                  <label className="block text-xs text-slate-300 space-y-1">
                    <span>Number of Clusters K = {kmK}</span>
                    <input type="range" min="2" max="4" step="1" value={kmK} onChange={(e) => { setKmK(Number(e.target.value)); setStep(0); }} className="w-full accent-[#F2542D]" />
                  </label>
                )}

                {labId === 'hierarchical' && (
                  <>
                    <label className="block text-xs text-slate-300 space-y-1">
                      <span>Linkage Criterion</span>
                      <select
                        value={hierLinkage}
                        onChange={(e) => {
                          setHierLinkage(e.target.value as 'ward' | 'complete' | 'average' | 'single');
                          setStep(0);
                          setPlaying(false);
                        }}
                        className="w-full px-2.5 py-1.5 rounded bg-[#121216] border border-white/15 text-xs text-white"
                      >
                        <option value="ward">Ward (Minimize Variance)</option>
                        <option value="complete">Complete (Max Distance)</option>
                        <option value="average">Average Linkage</option>
                        <option value="single">Single (Min Distance)</option>
                      </select>
                    </label>
                    <label className="block text-xs text-slate-300 space-y-1">
                      <span>Cut Dendrogram at K = {hierK} Clusters</span>
                      <input type="range" min="2" max="4" step="1" value={hierK} onChange={(e) => setHierK(Number(e.target.value))} className="w-full accent-[#F2542D]" />
                    </label>
                  </>
                )}

                {labId === 'pca' && (
                  <label className="block text-xs text-slate-300 space-y-1">
                    <span>Cloud Tilt Angle = {pcaAngleDeg}°</span>
                    <input type="range" min="0" max="150" step="5" value={pcaAngleDeg} onChange={(e) => setPcaAngleDeg(Number(e.target.value))} className="w-full accent-[#F2542D]" />
                  </label>
                )}

                {labId === 'confusion-matrix' && (
                  <label className="block text-xs text-slate-300 space-y-1">
                    <span>Decision Threshold = {activeCmThresh.toFixed(2)}</span>
                    <input
                      type="range"
                      min="0.1"
                      max="0.9"
                      step="0.05"
                      value={activeCmThresh}
                      onChange={(e) => {
                        setPlaying(false);
                        setCmSweepMode(false);
                        setCmThreshold(Number(e.target.value));
                      }}
                      className="w-full accent-[#F2542D]"
                    />
                  </label>
                )}

                {labId === 'dbscan' && (
                  <>
                    <label className="block text-xs text-slate-300 space-y-1">
                      <span>Radius ε (eps) = {dbEps.toFixed(1)}</span>
                      <input type="range" min="0.6" max="3.0" step="0.2" value={dbEps} onChange={(e) => { setDbEps(Number(e.target.value)); setStep(0); setPlaying(false); }} className="w-full accent-[#F2542D]" />
                    </label>
                    <label className="block text-xs text-slate-300 space-y-1">
                      <span>MinPts = {dbMinPts}</span>
                      <input type="range" min="2" max="5" step="1" value={dbMinPts} onChange={(e) => { setDbMinPts(Number(e.target.value)); setStep(0); setPlaying(false); }} className="w-full accent-[#F2542D]" />
                    </label>
                  </>
                )}

                {labId === 'q-learning' && (
                  <>
                    <label className="block text-xs text-slate-300 space-y-1">
                      <span>Learning Rate α = {qlAlpha.toFixed(2)}</span>
                      <input type="range" min="0.1" max="1.0" step="0.1" value={qlAlpha} onChange={(e) => setQlAlpha(Number(e.target.value))} className="w-full accent-[#F2542D]" />
                    </label>
                    <label className="block text-xs text-slate-300 space-y-1">
                      <span>Discount γ = {qlGamma.toFixed(2)} | Explore ε = {qlEps.toFixed(2)}</span>
                      <input type="range" min="0.1" max="0.95" step="0.05" value={qlGamma} onChange={(e) => setQlGamma(Number(e.target.value))} className="w-full accent-[#F2542D]" />
                    </label>
                    <input type="range" min="0.05" max="0.8" step="0.05" value={qlEps} onChange={(e) => setQlEps(Number(e.target.value))} className="w-full accent-sky-400" />
                  </>
                )}
              </div>

              {/* Live Intermediate Calculations & Final Result */}
              <div className="p-3.5 rounded-lg bg-[#121216] border border-white/10 space-y-2 text-xs font-mono tabular-nums">
                <div className="text-[#F2542D] font-semibold font-sans">Live Calculations &amp; Final Result</div>
                {labId === 'linear-regression' && (
                  <div className="space-y-1 text-slate-200">
                    <div>Equation: ŷ = {lrCalc.m.toFixed(3)}x + {lrCalc.b.toFixed(3)}</div>
                    <div>MSE: {lrCalc.mse.toFixed(4)} | R²: {lrCalc.r2.toFixed(4)}</div>
                    <div className="text-emerald-300">Prediction ŷ({lrQueryX.toFixed(1)}) = {lrCalc.queryPred.toFixed(3)}</div>
                  </div>
                )}
                {labId === 'gradient-descent' && gdCalc.current && (
                  <div className="space-y-1 text-slate-200">
                    <div>Current w = {gdCalc.current.w.toFixed(4)}</div>
                    <div>Gradient dJ/dw = {gdCalc.current.grad.toFixed(4)}</div>
                    <div className="text-emerald-300">Cost J(w) = {gdCalc.current.cost.toFixed(4)} (Min = 1.0)</div>
                  </div>
                )}
                {labId === 'knn' && (
                  <div className="space-y-1 text-slate-200">
                    <div>Top {knnK} Distances: {knnData.kPts.map((p) => `${p.dist.toFixed(2)}(${p.label.slice(-1)})`).join(', ')}</div>
                    <div>Votes → A: {knnData.votesA} | B: {knnData.votesB}</div>
                    <div className="text-emerald-300">Final Prediction: {knnData.winner}</div>
                  </div>
                )}
                {labId === 'decision-tree' && (
                  <div className="space-y-1 text-slate-200">
                    <div>Parent Gini: {dtCalc.gParent.toFixed(4)} | Weighted: {dtCalc.gWeighted.toFixed(4)}</div>
                    <div>Gini(Left={dtCalc.left.length}): {dtCalc.gLeft.toFixed(3)} | Gini(Right={dtCalc.right.length}): {dtCalc.gRight.toFixed(3)}</div>
                    <div className="text-emerald-300">Gini Gain = {dtCalc.giniGain.toFixed(4)} | Info Gain = {dtCalc.infoGain.toFixed(4)} bits</div>
                  </div>
                )}
                {labId === 'kmeans' && (
                  <div className="space-y-1 text-slate-200">
                    <div>Cluster Centers: {kmCalc.frame.centroids.map((c, i) => `C${i + 1}(${c[0].toFixed(1)},${c[1].toFixed(1)})`).join(' ')}</div>
                    <div className="text-emerald-300">Inertia (SSE) = {kmCalc.frame.inertia.toFixed(3)}</div>
                  </div>
                )}
                {labId === 'hierarchical' && hierCalc.frame && (
                  <div className="space-y-1 text-slate-200">
                    <div>Remaining Clusters: {hierCalc.frame.clusterCount} / {hierCalc.pts.length}</div>
                    <div>
                      {step === 0
                        ? 'Each point starts as its own singleton cluster.'
                        : `Merged clusters → new group size ${hierCalc.frame.size} at d = ${hierCalc.frame.distance.toFixed(3)}`}
                    </div>
                    <div className="text-emerald-300">Selected Cut K = {hierK} Groups</div>
                  </div>
                )}
                {labId === 'pca' && (
                  <div className="space-y-1 text-slate-200">
                    <div>PC1 Variance: {((pcaCalc.res.explainedVarianceRatio[0] ?? 0) * 100).toFixed(1)}%</div>
                    <div>PC1 Axis: [{(pcaCalc.res.components[0]?.[0] ?? 0).toFixed(3)}, {(pcaCalc.res.components[0]?.[1] ?? 0).toFixed(3)}]</div>
                    <div className="text-emerald-300">PC2 Variance: {((pcaCalc.res.explainedVarianceRatio[1] ?? 0) * 100).toFixed(1)}%</div>
                  </div>
                )}
                {labId === 'confusion-matrix' && (
                  <div className="space-y-1 text-slate-200">
                    <div>Accuracy: {(cmCalc.acc * 100).toFixed(1)}% | Precision: {(cmCalc.prec * 100).toFixed(1)}%</div>
                    <div>Recall: {(cmCalc.rec * 100).toFixed(1)}% | Specificity: {(cmCalc.spec * 100).toFixed(1)}%</div>
                    <div className="text-emerald-300">F1 Score = {(cmCalc.f1 * 100).toFixed(1)}%</div>
                  </div>
                )}
                {labId === 'dbscan' && (
                  <div className="space-y-1 text-slate-200">
                    <div>Clusters So Far: {new Set(dbCalc.frame.labels.filter((l) => l >= 0)).size}</div>
                    <div>
                      Core: {dbCalc.frame.pointTypes.filter((t) => t === 'core').length} | Border:{' '}
                      {dbCalc.frame.pointTypes.filter((t) => t === 'border').length}
                    </div>
                    <div className="text-rose-300">
                      Noise (-1): {dbCalc.frame.pointTypes.filter((t) => t === 'noise').length} | Unvisited:{' '}
                      {dbCalc.frame.pointTypes.filter((t) => t === 'unvisited').length}
                    </div>
                  </div>
                )}
                {labId === 'q-learning' && (
                  <div className="space-y-1 text-slate-200">
                    <div className="text-emerald-300">{qlCalc.lastEvent}</div>
                    <div className="text-slate-400">Agent starts at (0,0) and learns optimal arrows toward +10 Goal.</div>
                  </div>
                )}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
