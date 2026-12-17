import { User } from 'firebase/auth';
import {
  ArrowRight,
  BarChart3,
  BookOpen,
  Calculator,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Compass,
  Database,
  LayoutDashboard,
  LogIn,
  PlayCircle,
  Search,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { useState } from 'react';
import { HeroMLAnimation } from '../components/HeroMLAnimation';
import { ALL_ALGORITHMS } from '../data/algorithms';
import { DATA_SCIENCE_LESSONS, FOUNDATIONS_LESSONS } from '../data/curriculumFoundations';
import { PYTHON_LESSONS } from '../data/curriculumPython';
import { MATH_TOPICS } from '../data/mathUniversity';
import { AppRoute, UserProgress } from '../types';

interface HomePageProps {
  onNavigate: (route: AppRoute, targetId?: string) => void;
  onOpenSearch: () => void;
  onSignInGoogle?: () => void;
  authUser?: User | null;
  isAdminVerified?: boolean;
  progress: UserProgress;
}

const FAQ_ITEMS = [
  {
    q: 'HOW IS ALOK ML LAB DIFFERENT FROM TUTORIAL VIDEOS?',
    a: 'Every topic shows the objective function, plain-English intuition, step-by-step numerical arithmetic, and an interactive simulator where you control Play, Pause, Next/Prev Step, and Reset.',
  },
  {
    q: 'DO I NEED ADVANCED MATH OR PYTHON TO START?',
    a: 'No. We teach Python, NumPy, Pandas, Linear Algebra, Calculus, Probability, and Statistics from absolute zero with hand-worked numerical examples.',
  },
  {
    q: 'CAN I UPLOAD MY OWN CSV OR EXCEL DATASET?',
    a: 'Yes. Upload any CSV/XLSX in the Dataset Lab to inspect missing values, duplicates, IQR and Z-score outliers, leakage-safe train/test splits, and trained model diagnostics on your Final ML Dashboard.',
  },
  {
    q: 'DOES THIS COVER DEEP LEARNING OR GENAI?',
    a: 'No. ALOK ML LAB is a focused classical Machine Learning university covering regression, classification, clustering, PCA, anomaly detection, association rules, and tabular Q-learning.',
  },
];

const STUDY_NOTES = [
  {
    quote:
      'Understanding why Mean Squared Error forms a convex bowl makes Gradient Descent feel obvious instead of magical.',
    author: 'Alok Kumar',
    role: 'Creator · ALOK ML LAB',
  },
  {
    quote:
      'Always split Training and Testing data BEFORE fitting scalers, encoders, or PCA — that single habit prevents 90% of beginner data leakage.',
    author: 'Pipeline Principle #1',
    role: 'One Dataset · 13-Stage Lab',
  },
  {
    quote:
      'Never auto-delete outliers blindly. Inspect both 1.5×IQR fences and Z-score records first to understand whether extremes are noise or real events.',
    author: 'Pipeline Principle #2',
    role: 'Data Audit Best Practice',
  },
];

export function HomePage({
  onNavigate,
  onOpenSearch,
  onSignInGoogle,
  authUser,
  isAdminVerified = false,
  progress,
}: HomePageProps) {
  const [openFaq, setOpenFaq] = useState(0);
  const [noteIdx, setNoteIdx] = useState(0);

  const totalLessons = FOUNDATIONS_LESSONS.length + PYTHON_LESSONS.length + DATA_SCIENCE_LESSONS.length;
  const totalMath = MATH_TOPICS.length;
  const totalAlgos = ALL_ALGORITHMS.length;
  const completedCount =
    progress.completedLessonIds.length +
    progress.completedMathIds.length +
    progress.completedAlgoIds.length;
  const totalCurriculum = totalLessons + totalMath + totalAlgos;
  const overallPct = totalCurriculum > 0 ? Math.round((completedCount / totalCurriculum) * 100) : 0;

  const roadmapStages = [
    {
      step: '01',
      title: 'ML Foundations',
      desc: 'AI vs ML, Supervised/Unsupervised, Bias-Variance, Parameters & Loss.',
      count: `${FOUNDATIONS_LESSONS.length} lessons`,
      done: FOUNDATIONS_LESSONS.filter((l) => progress.completedLessonIds.includes(l.id)).length,
      total: FOUNDATIONS_LESSONS.length,
      route: 'curriculum' as AppRoute,
      target: FOUNDATIONS_LESSONS[0].id,
    },
    {
      step: '02',
      title: 'Python for ML',
      desc: 'Variables, Loops, OOP, NumPy, Pandas, Matplotlib, Seaborn, SciPy & Scikit-learn.',
      count: `${PYTHON_LESSONS.length} lessons`,
      done: PYTHON_LESSONS.filter((l) => progress.completedLessonIds.includes(l.id)).length,
      total: PYTHON_LESSONS.length,
      route: 'curriculum' as AppRoute,
      target: PYTHON_LESSONS[0].id,
    },
    {
      step: '03',
      title: 'Mathematics University',
      desc: 'Algebra, Linear Algebra, Calculus, Probability, Statistics & Information Theory.',
      count: `${MATH_TOPICS.length} deep topics`,
      done: progress.completedMathIds.length,
      total: MATH_TOPICS.length,
      route: 'math' as AppRoute,
    },
    {
      step: '04',
      title: 'EDA, Cleaning & Features',
      desc: 'Missing values, IQR & Z-score outliers, Leakage-safe Splitting, Encoding & Scaling.',
      count: `${DATA_SCIENCE_LESSONS.length} lessons`,
      done: DATA_SCIENCE_LESSONS.filter((l) => progress.completedLessonIds.includes(l.id)).length,
      total: DATA_SCIENCE_LESSONS.length,
      route: 'curriculum' as AppRoute,
      target: DATA_SCIENCE_LESSONS[0].id,
    },
    {
      step: '05',
      title: 'Classical ML Algorithms',
      desc: 'Regression, Classification, Clustering, PCA/SVD, Apriori, Anomaly Detection & Classical RL.',
      count: `${ALL_ALGORITHMS.length} algorithm pages`,
      done: progress.completedAlgoIds.length,
      total: ALL_ALGORITHMS.length,
      route: 'algorithms' as AppRoute,
    },
    {
      step: '06',
      title: 'One Dataset & Final Dashboard',
      desc: 'Upload 1 CSV/XLSX and walk all 13 real ML steps, diagnostics & error analysis.',
      count: '13-stage lab',
      done: Object.keys(progress.quizResults).length,
      total: 4,
      route: 'final-dashboard' as AppRoute,
    },
  ];

  const algoGroups = [
    { name: 'Regression', count: 15, sample: 'Simple/Multiple Linear, Ridge, Lasso, Elastic Net, SVR, XGBoost', cat: 'regression' },
    { name: 'Classification', count: 14, sample: 'Logistic, KNN, Decision Tree, Random Forest, SVM, Naive Bayes, LDA', cat: 'classification' },
    { name: 'Clustering', count: 5, sample: 'K-Means, Hierarchical/Agglomerative, DBSCAN, Mean Shift, GMM', cat: 'clustering' },
    { name: 'Dimensionality Reduction', count: 5, sample: 'PCA, Kernel PCA, t-SNE, UMAP, SVD', cat: 'dimensionality-reduction' },
    { name: 'Association & Anomaly', count: 5, sample: 'Apriori, FP-Growth, Isolation Forest, LOF, One-Class SVM', cat: 'anomaly-detection' },
    { name: 'Classical RL', count: 2, sample: 'Q-Learning, SARSA, Agent, State, Action, Reward, Policy, Value', cat: 'reinforcement-learning' },
  ];

  const activeNote = STUDY_NOTES[noteIdx];

  return (
    <div className="bg-[#08080A] text-slate-100">
      {/* 1. WELCOME HERO SECTION + OVERSIZED CORAL BRAND BAND */}
      <section className="relative overflow-hidden border-b border-white/10">
        <div
          className="absolute inset-0 pointer-events-none"
          style={{
            background:
              'radial-gradient(circle at 72% 38%, rgba(242, 84, 45, 0.22), rgba(8, 8, 10, 0) 55%)',
          }}
        />
        <div className="max-w-7xl mx-auto px-4 sm:px-6 pt-8 sm:pt-12 pb-6 relative z-10 space-y-10">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
            <div className="lg:col-span-6 space-y-6">
              <div className="text-xs font-semibold uppercase tracking-[0.18em] text-[#F2542D]">
                ALS AI (Artificial Learning Systems) · Founder: Alok Kumar
              </div>
              <h1 className="font-display text-4xl sm:text-5xl lg:text-6xl font-extrabold text-white tracking-tight uppercase leading-[1.03]">
                Learn Machine Learning from Zero to Master.
              </h1>
              <p className="text-sm sm:text-base text-slate-300 leading-relaxed max-w-xl">
                <strong className="text-white">Learn. Build. Prove Your Skills.</strong> See Machine Learning and
                understand every step through plain-English intuition, complete mathematics, live cost-function labs,
                real dataset experiments, and verified ALS AI credentials.
              </p>

              <div className="flex flex-wrap items-center gap-3">
                {!authUser && onSignInGoogle ? (
                  <button
                    type="button"
                    onClick={onSignInGoogle}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] font-bold text-sm transition-colors cursor-pointer"
                  >
                    <LogIn className="w-4 h-4" />
                    Sign In with Google to Enter Workspace
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => onNavigate('curriculum')}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white font-semibold text-sm transition-colors cursor-pointer"
                  >
                    Start Learning
                    <ArrowRight className="w-4 h-4" />
                  </button>
                )}
                {isAdminVerified && (
                  <button
                    type="button"
                    onClick={() => onNavigate('admin')}
                    className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#0A162E] hover:bg-[#13284F] border border-[#C8A046]/60 text-[#E2C068] font-bold text-sm transition-colors cursor-pointer"
                  >
                    <ShieldCheck className="w-4 h-4" />
                    Admin Dashboard
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onNavigate('algorithms')}
                  className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#121216] hover:bg-white/10 border border-white/15 text-slate-100 font-medium text-sm transition-colors cursor-pointer"
                >
                  Explore Algorithms
                </button>
                <button
                  type="button"
                  onClick={() => onNavigate('math')}
                  className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#121216] hover:bg-white/10 border border-white/15 text-slate-100 font-medium text-sm transition-colors cursor-pointer"
                >
                  Explore Mathematics
                </button>
                <button
                  type="button"
                  onClick={() => onNavigate('dataset-lab')}
                  className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#121216] hover:bg-[#F2542D]/15 border border-[#F2542D]/40 text-white font-medium text-sm transition-colors cursor-pointer"
                >
                  Open Dataset Lab
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-8 pt-2">
                <div>
                  <div className="text-2xl font-display font-bold text-white tabular-nums">{totalAlgos}</div>
                  <div className="text-xs text-slate-400">Algorithm Labs</div>
                </div>
                <div>
                  <div className="text-2xl font-display font-bold text-white tabular-nums">{totalMath + totalLessons}+</div>
                  <div className="text-xs text-slate-400">Step-by-Step Topics</div>
                </div>
                <div>
                  <div className="text-2xl font-display font-bold text-[#F2542D] tabular-nums">13</div>
                  <div className="text-xs text-slate-400">Real Pipeline Stages</div>
                </div>
              </div>

              <div>
                <button
                  type="button"
                  onClick={onOpenSearch}
                  className="w-full sm:w-auto inline-flex items-center gap-3 px-4 py-2.5 rounded-lg bg-[#121216] border border-white/10 hover:border-[#F2542D]/50 text-xs text-slate-400 hover:text-slate-200 transition-colors cursor-pointer"
                >
                  <Search className="w-4 h-4 text-[#F2542D]" />
                  <span>Search any algorithm, formula, Python topic, or glossary term...</span>
                </button>
              </div>
            </div>

            <div className="lg:col-span-6">
              <HeroMLAnimation />
            </div>
          </div>

          {/* Giant Editorial Coral Brand Band */}
          <div className="pt-2 select-none overflow-hidden">
            <div className="font-display font-black uppercase tracking-tighter leading-[0.84] text-[13vw] sm:text-[92px] lg:text-[128px] text-[#F2542D] text-center">
              ALOK ML LAB
            </div>
          </div>
        </div>

        {/* Classical ML Stack Strip */}
        <div className="bg-[#121216] border-t border-white/10 py-4">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 flex flex-wrap items-center justify-between gap-4 text-xs font-semibold tracking-wider uppercase text-slate-400">
            {['NumPy', 'Pandas', 'Scikit-Learn', 'SciPy', 'Matplotlib', 'Seaborn'].map((tool) => (
              <span key={tool} className="inline-flex items-center gap-2">
                <span className="w-1.5 h-1.5 rounded-full bg-[#F2542D]" />
                {tool}
              </span>
            ))}
          </div>
        </div>
      </section>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-12 space-y-16">
        {/* 2. START YOUR ML JOURNEY */}
        <section className="space-y-5">
          <div>
            <h2 className="font-display text-2xl font-bold uppercase text-white">Start Your ML Journey</h2>
            <p className="text-sm text-slate-400">One concept at a time — choose where you want to begin today.</p>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
            <button
              type="button"
              onClick={() => onNavigate('curriculum', 'ml-basics')}
              className="text-left p-6 rounded-xl bg-[#121216] border border-white/10 hover:border-[#F2542D]/60 transition-colors space-y-2 cursor-pointer"
            >
              <div className="flex items-center justify-between text-xs text-[#F2542D]">
                <span>Absolute Beginner</span>
                <BookOpen className="w-4 h-4" />
              </div>
              <h3 className="font-display text-lg font-bold text-white">1. Foundations &amp; Python</h3>
              <p className="text-sm text-slate-300">
                Plain-English explanations, everyday analogies, and runnable Python + Scikit-learn lessons.
              </p>
            </button>

            <button
              type="button"
              onClick={() => onNavigate('math')}
              className="text-left p-6 rounded-xl bg-[#121216] border border-white/10 hover:border-[#F2542D]/60 transition-colors space-y-2 cursor-pointer"
            >
              <div className="flex items-center justify-between text-xs text-sky-400">
                <span>No Skipped Calculations</span>
                <Calculator className="w-4 h-4" />
              </div>
              <h3 className="font-display text-lg font-bold text-white">2. Step-by-Step Math</h3>
              <p className="text-sm text-slate-300">
                See why every objective formula exists, substitute numbers line-by-line, edit values live, and verify in Python.
              </p>
            </button>

            <button
              type="button"
              onClick={() => onNavigate('dataset-lab')}
              className="text-left p-6 rounded-xl bg-[#121216] border border-white/10 hover:border-[#F2542D]/60 transition-colors space-y-2 cursor-pointer"
            >
              <div className="flex items-center justify-between text-xs text-emerald-400">
                <span>Hands-On Workbench</span>
                <Database className="w-4 h-4" />
              </div>
              <h3 className="font-display text-lg font-bold text-white">3. One Dataset, Full Pipeline</h3>
              <p className="text-sm text-slate-300">
                Upload one CSV or XLSX file and walk all 13 ML stages from IQR/Z-score outlier audit to Final ML Dashboard.
              </p>
            </button>
          </div>
        </section>

        {/* 3. COMPLETE ML ROADMAP */}
        <section className="space-y-5">
          <div>
            <h2 className="font-display text-2xl font-bold uppercase text-white">Complete Classical ML Roadmap</h2>
            <p className="text-sm text-slate-400">Follow the 6 structured stages sequentially from zero to master.</p>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {roadmapStages.map((st) => (
              <button
                key={st.step}
                type="button"
                onClick={() => onNavigate(st.route, st.target)}
                className="text-left p-5 rounded-xl bg-[#121216] border border-white/10 hover:border-[#F2542D]/60 transition-colors flex flex-col justify-between gap-4 cursor-pointer"
              >
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs text-slate-400 font-mono tabular-nums">
                    <span className="text-[#F2542D] font-semibold">Stage {st.step}</span>
                    <span>{st.count}</span>
                  </div>
                  <h3 className="font-display text-base font-bold text-white">{st.title}</h3>
                  <p className="text-xs text-slate-300 leading-relaxed">{st.desc}</p>
                </div>
                <div className="space-y-1.5">
                  <div className="flex justify-between text-xs text-slate-400 font-mono tabular-nums">
                    <span>Completed</span>
                    <span>
                      {st.done} / {st.total}
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-white/10 overflow-hidden">
                    <div
                      className="h-full bg-[#F2542D] rounded-full"
                      style={{ width: `${Math.min(100, Math.round((st.done / Math.max(1, st.total)) * 100))}%` }}
                    />
                  </div>
                </div>
              </button>
            ))}
          </div>
        </section>

        {/* 4. MATHEMATICS LEARNING & 6. INTERACTIVE VISUAL LAB SPLIT */}
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="p-6 rounded-xl bg-[#121216] border border-white/10 flex flex-col justify-between space-y-5">
            <div className="space-y-2">
              <div className="text-xs font-semibold text-[#F2542D]">Section 4 · Mathematics University</div>
              <h2 className="font-display text-2xl font-bold text-white">Every Formula Solved Line by Line</h2>
              <p className="text-sm text-slate-300">
                Master Algebra, Linear Algebra, Calculus, Probability, Statistics, and Information Theory. Edit values inside
                our interactive calculation engine and watch every step update live.
              </p>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 text-xs text-slate-200">
              {['Algebra', 'Linear Algebra', 'Calculus', 'Probability', 'Statistics', 'Information Theory'].map((b) => (
                <div key={b} className="px-3 py-2 rounded-lg bg-[#08080A] border border-white/10 font-medium">
                  {b}
                </div>
              ))}
            </div>
            <div>
              <button
                type="button"
                onClick={() => onNavigate('math')}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-white hover:bg-slate-200 text-[#08080A] text-sm font-semibold transition-colors cursor-pointer"
              >
                Open Mathematics Center
                <ArrowRight className="w-4 h-4" />
              </button>
            </div>
          </div>

          <div className="p-6 rounded-xl bg-[#121216] border border-white/10 flex flex-col justify-between space-y-5">
            <div className="space-y-2">
              <div className="text-xs font-semibold text-sky-400">Section 6 · Interactive Visual &amp; Cost Function Lab</div>
              <h2 className="font-display text-2xl font-bold text-white">Watch Algorithms Optimize in Real Time</h2>
              <p className="text-sm text-slate-300">
                Play, pause, step forward/backward, and inspect real MSE, Log Loss, L1/L2 penalties, K-Means, Hierarchical
                Dendrograms, DBSCAN, PCA, Decision Trees, and Q-Learning.
              </p>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 text-xs text-slate-200">
              {['Cost Function Lab', 'Gradient Descent', 'KNN Neighbors', 'Hierarchical Tree', 'DBSCAN Density', 'Q-Learning'].map((sim) => (
                <div key={sim} className="px-3 py-2 rounded-lg bg-[#08080A] border border-white/10 font-medium">
                  {sim}
                </div>
              ))}
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => onNavigate('visual-lab', 'cost-function')}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white text-sm font-semibold transition-colors cursor-pointer"
              >
                <PlayCircle className="w-4 h-4" />
                Open Cost Function Lab
              </button>
              <button
                type="button"
                onClick={() => onNavigate('visual-lab')}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-white/15 hover:bg-white/5 text-white text-sm font-medium transition-colors cursor-pointer"
              >
                All 11 Simulators
              </button>
            </div>
          </div>
        </section>

        {/* 5. EXPLORE ALL ALGORITHMS */}
        <section className="space-y-5">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h2 className="font-display text-2xl font-bold uppercase text-white">Explore All Classical ML Algorithms</h2>
              <p className="text-sm text-slate-400">
                Every algorithm has its own dedicated 13-tab learning page: Simple Explanation, Plain-English Intuition, Math, Visual, Code, Questions &amp; Interviews.
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('algorithms')}
              className="text-sm font-semibold text-[#F2542D] hover:underline inline-flex items-center gap-1 cursor-pointer"
            >
              View All {ALL_ALGORITHMS.length} Pages <ArrowRight className="w-4 h-4" />
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {algoGroups.map((g) => (
              <button
                key={g.name}
                type="button"
                onClick={() => onNavigate('algorithms', g.cat)}
                className="text-left p-5 rounded-xl bg-[#121216] border border-white/10 hover:border-[#F2542D]/60 transition-colors space-y-2 cursor-pointer"
              >
                <div className="flex items-center justify-between">
                  <h3 className="font-display text-base font-bold text-white">{g.name}</h3>
                  <span className="text-xs font-mono tabular-nums text-[#F2542D]">{g.count} topics</span>
                </div>
                <p className="text-xs text-slate-300 leading-relaxed">{g.sample}</p>
              </button>
            ))}
          </div>
        </section>

        {/* 7. ONE DATASET, COMPLETE ML JOURNEY */}
        <section className="p-6 sm:p-8 rounded-2xl bg-[#121216] border border-white/10 space-y-6">
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
            <div className="space-y-2 max-w-2xl">
              <div className="text-xs font-semibold text-[#F2542D]">Signature Practical Feature</div>
              <h2 className="font-display text-2xl font-bold text-white">One Dataset, Complete ML Journey</h2>
              <p className="text-sm text-slate-300">
                Upload one CSV or XLSX file once and carry that exact dataset through all 13 stages: IQR/Z-score outlier audit,
                before/after DataFrames, leakage-safe splitting &amp; scaling, compatible model comparison, and Final ML Dashboard.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => onNavigate('dataset-lab')}
                className="inline-flex items-center gap-2 px-5 py-3 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white font-semibold text-sm whitespace-nowrap shrink-0 cursor-pointer"
              >
                Open Dataset Lab
                <ArrowRight className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={() => onNavigate('final-dashboard')}
                className="inline-flex items-center gap-2 px-4 py-3 rounded-lg bg-white hover:bg-slate-200 text-[#08080A] font-semibold text-sm whitespace-nowrap shrink-0 cursor-pointer"
              >
                <LayoutDashboard className="w-4 h-4 text-[#F2542D]" />
                Final ML Dashboard
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2 text-xs text-slate-300">
            {[
              '1. Upload CSV/XLSX',
              '2. Outliers & Info',
              '3. EDA Plots',
              '4. Clean Data',
              '5. Feature Eng.',
              '6. Train-Test Split',
              '7. Encode & Scale',
              '8. Select & PCA',
              '9. Compatibility',
              '10. Train & Compare',
              '11. Metrics',
              '12. Error Analysis',
              '13. Final Dashboard',
            ].map((s) => (
              <div key={s} className="px-2.5 py-2 rounded-lg bg-[#08080A] border border-white/10 font-medium truncate">
                {s}
              </div>
            ))}
          </div>
        </section>

        {/* 8. MODEL EVALUATION & 9. PRACTICE & QUIZZES */}
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="p-6 rounded-xl bg-[#121216] border border-white/10 flex flex-col justify-between space-y-4">
            <div className="space-y-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-sky-400">
                <BarChart3 className="w-4 h-4" />
                Section 8 · Model Evaluation Center
              </div>
              <h2 className="font-display text-xl font-bold text-white">Master Every Evaluation Metric</h2>
              <p className="text-sm text-slate-300">
                Understand MAE, MSE, RMSE, R², Adjusted R², Confusion Matrix, Precision, Recall, F1, ROC-AUC, Log Loss,
                Silhouette Score, and Davies-Bouldin with live interactive calculators.
              </p>
            </div>
            <div>
              <button
                type="button"
                onClick={() => onNavigate('evaluation')}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-white/15 hover:bg-white/5 text-sm font-medium text-white cursor-pointer"
              >
                Explore Evaluation Center
                <ArrowRight className="w-4 h-4" />
              </button>
            </div>
          </div>

          <div className="p-6 rounded-xl bg-[#121216] border border-white/10 flex flex-col justify-between space-y-4">
            <div className="space-y-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-amber-400">
                <Sparkles className="w-4 h-4" />
                Section 9 · Practice, Exams &amp; ALS AI Certificates
              </div>
              <h2 className="font-display text-xl font-bold text-white">Quizzes, 60% Demo Preview &amp; Verified Credentials</h2>
              <p className="text-sm text-slate-300">
                Unlock an ALS AI Sample Demo Certificate at 60% course progress, or complete mandatory coursework and pass
                final exams (&gt;= 90%) for official landscape A4 credentials with QR verification.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                onClick={() => onNavigate('practice')}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-white/15 hover:bg-white/5 text-sm font-medium text-white cursor-pointer"
              >
                Start Practice Tests
                <ArrowRight className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={() => onNavigate('achievements')}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] text-sm font-bold cursor-pointer"
              >
                {progress.issuedDemoCertificate
                  ? `Achievements (${progress.issuedCertificates.length}/8 · Demo Ready)`
                  : `My Certificates (${progress.issuedCertificates.length}/8)`}
              </button>
            </div>
          </div>
        </section>

        {/* DISCOVER MORE + FAQ ACCORDION */}
        <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-5 space-y-3">
            <h2 className="font-display text-2xl font-bold uppercase text-white">Frequently Asked Questions</h2>
            <p className="text-sm text-slate-400">
              Everything you need to know about learning classical Machine Learning step by step.
            </p>
            <div className="p-5 rounded-xl bg-[#121216] border border-white/10 space-y-3">
              <div className="text-xs font-semibold text-[#F2542D] uppercase">Core Study Notes</div>
              <p className="text-sm text-slate-200 leading-relaxed">&ldquo;{activeNote.quote}&rdquo;</p>
              <div className="flex items-center justify-between pt-2 border-t border-white/10">
                <div>
                  <div className="text-xs font-bold text-white">{activeNote.author}</div>
                  <div className="text-[11px] text-slate-400">{activeNote.role}</div>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    aria-label="Previous note"
                    onClick={() => setNoteIdx((i) => (i - 1 + STUDY_NOTES.length) % STUDY_NOTES.length)}
                    className="p-1.5 rounded-lg border border-white/15 hover:bg-white/10 cursor-pointer"
                  >
                    <ChevronLeft className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    aria-label="Next note"
                    onClick={() => setNoteIdx((i) => (i + 1) % STUDY_NOTES.length)}
                    className="p-1.5 rounded-lg border border-white/15 hover:bg-white/10 cursor-pointer"
                  >
                    <ChevronRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            </div>
          </div>

          <div className="lg:col-span-7 space-y-2.5">
            {FAQ_ITEMS.map((item, idx) => {
              const isOpen = openFaq === idx;
              return (
                <div
                  key={item.q}
                  className={`rounded-xl border transition-colors ${
                    isOpen ? 'bg-[#F2542D] border-[#F2542D] text-white' : 'bg-[#121216] border-white/10 text-slate-200'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => setOpenFaq(isOpen ? -1 : idx)}
                    className="w-full flex items-center justify-between px-5 py-4 text-left text-xs font-bold tracking-wide uppercase cursor-pointer"
                  >
                    <span>{item.q}</span>
                    <ChevronDown className={`w-4 h-4 shrink-0 transition-transform ${isOpen ? 'rotate-180' : ''}`} />
                  </button>
                  {isOpen && <div className="px-5 pb-4 text-sm text-white/95 leading-relaxed">{item.a}</div>}
                </div>
              );
            })}
          </div>
        </section>

        {/* 10. LEARNING PROGRESS + CORAL CALL-TO-ACTION BANNER */}
        <section className="rounded-2xl bg-[#F2542D] p-7 sm:p-10 text-white flex flex-col md:flex-row md:items-center justify-between gap-6">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-white/90">
              <Compass className="w-4 h-4" />
              Section 10 · Your Learning Progress ({completedCount} / {totalCurriculum} · {overallPct}%)
            </div>
            <h2 className="font-display text-2xl sm:text-3xl font-extrabold uppercase">
              Experience Machine Learning with Complete Clarity
            </h2>
            <p className="text-sm text-white/90">
              Active streak: {progress.streakDays} day(s) · Passed assessments:{' '}
              {Object.values(progress.quizResults).filter((q) => q.passed).length}
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('practice')}
            className="inline-flex items-center gap-2 px-5 py-3 rounded-lg bg-white text-[#08080A] hover:bg-slate-100 font-semibold text-sm whitespace-nowrap shrink-0 cursor-pointer"
          >
            <CheckCircle2 className="w-4 h-4 text-[#F2542D]" />
            View Progress &amp; Practice
          </button>
        </section>
      </div>
    </div>
  );
}
