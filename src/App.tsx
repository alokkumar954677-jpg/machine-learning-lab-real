import {
  Award,
  BookMarked,
  BookOpen,
  BrainCircuit,
  Calculator,
  ChevronRight,
  Cloud,
  Database,
  Gauge,
  Home,
  LayoutDashboard,
  Lock,
  LogIn,
  LogOut,
  PlayCircle,
  Search,
  ShieldCheck,
  ShieldAlert,
  TrendingUp,
  Trophy,
  X,
} from 'lucide-react';
import { onAuthStateChanged, signInWithPopup, signOut, User } from 'firebase/auth';
import { Eye, Sparkles } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { CertificateUnlockModal } from './components/CertificateUnlockModal';
import { GlobalSearchModal } from './components/GlobalSearchModal';
import { MathFormula } from './components/MathFormula';
import { Navbar } from './components/Navbar';
import { ALL_ALGORITHMS } from './data/algorithms';
import { DATA_SCIENCE_LESSONS, FOUNDATIONS_LESSONS } from './data/curriculumFoundations';
import { PYTHON_LESSONS } from './data/curriculumPython';
import { MATH_TOPICS } from './data/mathUniversity';
import { GLOSSARY_TERMS } from './data/quizzes';
import {
  auth,
  FirestoreConnectionSnapshot,
  getFirestoreConnectionSnapshot,
  googleProvider,
  subscribeFirestoreConnection,
  testFirestoreConnection,
} from './firebase';
import { useDatasetSession } from './hooks/useDatasetSession';
import { AchievementsPage } from './pages/AchievementsPage';
import { AdminDashboardPage } from './pages/AdminDashboardPage';
import { AlgorithmsPage } from './pages/AlgorithmsPage';
import { CurriculumPage } from './pages/CurriculumPage';
import { DatasetLabPage } from './pages/DatasetLabPage';
import { EvaluationPage } from './pages/EvaluationPage';
import { FinalDashboardPage } from './pages/FinalDashboardPage';
import { HomePage } from './pages/HomePage';
import { MathUniversityPage } from './pages/MathUniversityPage';
import { PracticePage } from './pages/PracticePage';
import { VerifyCertificatePage } from './pages/VerifyCertificatePage';
import { VisualLabPage } from './pages/VisualLabPage';
import {
  loadCloudProgressForUser,
  syncProgressToFirestore,
  verifyAdminAccessInFirestore,
} from './services/certificateStore';
import { AppRoute, CertificateTrackId, IssuedCertificate, SearchItem, UserProgress, VisualLabId } from './types';
import {
  createFreshProgress,
  issueDemoCertificateIfEligible,
  issueEligibleCertificates,
  loadProgress,
  saveProgress,
} from './utils/progressStore';

const PUBLIC_ROUTES = new Set<AppRoute>(['home', 'verify']);

const ROUTE_LABELS: Record<AppRoute, string> = {
  home: 'Home',
  curriculum: 'Curriculum',
  math: 'Mathematics University',
  algorithms: 'Classical Algorithms',
  'visual-lab': 'Interactive Visual Lab',
  'dataset-lab': 'One Dataset ML Lab',
  'final-dashboard': 'Final ML Dashboard',
  evaluation: 'Model Evaluation',
  practice: 'Practice & Progress',
  achievements: 'My Achievements & Certificates',
  admin: 'Owner Admin Dashboard',
  verify: 'Verify Certificate',
};

const VISUAL_LAB_CATALOG: { id: VisualLabId; title: string; subtitle: string }[] = [
  { id: 'linear-regression', title: 'Linear Regression Simulator', subtitle: 'Interactive OLS line & residual squares' },
  { id: 'cost-function', title: 'Interactive Cost Function Lab', subtitle: 'MSE, Log Loss, Ridge L2 & Lasso L1 curves' },
  { id: 'gradient-descent', title: 'Gradient Descent Explorer', subtitle: 'Learning rate α & step convergence' },
  { id: 'knn', title: 'KNN Distance & Voting Lab', subtitle: 'Step-by-step neighbor radius & votes' },
  { id: 'decision-tree', title: 'Decision Tree Gini Splitter', subtitle: 'Threshold sweep & node purity' },
  { id: 'kmeans', title: 'K-Means Clustering Lab', subtitle: 'Centroid movement & elbow inertia' },
  { id: 'hierarchical', title: 'Hierarchical Dendrogram Lab', subtitle: 'Agglomerative merges & linkage cut' },
  { id: 'pca', title: 'PCA Projection Lab', subtitle: 'Principal axis & variance retained' },
  { id: 'confusion-matrix', title: 'Confusion Matrix & ROC Explorer', subtitle: 'Threshold sweep & TPR/FPR curve' },
  { id: 'dbscan', title: 'DBSCAN Density Clustering', subtitle: 'Stepwise core/border expansion & noise' },
  { id: 'q-learning', title: 'Q-Learning GridWorld', subtitle: 'Classical Bellman Q-table convergence' },
];

function readInitialVerifyParams(): { certId: string; token: string } | null {
  if (typeof window === 'undefined') return null;
  try {
    const params = new URLSearchParams(window.location.search);
    const certId = params.get('verify')?.trim();
    if (!certId) return null;
    const token = params.get('d')?.trim() || '';
    return { certId, token };
  } catch {
    return null;
  }
}

export default function App() {
  const initialVerify = useMemo(() => readInitialVerifyParams(), []);
  const [route, setRoute] = useState<AppRoute>(() => (initialVerify ? 'verify' : 'home'));
  const [targetId, setTargetId] = useState<string | undefined>(() => initialVerify?.certId);
  const [verifyToken, setVerifyToken] = useState<string>(() => initialVerify?.token || '');
  const [searchOpen, setSearchOpen] = useState(false);
  const [glossaryOpen, setGlossaryOpen] = useState(false);
  const [glossaryFilter, setGlossaryFilter] = useState('');
  const [progress, setProgress] = useState<UserProgress>(() => loadProgress(null));
  const [newlyUnlockedCert, setNewlyUnlockedCert] = useState<IssuedCertificate | null>(null);
  const [demoNoticeDismissed, setDemoNoticeDismissed] = useState(false);
  const [authUser, setAuthUser] = useState<User | null>(null);
  const [authReady, setAuthReady] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [isAdminVerified, setIsAdminVerified] = useState(false);
  const [isBootstrappedOwner, setIsBootstrappedOwner] = useState(false);
  const [cloudSyncing, setCloudSyncing] = useState(false);
  const [firestoreConn, setFirestoreConn] = useState<FirestoreConnectionSnapshot>(() =>
    getFirestoreConnectionSnapshot(),
  );
  const syncTimerRef = useRef<number | null>(null);
  const activeUidRef = useRef<string | null>(null);

  // Shared dataset + pipeline session across Dataset Lab and Final ML Dashboard
  const datasetSession = useDatasetSession();

  useEffect(() => {
    return subscribeFirestoreConnection(setFirestoreConn);
  }, []);

  useEffect(() => {
    saveProgress(progress, activeUidRef.current);
  }, [progress]);

  // Listen to Google Auth state, isolate account storage per UID, register new students, verify Firestore RBAC, and hydrate/sync Firestore
  useEffect(() => {
    const unsubscribe = onAuthStateChanged(auth, async (user) => {
      const uid = user && user.emailVerified ? user.uid : null;
      const previousUid = activeUidRef.current;
      activeUidRef.current = uid;
      setAuthUser(user);
      setAuthReady(true);
      setAuthError(null);

      // Load UID-scoped local cache so switching students never leaks another account's state
      const baseLocal = uid !== previousUid ? loadProgress(uid) : progress;

      if (user && user.emailVerified) {
        setCloudSyncing(true);
        try {
          const [cloud, adminCheck] = await Promise.all([
            loadCloudProgressForUser(user.uid),
            verifyAdminAccessInFirestore(),
          ]);
          setIsAdminVerified(adminCheck.isAdmin);
          setIsBootstrappedOwner(adminCheck.isBootstrappedOwner);

          if (cloud) {
            setProgress(() => {
              const mergedLessons = Array.from(
                new Set([...baseLocal.completedLessonIds, ...cloud.completedLessonIds]),
              );
              const mergedMath = Array.from(new Set([...baseLocal.completedMathIds, ...cloud.completedMathIds]));
              const mergedAlgo = Array.from(new Set([...baseLocal.completedAlgoIds, ...cloud.completedAlgoIds]));
              const mergedExams = { ...cloud.examResults, ...baseLocal.certificateExamResults };
              const cloudDemo = cloud.certificates.find((c) => c.certificateType === 'demo') || null;
              const cloudOfficial = cloud.certificates.filter((c) => c.certificateType === 'official');

              const officialMap = new Map<CertificateTrackId, IssuedCertificate>();
              for (const c of cloudOfficial) officialMap.set(c.trackId, c);
              for (const c of baseLocal.issuedCertificates) officialMap.set(c.trackId, c);

              return {
                ...baseLocal,
                learnerName: cloud.learnerName || user.displayName || baseLocal.learnerName,
                enrolledDateISO: cloud.enrolledDateISO || baseLocal.enrolledDateISO,
                completedLessonIds: mergedLessons,
                completedMathIds: mergedMath,
                completedAlgoIds: mergedAlgo,
                certificateExamResults: mergedExams,
                issuedDemoCertificate: cloudDemo || baseLocal.issuedDemoCertificate,
                issuedCertificates: Array.from(officialMap.values()),
              };
            });
          } else {
            // First-time student registration: persist student profile & initial enrollment date in Firestore
            const registered: UserProgress = {
              ...baseLocal,
              learnerName:
                user.displayName && baseLocal.learnerName === 'Alok Kumar'
                  ? user.displayName
                  : baseLocal.learnerName,
            };
            setProgress(registered);
            await syncProgressToFirestore(registered);
          }
        } catch (err) {
          setAuthError(err instanceof Error ? err.message : 'Unable to sync student profile with Firestore.');
        } finally {
          setCloudSyncing(false);
        }
      } else {
        setIsAdminVerified(false);
        setIsBootstrappedOwner(false);
        if (uid !== previousUid) {
          setProgress(loadProgress(null));
        }
      }
    });
    return unsubscribe;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Debounced Firestore sync when authenticated user updates progress
  useEffect(() => {
    if (!authReady || !authUser || !authUser.emailVerified) return;
    if (syncTimerRef.current) window.clearTimeout(syncTimerRef.current);
    syncTimerRef.current = window.setTimeout(() => {
      setCloudSyncing(true);
      syncProgressToFirestore(progress)
        .catch((err) => {
          setAuthError(err instanceof Error ? err.message : 'Cloud sync warning.');
        })
        .finally(() => setCloudSyncing(false));
    }, 900);
    return () => {
      if (syncTimerRef.current) window.clearTimeout(syncTimerRef.current);
    };
  }, [authReady, authUser, progress]);

  // Automatically unlock 60% Demo Certificate AND strictly gated Official Final Certificates
  useEffect(() => {
    const uid = authUser && authUser.emailVerified ? authUser.uid : undefined;
    const demoOutcome = issueDemoCertificateIfEligible(progress, uid);
    const officialOutcome = issueEligibleCertificates(demoOutcome.nextProgress, uid);

    if (demoOutcome.newlyIssuedDemo || officialOutcome.newlyIssued.length > 0) {
      setProgress(officialOutcome.nextProgress);

      if (demoOutcome.newlyIssuedDemo) {
        setDemoNoticeDismissed(false);
        setNewlyUnlockedCert(demoOutcome.newlyIssuedDemo);
      } else if (officialOutcome.newlyIssued.length > 0) {
        setNewlyUnlockedCert(officialOutcome.newlyIssued[0]);
      }

      // Sync progress + exams FIRST, then certificate sequentially (satisfies Firestore rules backing check)
      if (authUser && authUser.emailVerified) {
        if (syncTimerRef.current) {
          window.clearTimeout(syncTimerRef.current);
          syncTimerRef.current = null;
        }
        setCloudSyncing(true);
        void syncProgressToFirestore(officialOutcome.nextProgress)
          .catch((err) => {
            setAuthError(err instanceof Error ? err.message : 'Unable to record newly unlocked certificate.');
          })
          .finally(() => setCloudSyncing(false));
      }
    }
  }, [progress, authUser]);

  const handleSignInGoogle = async () => {
    setAuthError(null);
    try {
      await signInWithPopup(auth, googleProvider);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Google Sign-In could not complete.';
      if (!msg.includes('popup-closed-by-user')) {
        setAuthError(msg);
      }
    }
  };

  const handleSignOutGoogle = async () => {
    setAuthError(null);
    try {
      if (syncTimerRef.current) {
        window.clearTimeout(syncTimerRef.current);
        syncTimerRef.current = null;
      }
      await signOut(auth);
      setIsAdminVerified(false);
      setIsBootstrappedOwner(false);
      setNewlyUnlockedCert(null);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Sign-out failed.');
    }
  };

  const handleRetryFirestoreConnection = async () => {
    setAuthError(null);
    setCloudSyncing(true);
    try {
      const snap = await testFirestoreConnection(3);
      if (snap.state === 'connected' && authUser && authUser.emailVerified) {
        const [cloud, adminCheck] = await Promise.all([
          loadCloudProgressForUser(authUser.uid),
          verifyAdminAccessInFirestore(),
        ]);
        setIsAdminVerified(adminCheck.isAdmin);
        setIsBootstrappedOwner(adminCheck.isBootstrappedOwner);
        if (cloud) {
          await syncProgressToFirestore(progress);
        } else {
          await syncProgressToFirestore(progress);
        }
      }
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Unable to reach Cloud Firestore.');
    } finally {
      setCloudSyncing(false);
    }
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setSearchOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const handleNavigate = (nextRoute: AppRoute, nextTargetId?: string) => {
    setRoute(nextRoute);
    setTargetId(nextTargetId);
    if (nextRoute !== 'verify') {
      setVerifyToken('');
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleOpenVerify = (certId: string) => {
    setVerifyToken('');
    setRoute('verify');
    setTargetId(certId);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  // Once synced to Firestore, progress completion is monotonic (cannot be removed to conflict with security rules)
  const toggleLessonComplete = (id: string) => {
    setProgress((prev) => {
      const exists = prev.completedLessonIds.includes(id);
      if (exists && authUser) return prev;
      return {
        ...prev,
        completedLessonIds: exists
          ? prev.completedLessonIds.filter((x) => x !== id)
          : [...prev.completedLessonIds, id],
      };
    });
  };

  const toggleMathComplete = (id: string) => {
    setProgress((prev) => {
      const exists = prev.completedMathIds.includes(id);
      if (exists && authUser) return prev;
      return {
        ...prev,
        completedMathIds: exists
          ? prev.completedMathIds.filter((x) => x !== id)
          : [...prev.completedMathIds, id],
      };
    });
  };

  const toggleAlgoComplete = (id: string) => {
    setProgress((prev) => {
      const exists = prev.completedAlgoIds.includes(id);
      if (exists && authUser) return prev;
      return {
        ...prev,
        completedAlgoIds: exists
          ? prev.completedAlgoIds.filter((x) => x !== id)
          : [...prev.completedAlgoIds, id],
      };
    });
  };

  const recordQuizAttempt = (quizId: string, passed: boolean) => {
    setProgress((prev) => ({
      ...prev,
      quizResults: {
        ...prev.quizResults,
        [quizId]: {
          score: passed ? 1 : 0,
          total: 1,
          passed,
          timestamp: new Date().toISOString(),
        },
      },
    }));
  };

  const recordDeckScore = (deckId: string, score: number, total: number) => {
    const passed = total > 0 && score / total >= 0.7;
    setProgress((prev) => ({
      ...prev,
      quizResults: {
        ...prev.quizResults,
        [deckId]: {
          score,
          total,
          passed,
          timestamp: new Date().toISOString(),
        },
      },
    }));
  };

  const recordCertificateExam = (trackId: CertificateTrackId, score: number, total: number) => {
    const pct = total > 0 ? Math.round((score / total) * 100) : 0;
    const passed = pct >= 90;
    setProgress((prev) => {
      const existing = prev.certificateExamResults[trackId];
      // Preserve highest achieved passing score if already passed, otherwise record latest
      const keepExistingHigher = existing && existing.passed && existing.pct > pct;
      const nextEntry = keepExistingHigher
        ? existing
        : {
            score,
            total,
            pct,
            passed,
            timestamp: new Date().toISOString(),
          };
      return {
        ...prev,
        certificateExamResults: {
          ...prev.certificateExamResults,
          [trackId]: nextEntry,
        },
      };
    });
  };

  const searchItems: SearchItem[] = useMemo(() => {
    const lessons = [...FOUNDATIONS_LESSONS, ...PYTHON_LESSONS, ...DATA_SCIENCE_LESSONS].map((l) => ({
      id: l.id,
      title: l.title,
      subtitle: `${l.moduleTitle} · ${l.chapter}`,
      category: 'Lesson' as const,
      route: 'curriculum' as AppRoute,
      targetId: l.id,
      formulaLatex: l.formulaLatex,
    }));

    const mathTopics = MATH_TOPICS.map((m) => ({
      id: m.id,
      title: m.title,
      subtitle: m.branchLabel,
      category: 'Mathematics' as const,
      route: 'math' as AppRoute,
      targetId: m.id,
      formulaLatex: m.formulaLatex,
    }));

    const algos = ALL_ALGORITHMS.map((a) => ({
      id: a.id,
      title: a.name,
      subtitle: a.categoryLabel,
      category: 'Algorithm' as const,
      route: 'algorithms' as AppRoute,
      targetId: a.id,
      formulaLatex: a.math.formulaLatex,
    }));

    const formulas = [
      ...MATH_TOPICS.map((m) => ({
        id: `formula-math-${m.id}`,
        title: `${m.title} Formula`,
        subtitle: m.branchLabel,
        category: 'Formula' as const,
        route: 'math' as AppRoute,
        targetId: m.id,
        formulaLatex: m.formulaLatex,
      })),
      ...ALL_ALGORITHMS.map((a) => ({
        id: `formula-algo-${a.id}`,
        title: `${a.name} Equation`,
        subtitle: a.categoryLabel,
        category: 'Formula' as const,
        route: 'algorithms' as AppRoute,
        targetId: a.id,
        formulaLatex: a.math.formulaLatex,
      })),
    ];

    const glossary = GLOSSARY_TERMS.map((g, i) => ({
      id: `glossary-${i}`,
      title: g.term,
      subtitle: `${g.category} — ${g.definition}`,
      category: 'Glossary' as const,
      route: 'curriculum' as AppRoute,
      formulaLatex: g.formula,
    }));

    const labs = VISUAL_LAB_CATALOG.map((v) => ({
      id: v.id,
      title: v.title,
      subtitle: v.subtitle,
      category: 'Visual Lab' as const,
      route: 'visual-lab' as AppRoute,
      targetId: v.id,
    }));

    return [...algos, ...mathTopics, ...lessons, ...labs, ...formulas, ...glossary];
  }, []);

  const filteredGlossary = useMemo(() => {
    const q = glossaryFilter.trim().toLowerCase();
    if (!q) return GLOSSARY_TERMS;
    return GLOSSARY_TERMS.filter(
      (g) =>
        g.term.toLowerCase().includes(q) ||
        g.category.toLowerCase().includes(q) ||
        g.definition.toLowerCase().includes(q),
    );
  }, [glossaryFilter]);

  const sidebarItems: {
    id: string;
    label: string;
    route: AppRoute;
    target?: string;
    icon: typeof Home;
    highlight?: boolean;
  }[] = [
    { id: 'home', label: 'Home', route: 'home', icon: Home },
    { id: 'curriculum', label: 'Curriculum', route: 'curriculum', icon: BookOpen },
    { id: 'math', label: 'Mathematics', route: 'math', icon: Calculator },
    { id: 'algorithms', label: 'Algorithms', route: 'algorithms', icon: BrainCircuit },
    { id: 'cost-function', label: 'Cost Function Lab', route: 'visual-lab', target: 'cost-function', icon: TrendingUp },
    { id: 'visual-lab', label: 'Visual Simulators', route: 'visual-lab', target: 'linear-regression', icon: PlayCircle },
    { id: 'dataset-lab', label: 'Dataset Lab', route: 'dataset-lab', icon: Database },
    { id: 'final-dashboard', label: 'Final ML Dashboard', route: 'final-dashboard', icon: LayoutDashboard, highlight: true },
    { id: 'evaluation', label: 'Model Evaluation', route: 'evaluation', icon: Gauge },
    { id: 'practice', label: 'Practice & Progress', route: 'practice', icon: Award },
    { id: 'achievements', label: 'Certificates (8)', route: 'achievements', icon: Trophy },
    ...(isAdminVerified
      ? [{ id: 'admin', label: 'Admin Dashboard', route: 'admin' as AppRoute, icon: ShieldAlert }]
      : []),
    { id: 'verify', label: 'Verify Certificate', route: 'verify', icon: ShieldCheck },
  ];

  const isAuthenticatedVerified = Boolean(authUser && authUser.emailVerified);
  const requiresWorkspaceAuth = !PUBLIC_ROUTES.has(route);

  return (
    <div className="min-h-screen flex flex-col bg-[#08080A] text-slate-100">
      <Navbar currentRoute={route} isAdminVerified={isAdminVerified} onNavigate={(r) => handleNavigate(r)} />

      {/* Contextual Breadcrumb & Quick Utilities Bar */}
      <div className="bg-[#0C0C0F] border-b border-white/10">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-11 flex items-center justify-between gap-4 text-xs">
          <nav className="flex items-center gap-1.5 text-slate-400 min-w-0" aria-label="Breadcrumb">
            <button
              type="button"
              onClick={() => handleNavigate('home')}
              className="hover:text-[#F2542D] transition-colors whitespace-nowrap cursor-pointer"
            >
              ALOK ML LAB
            </button>
            {route !== 'home' && (
              <>
                <ChevronRight className="w-3.5 h-3.5 text-slate-600 shrink-0" />
                <span className="text-slate-200 font-medium truncate">{ROUTE_LABELS[route]}</span>
              </>
            )}
          </nav>

          <div className="flex items-center gap-2 shrink-0">
            {isAdminVerified && (
              <button
                type="button"
                onClick={() => handleNavigate('admin')}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border transition-colors whitespace-nowrap cursor-pointer ${
                  route === 'admin'
                    ? 'bg-[#C8A046] border-[#E2C068] text-[#0A162E] font-bold'
                    : 'bg-[#0A162E] hover:bg-[#13284F] border-[#C8A046]/50 text-[#E2C068] font-semibold'
                }`}
              >
                <ShieldAlert className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Admin</span>
              </button>
            )}

            {authUser ? (
              firestoreConn.state === 'offline' || firestoreConn.state === 'error' ? (
                <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-amber-950/50 border border-amber-500/45 text-amber-200 whitespace-nowrap">
                  <ShieldAlert className="w-3.5 h-3.5 text-amber-400" />
                  <span className="hidden md:inline">Cloud Offline</span>
                  <button
                    type="button"
                    onClick={handleRetryFirestoreConnection}
                    className="underline underline-offset-2 text-amber-100 hover:text-white cursor-pointer"
                  >
                    Retry
                  </button>
                  <button
                    type="button"
                    onClick={handleSignOutGoogle}
                    title="Sign out"
                    aria-label="Sign out"
                    className="text-slate-300 hover:text-white ml-1 cursor-pointer"
                  >
                    <LogOut className="w-3.5 h-3.5" />
                  </button>
                </div>
              ) : (
                <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-emerald-950/40 border border-emerald-500/35 text-emerald-200 whitespace-nowrap">
                  <Cloud className="w-3.5 h-3.5 text-emerald-400" />
                  <span className="hidden md:inline max-w-[140px] truncate">
                    {cloudSyncing || firestoreConn.state === 'connecting'
                      ? 'Connecting...'
                      : authUser.email}
                  </span>
                  <span className="md:hidden">
                    {cloudSyncing || firestoreConn.state === 'connecting' ? 'Connecting...' : 'Connected'}
                  </span>
                  <button
                    type="button"
                    onClick={handleSignOutGoogle}
                    title="Sign out"
                    aria-label="Sign out"
                    className="text-slate-300 hover:text-white ml-1 cursor-pointer"
                  >
                    <LogOut className="w-3.5 h-3.5" />
                  </button>
                </div>
              )
            ) : (
              <button
                type="button"
                onClick={handleSignInGoogle}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#0A162E] hover:bg-[#13284F] border border-[#C8A046]/45 text-[#E2C068] font-semibold transition-colors whitespace-nowrap cursor-pointer"
              >
                <LogIn className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Student Login</span>
                <span className="sm:hidden">Login</span>
              </button>
            )}

            <button
              type="button"
              onClick={() => handleNavigate('final-dashboard')}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                route === 'final-dashboard'
                  ? 'bg-[#F2542D] text-white font-semibold'
                  : 'text-slate-300 hover:text-white hover:bg-white/10'
              }`}
            >
              <LayoutDashboard className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Final ML Dashboard</span>
            </button>

            <button
              type="button"
              onClick={() => setGlossaryOpen(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-slate-300 hover:text-white hover:bg-white/10 transition-colors whitespace-nowrap cursor-pointer"
            >
              <BookMarked className="w-3.5 h-3.5" />
              <span>Glossary</span>
            </button>

            <button
              type="button"
              onClick={() => setSearchOpen(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-white/5 hover:bg-white/10 border border-white/10 text-slate-200 transition-colors whitespace-nowrap cursor-pointer"
            >
              <Search className="w-3.5 h-3.5 text-[#F2542D]" />
              <span>Search</span>
              <span className="hidden md:inline text-[10px] text-slate-400 font-mono ml-1">⌘K</span>
            </button>
          </div>
        </div>
      </div>

      {/* Honest Firestore Offline Notice (never hides connectivity failures) */}
      {(firestoreConn.state === 'offline' || firestoreConn.state === 'error') && (
        <div className="bg-amber-950/55 border-b border-amber-500/40">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 py-2 flex flex-wrap items-center justify-between gap-3 text-xs text-amber-200">
            <span>
              <strong>Cloud Firestore Offline:</strong> Unable to reach database{' '}
              <span className="font-mono">{firestoreConn.projectId}</span> right now. Changes are saved locally until
              connection recovers.
            </span>
            <button
              type="button"
              onClick={handleRetryFirestoreConnection}
              className="px-3 py-1 rounded bg-amber-500/25 hover:bg-amber-500/35 border border-amber-400/50 text-amber-100 font-semibold cursor-pointer whitespace-nowrap"
            >
              Retry Cloud Sync
            </button>
          </div>
        </div>
      )}

      {/* Actionable Auth / Firestore Sync Error Notice */}
      {authError && (
        <div className="bg-rose-950/60 border-b border-rose-500/40">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 py-2 flex items-center justify-between gap-3 text-xs text-rose-200">
            <span className="truncate">{authError}</span>
            <button
              type="button"
              onClick={() => setAuthError(null)}
              aria-label="Dismiss alert"
              className="p-1 rounded hover:bg-white/10 cursor-pointer shrink-0"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* 60% Demo Certificate Notification Strip */}
      {progress.issuedDemoCertificate && !demoNoticeDismissed && route !== 'verify' && (
        <div className="bg-[#0A162E] border-b border-[#C8A046]/45">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2.5 text-slate-200">
              <Sparkles className="w-4 h-4 text-[#E2C068] shrink-0" />
              <span>
                <strong className="text-[#E2C068]">ALS AI Sample Demo Certificate Unlocked</strong> at{' '}
                {progress.issuedDemoCertificate.completionPct}% course progress (Preview only ·{' '}
                <span className="font-mono text-amber-300">{progress.issuedDemoCertificate.certificateId}</span>).
              </span>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setNewlyUnlockedCert(progress.issuedDemoCertificate)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] font-bold cursor-pointer whitespace-nowrap"
              >
                <Eye className="w-3.5 h-3.5" />
                View My Demo Certificate
              </button>
              <button
                type="button"
                onClick={() => setDemoNoticeDismissed(true)}
                aria-label="Dismiss demo certificate notification"
                className="p-1 rounded text-slate-400 hover:text-white hover:bg-white/10 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Main Workspace: Persistent Desktop Left Sidebar Rail + Page Content */}
      <div className="flex-1 flex">
        <aside
          aria-label="Workspace navigation"
          className="hidden lg:flex w-56 shrink-0 flex-col justify-between border-r border-white/10 bg-[#0C0C0F] p-3"
        >
          <div className="space-y-1 sticky top-20">
            <div className="px-2.5 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              ML Workspace
            </div>
            {sidebarItems.map((item) => {
              const Icon = item.icon;
              const isCostSub =
                item.id === 'cost-function'
                  ? route === 'visual-lab' && targetId === 'cost-function'
                  : item.id === 'visual-lab'
                  ? route === 'visual-lab' && targetId !== 'cost-function'
                  : route === item.route;

              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNavigate(item.route, item.target)}
                  className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
                    isCostSub
                      ? 'bg-[#F2542D] text-white font-semibold'
                      : item.highlight
                      ? 'bg-[#F2542D]/10 text-[#F2542D] border border-[#F2542D]/30 hover:bg-[#F2542D]/20'
                      : 'text-slate-300 hover:text-white hover:bg-white/5'
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" />
                  <span className="truncate">{item.label}</span>
                </button>
              );
            })}

            <div className="pt-4 mt-4 border-t border-white/10 px-2.5 space-y-1 text-[11px] text-slate-400">
              <div className="font-semibold text-slate-300 truncate">Dataset Session</div>
              <div className="font-mono text-white truncate">{datasetSession.dataset.fileName}</div>
              <div className="uppercase text-[#F2542D] font-semibold">{datasetSession.effectiveTask}</div>
            </div>
          </div>
        </aside>

        <main className="flex-1 min-w-0">
          {route === 'home' && (
            <HomePage
              onNavigate={handleNavigate}
              onOpenSearch={() => setSearchOpen(true)}
              onSignInGoogle={handleSignInGoogle}
              authUser={authUser}
              isAdminVerified={isAdminVerified}
              progress={progress}
            />
          )}

          {requiresWorkspaceAuth && !authReady && (
            <div className="max-w-2xl mx-auto px-4 sm:px-6 py-16">
              <div className="rounded-xl bg-[#121216] border border-white/10 p-8 text-center space-y-3">
                <div className="text-sm font-semibold text-white">Checking Google Sign-In session...</div>
                <p className="text-xs text-slate-400">
                  Loading isolated student workspace and Firestore permissions.
                </p>
              </div>
            </div>
          )}

          {requiresWorkspaceAuth && authReady && !isAuthenticatedVerified && (
            <div className="max-w-2xl mx-auto px-4 sm:px-6 py-14">
              <div className="rounded-2xl bg-[#121216] border border-[#C8A046]/45 p-8 space-y-6 text-center">
                <div className="w-12 h-12 rounded-full bg-[#0A162E] border border-[#C8A046]/50 flex items-center justify-center mx-auto">
                  <Lock className="w-5 h-5 text-[#E2C068]" />
                </div>
                <div className="space-y-2">
                  <div className="text-xs font-semibold uppercase tracking-wider text-[#E2C068]">
                    ALS AI Student Workspace · Google Sign-In Required
                  </div>
                  <h1 className="font-display text-2xl font-bold text-white">
                    Sign In to Access {ROUTE_LABELS[route]}
                  </h1>
                  <p className="text-sm text-slate-300 leading-relaxed">
                    Every student has an isolated learning record in Firebase Firestore. Sign in with your verified
                    Google account to track curriculum progress, take 90%+ certification exams, run One-Dataset ML labs,
                    and unlock ALS AI certificates.
                  </p>
                </div>

                <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
                  <button
                    type="button"
                    onClick={handleSignInGoogle}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] text-xs font-extrabold cursor-pointer"
                  >
                    <LogIn className="w-4 h-4" />
                    Sign In with Google
                  </button>
                  <button
                    type="button"
                    onClick={() => handleNavigate('verify')}
                    className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg border border-white/15 hover:bg-white/10 text-xs font-semibold text-white cursor-pointer"
                  >
                    <ShieldCheck className="w-4 h-4 text-emerald-400" />
                    Verify a Certificate
                  </button>
                  <button
                    type="button"
                    onClick={() => handleNavigate('home')}
                    className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg border border-white/10 hover:bg-white/5 text-xs font-medium text-slate-300 cursor-pointer"
                  >
                    Back to Home
                  </button>
                </div>
              </div>
            </div>
          )}

          {isAuthenticatedVerified && route === 'curriculum' && (
            <CurriculumPage
              initialLessonId={targetId}
              completedIds={progress.completedLessonIds}
              onToggleComplete={toggleLessonComplete}
              onRecordQuiz={recordQuizAttempt}
            />
          )}

          {isAuthenticatedVerified && route === 'math' && (
            <MathUniversityPage
              initialTopicId={targetId}
              completedMathIds={progress.completedMathIds}
              onToggleComplete={toggleMathComplete}
              onRecordQuiz={recordQuizAttempt}
            />
          )}

          {isAuthenticatedVerified && route === 'algorithms' && (
            <AlgorithmsPage
              session={datasetSession}
              initialTarget={targetId}
              completedAlgoIds={progress.completedAlgoIds}
              onToggleComplete={toggleAlgoComplete}
              onRecordQuiz={recordQuizAttempt}
              onNavigate={handleNavigate}
            />
          )}

          {isAuthenticatedVerified && route === 'visual-lab' && (
            <VisualLabPage
              key={targetId || 'default-lab'}
              initialLabId={(targetId as VisualLabId) || 'linear-regression'}
            />
          )}

          {isAuthenticatedVerified && route === 'dataset-lab' && (
            <DatasetLabPage
              session={datasetSession}
              onOpenDashboard={() => handleNavigate('final-dashboard')}
            />
          )}

          {isAuthenticatedVerified && route === 'final-dashboard' && (
            <FinalDashboardPage
              session={datasetSession}
              onNavigate={handleNavigate}
            />
          )}

          {isAuthenticatedVerified && route === 'evaluation' && <EvaluationPage />}

          {isAuthenticatedVerified && route === 'practice' && (
            <PracticePage
              progress={progress}
              authUser={authUser}
              onSignInGoogle={handleSignInGoogle}
              onRecordDeckScore={recordDeckScore}
              onUpdateName={(name) =>
                setProgress((prev) => ({ ...prev, learnerName: name || 'Alok Kumar' }))
              }
              onResetProgress={() => {
                if (authUser) return;
                setProgress(createFreshProgress('Alok Kumar'));
              }}
              onNavigate={handleNavigate}
            />
          )}

          {isAuthenticatedVerified && route === 'achievements' && (
            <AchievementsPage
              progress={progress}
              authUser={authUser}
              isAdminVerified={isAdminVerified}
              cloudSyncing={cloudSyncing}
              firestoreConnState={firestoreConn.state}
              onRetryConnection={handleRetryFirestoreConnection}
              suppressPagePrint={Boolean(newlyUnlockedCert)}
              onSignInGoogle={handleSignInGoogle}
              onSignOutGoogle={handleSignOutGoogle}
              onUpdateName={(name) =>
                setProgress((prev) => ({ ...prev, learnerName: name || 'Alok Kumar' }))
              }
              onRecordCertificateExam={recordCertificateExam}
              onNavigate={handleNavigate}
              onOpenVerify={handleOpenVerify}
              onPreviewCertificate={(cert) => setNewlyUnlockedCert(cert)}
            />
          )}

          {isAuthenticatedVerified && route === 'admin' && (
            <AdminDashboardPage
              progress={progress}
              isAdminVerified={isAdminVerified}
              isBootstrappedOwner={isBootstrappedOwner}
              adminEmail={authUser?.email || null}
              onPreviewCertificate={(cert) => setNewlyUnlockedCert(cert)}
              onOpenVerify={handleOpenVerify}
              onNavigate={handleNavigate}
            />
          )}

          {route === 'verify' && (
            <VerifyCertificatePage
              progress={progress}
              suppressPagePrint={Boolean(newlyUnlockedCert)}
              initialVerifyId={targetId}
              initialToken={verifyToken}
              onNavigate={handleNavigate}
            />
          )}
        </main>
      </div>

      {/* Clean Educational Footer */}
      <footer className="border-t border-white/10 bg-[#050507] py-8">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
          <div className="space-y-1">
            <div className="font-display text-base font-bold text-white">
              ALOK ML LAB · <span className="text-[#E2C068]">ALS AI</span>
            </div>
            <p className="text-xs text-slate-400">
              Artificial Learning Systems · Founder: Alok Kumar · Learn. Build. Prove Your Skills.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-slate-300">
            {(
              [
                ['curriculum', 'Curriculum'],
                ['math', 'Mathematics'],
                ['algorithms', 'Algorithms'],
                ['visual-lab', 'Visual Lab'],
                ['dataset-lab', 'Dataset Lab'],
                ['final-dashboard', 'Final ML Dashboard'],
                ['evaluation', 'Model Evaluation'],
                ['practice', 'Practice & Progress'],
                ['achievements', 'Certificates'],
                ['verify', 'Verify Certificate'],
              ] as [AppRoute, string][]
            ).map(([r, label]) => (
              <button
                key={r}
                type="button"
                onClick={() => handleNavigate(r)}
                className="hover:text-[#F2542D] transition-colors whitespace-nowrap cursor-pointer"
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </footer>

      {/* Automatic Certificate Unlocked Modal */}
      <CertificateUnlockModal
        certificate={newlyUnlockedCert}
        onClose={() => setNewlyUnlockedCert(null)}
        onOpenAchievements={() => handleNavigate('achievements')}
        onOpenVerify={handleOpenVerify}
      />

      {/* Global Search Modal */}
      <GlobalSearchModal
        isOpen={searchOpen}
        onClose={() => setSearchOpen(false)}
        items={searchItems}
        onSelect={handleNavigate}
      />

      {/* ML Glossary Modal */}
      {glossaryOpen && (
        <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="w-full max-w-3xl max-h-[85vh] bg-[#121216] border border-white/15 rounded-xl shadow-2xl flex flex-col overflow-hidden">
            <div className="flex items-center justify-between gap-4 px-5 py-4 border-b border-white/10">
              <div>
                <h2 className="font-display text-lg font-bold text-white">Classical ML Glossary</h2>
                <p className="text-xs text-slate-400">Quick reference definitions and key formulas.</p>
              </div>
              <button
                type="button"
                onClick={() => setGlossaryOpen(false)}
                aria-label="Close glossary"
                className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-white/10 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="px-5 py-3 border-b border-white/10 bg-[#08080A]">
              <input
                type="text"
                value={glossaryFilter}
                onChange={(e) => setGlossaryFilter(e.target.value)}
                placeholder="Filter glossary terms..."
                className="w-full bg-[#121216] border border-white/15 rounded-lg px-3 py-2 text-sm text-white placeholder-slate-400 focus:outline-none focus:border-[#F2542D]"
              />
            </div>

            <div className="overflow-y-auto p-5 space-y-3">
              {filteredGlossary.map((g) => (
                <div
                  key={g.term}
                  className="rounded-lg bg-[#08080A] border border-white/10 p-4 space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-3">
                    <div className="text-sm font-semibold text-white">{g.term}</div>
                    <span className="text-xs text-[#F2542D] font-medium">{g.category}</span>
                  </div>
                  <p className="text-sm text-slate-300 leading-relaxed">{g.definition}</p>
                  {g.formula && (
                    <div className="pt-1 text-slate-200 overflow-x-auto">
                      <MathFormula latex={g.formula} />
                    </div>
                  )}
                </div>
              ))}
              {filteredGlossary.length === 0 && (
                <p className="text-sm text-slate-400 text-center py-6">No matching glossary terms.</p>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
