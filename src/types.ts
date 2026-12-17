export type AppRoute =
  | 'home'
  | 'curriculum'
  | 'math'
  | 'algorithms'
  | 'visual-lab'
  | 'dataset-lab'
  | 'final-dashboard'
  | 'evaluation'
  | 'practice'
  | 'achievements'
  | 'admin'
  | 'verify';

export type CertificateTrackId =
  | 'ml-fundamentals'
  | 'ml-mathematics'
  | 'data-preprocessing'
  | 'regression-algorithms'
  | 'classification-algorithms'
  | 'clustering-algorithms'
  | 'ml-advanced'
  | 'complete-ml-mastery';

export interface CertificateExamResult {
  score: number;
  total: number;
  pct: number;
  passed: boolean; // strictly pct >= 90
  timestamp: string;
}

export type CertificateType = 'demo' | 'official';

export type VerificationStatus =
  | 'DEMO – NOT OFFICIALLY VERIFIED'
  | 'OFFICIALLY VERIFIED';

export interface IssuedCertificate {
  certificateId: string;
  certificateType: CertificateType;
  verificationStatus: VerificationStatus;
  trackId: CertificateTrackId;
  trackName: string;
  programTitle: string;
  achievementDescription: string;
  studentName: string;
  completionPct: number;
  scorePct: number;
  courseStartDate: string;
  courseEndDate: string;
  issuedDateISO: string;
  issuedDateFormatted: string;
  completedRequirementsCount: number;
  checksum: string;
  verificationUrl: string;
  issuerName: 'ALS AI';
  issuerFullForm: 'Artificial Learning Systems';
  platformName: 'ALOK ML LAB';
  signatoryName: 'Alok Kumar';
  revoked?: boolean;
  revokedReason?: string;
}

export interface AdminStudentRecord {
  ownerUid: string;
  learnerName: string;
  studentEmail?: string;
  enrolledDateISO: string;
  completedLessonIds: string[];
  completedMathIds: string[];
  completedAlgoIds: string[];
  examResults: Record<string, CertificateExamResult>;
  updatedAtISO?: string;
}

export interface AdminCertificateRecord extends IssuedCertificate {
  ownerUid: string;
}

export interface AdminRoleRecord {
  uid: string;
  email: string;
  role: 'owner' | 'admin';
  grantedBy: string;
}

export type DifficultyLevel = 'beginner' | 'intermediate' | 'advanced';

export interface QuizQuestion {
  id: string;
  question: string;
  options: string[];
  correctIndex: number;
  explanation: string;
  topicTag?: string;
  kind?: 'mcq' | 'numerical' | 'formula' | 'python' | 'algorithm-id' | 'conceptual';
}

export interface Lesson {
  id: string;
  moduleId: 'foundations' | 'python' | 'data-science';
  moduleTitle: string;
  chapter: string;
  title: string;
  shortDef: string;
  plainEnglish: string;
  everydayExample: string;
  diagramType?: 'ml-loop' | 'bias-variance' | 'train-val-test' | 'types-of-ml' | 'scaling' | 'leakage' | 'python-structure' | 'eda-flow';
  workingSteps: string[];
  formulaLatex?: string;
  numericalExample?: {
    setup: string;
    steps: string[];
    result: string;
  };
  pythonCode: string;
  pythonOutput: string;
  levels: {
    beginner: string;
    intermediate: string;
    advanced: string;
  };
  quiz: QuizQuestion;
  relatedIds?: string[];
}

export type MathBranch =
  | 'algebra'
  | 'linear-algebra'
  | 'calculus'
  | 'probability'
  | 'statistics'
  | 'information-theory';

export interface MathTopic {
  id: string;
  branch: MathBranch;
  branchLabel: string;
  title: string;
  whyNeeded: string;
  plainEnglish: string;
  everydayExample: string;
  formulaLatex: string;
  symbols: { symbol: string; meaning: string }[];
  derivationSteps: string[];
  numericalExample: {
    problem: string;
    steps: { label: string; calculation: string; meaning: string }[];
    finalAnswer: string;
  };
  mlConnection: string;
  pythonCode: string;
  pythonOutput: string;
  quiz: QuizQuestion;
  interactiveEngineId?: MathEngineId;
}

export type MathEngineId =
  | 'linear-regression'
  | 'multiple-regression'
  | 'gradient-descent'
  | 'logistic-regression'
  | 'knn'
  | 'decision-tree-gini'
  | 'naive-bayes'
  | 'svm-margin'
  | 'kmeans'
  | 'pca'
  | 'evaluation-metrics';

export type AlgorithmCategory =
  | 'regression'
  | 'classification'
  | 'clustering'
  | 'dimensionality-reduction'
  | 'association-rules'
  | 'anomaly-detection'
  | 'reinforcement-learning';

export interface AlgorithmEntry {
  id: string;
  name: string;
  category: AlgorithmCategory;
  categoryLabel: string;
  shortDef: string;
  plainEnglish: string;
  realLifeExample: string;
  dataRequirements: string;
  howItWorks: string[];
  math: {
    whyNeeded: string;
    objectiveFunction: string;
    formulaLatex: string;
    symbols: { symbol: string; meaning: string }[];
    derivation: string[];
    numericalSteps: { step: string; formula: string; substitution: string; intermediate: string; meaning: string }[];
    finalResult: string;
  };
  mathEngineId?: MathEngineId;
  visualLabId?: VisualLabId;
  pythonCode: string;
  pythonOutput: string;
  advantages: string[];
  disadvantages: string[];
  applications: string[];
  limitations: string[];
  whenToUse: string;
  whenNotToUse: string;
  comparison: { algorithm: string; difference: string }[];
  practiceQuestions: QuizQuestion[];
  interviewQuestions: { question: string; answer: string }[];
}

export type VisualLabId =
  | 'linear-regression'
  | 'cost-function'
  | 'gradient-descent'
  | 'knn'
  | 'decision-tree'
  | 'kmeans'
  | 'hierarchical'
  | 'pca'
  | 'confusion-matrix'
  | 'dbscan'
  | 'q-learning';

export interface UserProgress {
  completedLessonIds: string[];
  completedMathIds: string[];
  completedAlgoIds: string[];
  quizResults: Record<string, { score: number; total: number; passed: boolean; timestamp: string }>;
  certificateExamResults: Record<string, CertificateExamResult>;
  issuedDemoCertificate: IssuedCertificate | null;
  issuedCertificates: IssuedCertificate[];
  enrolledDateISO: string;
  streakDays: number;
  lastVisitDate: string;
  learnerName: string;
}

export interface SearchItem {
  id: string;
  title: string;
  subtitle: string;
  category: 'Lesson' | 'Mathematics' | 'Algorithm' | 'Formula' | 'Glossary' | 'Visual Lab';
  route: AppRoute;
  targetId?: string;
  formulaLatex?: string;
}
