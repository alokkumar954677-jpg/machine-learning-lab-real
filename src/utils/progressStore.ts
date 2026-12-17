import { ALL_ALGORITHMS } from '../data/algorithms';
import { CERTIFICATE_TRACKS, CertificateTrackSpec } from '../data/certificateTracks';
import { DATA_SCIENCE_LESSONS, FOUNDATIONS_LESSONS } from '../data/curriculumFoundations';
import { PYTHON_LESSONS } from '../data/curriculumPython';
import { MATH_TOPICS } from '../data/mathUniversity';
import {
  CertificateExamResult,
  CertificateTrackId,
  CertificateType,
  IssuedCertificate,
  UserProgress,
  VerificationStatus,
} from '../types';

const LEGACY_STORAGE_KEY = 'alok_ml_lab_progress_v1';
const STORAGE_KEY_PREFIX = 'alok_ml_lab_progress_v2';

function storageKeyForUid(uid?: string | null): string {
  return uid ? `${STORAGE_KEY_PREFIX}_${uid}` : `${STORAGE_KEY_PREFIX}_guest`;
}

export const getTodayISO = () => new Date().toISOString().slice(0, 10);

export function createFreshProgress(learnerName = 'Alok Kumar'): UserProgress {
  const today = getTodayISO();
  return {
    completedLessonIds: [],
    completedMathIds: [],
    completedAlgoIds: [],
    quizResults: {},
    certificateExamResults: {},
    issuedDemoCertificate: null,
    issuedCertificates: [],
    enrolledDateISO: today,
    streakDays: 1,
    lastVisitDate: today,
    learnerName: learnerName.trim() || 'Alok Kumar',
  };
}

export const DEFAULT_PROGRESS: UserProgress = createFreshProgress('Alok Kumar');

function uniqStrings(arr: unknown): string[] {
  if (!Array.isArray(arr)) return [];
  return Array.from(new Set(arr.filter((v): v is string => typeof v === 'string' && v.trim().length > 0)));
}

export function loadProgress(uid?: string | null): UserProgress {
  try {
    const key = storageKeyForUid(uid);
    let raw = localStorage.getItem(key);
    if (!raw && !uid) {
      raw = localStorage.getItem(LEGACY_STORAGE_KEY);
    }
    if (!raw) return createFreshProgress();
    const parsed = JSON.parse(raw) as Partial<UserProgress>;
    const today = getTodayISO();
    const last = parsed.lastVisitDate || today;
    let streak = parsed.streakDays ?? 1;

    if (last !== today) {
      const diffMs = new Date(today).getTime() - new Date(last).getTime();
      const diffDays = Math.round(diffMs / (1000 * 60 * 60 * 24));
      if (diffDays === 1) streak += 1;
      else if (diffDays > 1) streak = 1;
    }

    // Never invent an enrollment date if an older local session lacked one
    const enrolledDateISO =
      typeof parsed.enrolledDateISO === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(parsed.enrolledDateISO)
        ? parsed.enrolledDateISO
        : '';

    const normalizedName =
      typeof parsed.learnerName === 'string' && parsed.learnerName.trim()
        ? parsed.learnerName.trim() === 'ML Student'
          ? 'Alok Kumar'
          : parsed.learnerName.trim()
        : 'Alok Kumar';

    return {
      completedLessonIds: uniqStrings(parsed.completedLessonIds),
      completedMathIds: uniqStrings(parsed.completedMathIds),
      completedAlgoIds: uniqStrings(parsed.completedAlgoIds),
      quizResults: parsed.quizResults && typeof parsed.quizResults === 'object' ? parsed.quizResults : {},
      certificateExamResults:
        parsed.certificateExamResults && typeof parsed.certificateExamResults === 'object'
          ? parsed.certificateExamResults
          : {},
      issuedDemoCertificate:
        parsed.issuedDemoCertificate &&
        typeof parsed.issuedDemoCertificate === 'object' &&
        parsed.issuedDemoCertificate.certificateType === 'demo'
          ? parsed.issuedDemoCertificate
          : null,
      issuedCertificates: Array.isArray(parsed.issuedCertificates)
        ? parsed.issuedCertificates.filter((c) => c && c.certificateType === 'official')
        : [],
      enrolledDateISO,
      streakDays: streak,
      lastVisitDate: today,
      learnerName: normalizedName,
    };
  } catch {
    return createFreshProgress();
  }
}

export function saveProgress(progress: UserProgress, uid?: string | null): void {
  try {
    localStorage.setItem(storageKeyForUid(uid), JSON.stringify(progress));
  } catch {
    // Ignore storage quota errors cleanly
  }
}

export interface OverallProgressStats {
  totalLessons: number;
  totalMath: number;
  totalAlgos: number;
  completedTotal: number;
  grandTotal: number;
  overallPct: number;
}

export function computeOverallProgress(progress: UserProgress): OverallProgressStats {
  const totalLessons = FOUNDATIONS_LESSONS.length + PYTHON_LESSONS.length + DATA_SCIENCE_LESSONS.length;
  const totalMath = MATH_TOPICS.length;
  const totalAlgos = ALL_ALGORITHMS.length;
  const grandTotal = totalLessons + totalMath + totalAlgos;

  // Deduplicate IDs in case stale items existed
  const lessonSet = new Set([
    ...FOUNDATIONS_LESSONS.map((l) => l.id),
    ...PYTHON_LESSONS.map((l) => l.id),
    ...DATA_SCIENCE_LESSONS.map((l) => l.id),
  ]);
  const mathSet = new Set(MATH_TOPICS.map((m) => m.id));
  const algoSet = new Set(ALL_ALGORITHMS.map((a) => a.id));

  const doneLessons = progress.completedLessonIds.filter((id) => lessonSet.has(id)).length;
  const doneMath = progress.completedMathIds.filter((id) => mathSet.has(id)).length;
  const doneAlgos = progress.completedAlgoIds.filter((id) => algoSet.has(id)).length;
  const completedTotal = doneLessons + doneMath + doneAlgos;
  const overallPct = grandTotal > 0 ? Math.round((completedTotal / grandTotal) * 100) : 0;

  return {
    totalLessons,
    totalMath,
    totalAlgos,
    completedTotal,
    grandTotal,
    overallPct,
  };
}

export interface BadgeDef {
  id: string;
  title: string;
  criteria: string;
  earned: boolean;
}

export function computeEarnedBadges(p: UserProgress): BadgeDef[] {
  const passedQuizzes = Object.values(p.quizResults).filter((q) => q.passed).length;
  const { completedTotal, overallPct } = computeOverallProgress(p);
  const certsCount = p.issuedCertificates.length;

  return [
    {
      id: 'first-step',
      title: 'First Step in ML',
      criteria: 'Complete at least 1 lesson, math topic, or algorithm',
      earned: completedTotal >= 1,
    },
    {
      id: 'foundations-explorer',
      title: 'Foundations & Python Builder',
      criteria: 'Complete 5+ curriculum lessons',
      earned: p.completedLessonIds.length >= 5,
    },
    {
      id: 'math-scholar',
      title: 'Step-by-Step Mathematician',
      criteria: 'Complete 4+ Mathematics University topics',
      earned: p.completedMathIds.length >= 4,
    },
    {
      id: 'algo-master',
      title: 'Classical Algorithm Explorer',
      criteria: 'Study and mark complete 5+ ML algorithms',
      earned: p.completedAlgoIds.length >= 5,
    },
    {
      id: 'demo-milestone-60',
      title: '60% Program Milestone (Demo)',
      criteria: 'Reach 60% overall course completion to preview the ALS AI Demo Certificate',
      earned: overallPct >= 60 || Boolean(p.issuedDemoCertificate),
    },
    {
      id: 'certified-specialist',
      title: 'ALS AI Credentialed Graduate',
      criteria: 'Pass mandatory study units + 90%+ verification exams for an official ALS AI certificate',
      earned: certsCount >= 1 && passedQuizzes >= 0,
    },
  ];
}

// ============================================================================
// Certificate Eligibility, Deterministic ALS AI IDs & QR Token Verification
// ============================================================================

export interface TrackEligibility {
  trackId: CertificateTrackId;
  requiredLessonsTotal: number;
  completedLessonsCount: number;
  missingLessonIds: string[];
  requiredMathTotal: number;
  completedMathCount: number;
  missingMathIds: string[];
  requiredAlgosTotal: number;
  completedAlgosCount: number;
  missingAlgoIds: string[];
  totalRequiredUnits: number;
  completedRequiredUnits: number;
  studyProgressPct: number;
  allStudyComplete: boolean;
  examResult?: CertificateExamResult;
  examPassed90: boolean;
  missingMandatoryExams: CertificateTrackId[];
  allMandatoryExamsPassed90: boolean;
  eligible: boolean;
}

export function evaluateTrackEligibility(
  track: CertificateTrackSpec,
  progress: UserProgress,
): TrackEligibility {
  const lessonSet = new Set(progress.completedLessonIds);
  const mathSet = new Set(progress.completedMathIds);
  const algoSet = new Set(progress.completedAlgoIds);

  const missingLessonIds = track.requiredLessonIds.filter((id) => !lessonSet.has(id));
  const missingMathIds = track.requiredMathIds.filter((id) => !mathSet.has(id));
  const missingAlgoIds = track.requiredAlgoIds.filter((id) => !algoSet.has(id));

  const completedLessonsCount = track.requiredLessonIds.length - missingLessonIds.length;
  const completedMathCount = track.requiredMathIds.length - missingMathIds.length;
  const completedAlgosCount = track.requiredAlgoIds.length - missingAlgoIds.length;

  const totalRequiredUnits =
    track.requiredLessonIds.length + track.requiredMathIds.length + track.requiredAlgoIds.length;
  const completedRequiredUnits = completedLessonsCount + completedMathCount + completedAlgosCount;

  const studyProgressPct =
    totalRequiredUnits > 0 ? Math.round((completedRequiredUnits / totalRequiredUnits) * 100) : 100;
  const allStudyComplete =
    missingLessonIds.length === 0 && missingMathIds.length === 0 && missingAlgoIds.length === 0;

  const examResult = progress.certificateExamResults[track.id];
  const examPassed90 = Boolean(examResult && examResult.pct >= track.passingScorePct && examResult.passed);

  // For Complete Machine Learning Mastery, enforce >= 90% in ALL mandatory final assessments
  // (including every core specialization assessment + comprehensive ML exam).
  const mandatoryExamIds: CertificateTrackId[] =
    track.id === 'complete-ml-mastery'
      ? CERTIFICATE_TRACKS.map((t) => t.id)
      : [track.id];

  const missingMandatoryExams = mandatoryExamIds.filter((id) => {
    const r = progress.certificateExamResults[id];
    return !(r && r.pct >= 90 && r.passed);
  });

  const allMandatoryExamsPassed90 = missingMandatoryExams.length === 0;

  return {
    trackId: track.id,
    requiredLessonsTotal: track.requiredLessonIds.length,
    completedLessonsCount,
    missingLessonIds,
    requiredMathTotal: track.requiredMathIds.length,
    completedMathCount,
    missingMathIds,
    requiredAlgosTotal: track.requiredAlgoIds.length,
    completedAlgosCount,
    missingAlgoIds,
    totalRequiredUnits,
    completedRequiredUnits,
    studyProgressPct,
    allStudyComplete,
    examResult,
    examPassed90,
    missingMandatoryExams,
    allMandatoryExamsPassed90,
    eligible: allStudyComplete && allMandatoryExamsPassed90,
  };
}

function fnv1aHash(input: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).toUpperCase().padStart(8, '0');
}

export function computeCertificateChecksum(payload: {
  certificateId: string;
  certificateType: CertificateType;
  trackId: CertificateTrackId;
  studentName: string;
  completionPct: number;
  scorePct: number;
  issuedDateISO: string;
}): string {
  const canonical = `${payload.certificateId}|${payload.certificateType}|${payload.trackId}|${payload.studentName
    .trim()
    .toUpperCase()}|${payload.completionPct}|${payload.scorePct}|${payload.issuedDateISO}|ALS_AI_ARTIFICIAL_LEARNING_SYSTEMS`;
  return fnv1aHash(canonical);
}

export interface CompactVerificationPayload {
  id: string;
  ct: CertificateType;
  st: VerificationStatus;
  t: CertificateTrackId;
  n: string;
  cp: number;
  s: number;
  sd: string;
  ed: string;
  d: string;
  u: number;
  c: string;
}

function toBase64Url(str: string): string {
  const bytes = new TextEncoder().encode(str);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function fromBase64Url(b64: string): string {
  const norm = b64.replace(/-/g, '+').replace(/_/g, '/');
  const pad = norm.length % 4 === 0 ? '' : '='.repeat(4 - (norm.length % 4));
  const bin = atob(norm + pad);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return new TextDecoder().decode(bytes);
}

export function buildVerificationUrl(
  cert: Omit<IssuedCertificate, 'verificationUrl'>,
  origin?: string,
): string {
  const baseOrigin =
    origin ||
    (typeof window !== 'undefined' && window.location?.origin
      ? window.location.origin
      : 'https://alokmllab.edu');

  const payload: CompactVerificationPayload = {
    id: cert.certificateId,
    ct: cert.certificateType,
    st: cert.verificationStatus,
    t: cert.trackId,
    n: cert.studentName,
    cp: cert.completionPct,
    s: cert.scorePct,
    sd: cert.courseStartDate,
    ed: cert.courseEndDate,
    d: cert.issuedDateISO,
    u: cert.completedRequirementsCount,
    c: cert.checksum,
  };
  const token = toBase64Url(JSON.stringify(payload));
  return `${baseOrigin}/?verify=${encodeURIComponent(cert.certificateId)}&d=${encodeURIComponent(token)}`;
}

export function verifySignedToken(expectedCertId: string, token: string): IssuedCertificate | null {
  try {
    const rawJson = fromBase64Url(token);
    const data = JSON.parse(rawJson) as Partial<CompactVerificationPayload>;
    if (
      !data ||
      data.id !== expectedCertId ||
      (data.ct !== 'demo' && data.ct !== 'official') ||
      !data.t ||
      !data.n ||
      typeof data.cp !== 'number' ||
      typeof data.s !== 'number' ||
      !data.d ||
      !data.c
    ) {
      return null;
    }

    // Strict verification guards: official must be >= 90% and 100% completion; student demo >= 60%; owner sample preview allowed 0-100%
    const isOwnerPreviewId = data.id.endsWith('-DEMO-OWNER');
    if (data.ct === 'official' && (data.s < 90 || data.cp < 100)) return null;
    if (data.ct === 'demo' && !isOwnerPreviewId && data.cp < 60) return null;
    if (data.ct === 'demo' && (data.cp < 0 || data.cp > 100)) return null;

    const track = CERTIFICATE_TRACKS.find((tr) => tr.id === data.t);
    if (!track) return null;

    const expectedStatus: VerificationStatus =
      data.ct === 'demo' ? 'DEMO – NOT OFFICIALLY VERIFIED' : 'OFFICIALLY VERIFIED';

    const recomputed = computeCertificateChecksum({
      certificateId: data.id,
      certificateType: data.ct,
      trackId: track.id,
      studentName: data.n,
      completionPct: data.cp,
      scorePct: data.s,
      issuedDateISO: data.d,
    });
    if (recomputed !== data.c) return null;

    const certBase: Omit<IssuedCertificate, 'verificationUrl'> = {
      certificateId: data.id,
      certificateType: data.ct,
      verificationStatus: expectedStatus,
      trackId: track.id,
      trackName:
        data.ct === 'demo'
          ? isOwnerPreviewId
            ? 'Complete Machine Learning Program (Owner Demo Preview)'
            : 'Complete Machine Learning Program (Demo)'
          : track.name,
      programTitle: data.ct === 'demo' ? 'Complete Machine Learning Program' : track.programTitle,
      achievementDescription:
        data.ct === 'demo'
          ? isOwnerPreviewId
            ? 'SAMPLE – DEMO CERTIFICATE generated in Owner Preview Mode inside ALOK ML LAB. Strictly for layout and verification testing — not an earned or official qualification.'
            : 'Preliminary 60% milestone preview issued strictly for design evaluation and demonstration within ALOK ML LAB. Not an officially verified credential.'
          : track.achievementDescription,
      studentName: data.n,
      completionPct: data.cp,
      scorePct: data.s,
      courseStartDate: data.sd || 'Not Recorded',
      courseEndDate: data.ed || formatCertificateDate(data.d),
      issuedDateISO: data.d,
      issuedDateFormatted: formatCertificateDate(data.d),
      completedRequirementsCount: typeof data.u === 'number' ? data.u : 0,
      checksum: data.c,
      issuerName: 'ALS AI',
      issuerFullForm: 'Artificial Learning Systems',
      platformName: 'ALOK ML LAB',
      signatoryName: 'Alok Kumar',
    };

    return {
      ...certBase,
      verificationUrl: buildVerificationUrl(certBase),
    };
  } catch {
    return null;
  }
}

export function formatCertificateDate(isoDate: string): string {
  if (!isoDate || !/^\d{4}-\d{2}-\d{2}$/.test(isoDate)) return 'Not Recorded';
  const dt = new Date(`${isoDate}T12:00:00Z`);
  if (Number.isNaN(dt.getTime())) return 'Not Recorded';
  return dt.toLocaleDateString('en-US', {
    year: 'numeric',
    month: 'long',
    day: 'numeric',
  });
}

/**
 * Generates an ephemeral Sample Demo Certificate preview for the verified Owner/Admin at ANY
 * course completion percentage (including 0%). Never creates an official or earned credential.
 */
export function buildOwnerDemoPreviewCertificate(progress: UserProgress): IssuedCertificate {
  const { completedTotal, overallPct } = computeOverallProgress(progress);
  const todayISO = getTodayISO();
  const year = todayISO.slice(0, 4);
  const studentName = (progress.learnerName || 'Alok Kumar').trim() || 'Alok Kumar';
  const certificateId = `ALS-AI-ML-${year}-DEMO-OWNER`;
  const courseStartDate = progress.enrolledDateISO
    ? formatCertificateDate(progress.enrolledDateISO)
    : formatCertificateDate(todayISO);
  const courseEndDate = formatCertificateDate(todayISO);

  const checksum = computeCertificateChecksum({
    certificateId,
    certificateType: 'demo',
    trackId: 'complete-ml-mastery',
    studentName,
    completionPct: overallPct,
    scorePct: 0,
    issuedDateISO: todayISO,
  });

  const certBase: Omit<IssuedCertificate, 'verificationUrl'> = {
    certificateId,
    certificateType: 'demo',
    verificationStatus: 'DEMO – NOT OFFICIALLY VERIFIED',
    trackId: 'complete-ml-mastery',
    trackName: 'Complete Machine Learning Program (Owner Demo Preview)',
    programTitle: 'Complete Machine Learning Program',
    achievementDescription: `SAMPLE – DEMO CERTIFICATE generated in Owner Preview Mode (${overallPct}% coursework completion) inside ALOK ML LAB. Strictly for layout and verification testing — not an earned or official qualification.`,
    studentName,
    completionPct: overallPct,
    scorePct: 0,
    courseStartDate,
    courseEndDate,
    issuedDateISO: todayISO,
    issuedDateFormatted: formatCertificateDate(todayISO),
    completedRequirementsCount: completedTotal,
    checksum,
    issuerName: 'ALS AI',
    issuerFullForm: 'Artificial Learning Systems',
    platformName: 'ALOK ML LAB',
    signatoryName: 'Alok Kumar',
  };

  return {
    ...certBase,
    verificationUrl: buildVerificationUrl(certBase),
  };
}

/**
 * Unlocks the ALS AI Demo Certificate automatically when overall ML course completion >= 60%.
 * Requires NO 90% assessments and remains strictly marked as DEMO – NOT OFFICIALLY VERIFIED.
 */
export function issueDemoCertificateIfEligible(
  progress: UserProgress,
  ownerUid?: string,
): {
  nextProgress: UserProgress;
  newlyIssuedDemo: IssuedCertificate | null;
} {
  if (progress.issuedDemoCertificate) {
    return { nextProgress: progress, newlyIssuedDemo: null };
  }

  const { completedTotal, overallPct } = computeOverallProgress(progress);
  if (overallPct < 60) {
    return { nextProgress: progress, newlyIssuedDemo: null };
  }

  const todayISO = getTodayISO();
  const year = todayISO.slice(0, 4);
  const studentName = (progress.learnerName || 'Alok Kumar').trim() || 'Alok Kumar';
  const demoSeed = `${ownerUid || studentName.toUpperCase()}|${progress.enrolledDateISO || todayISO}|${completedTotal}|DEMO`;
  const demoHash = fnv1aHash(demoSeed).slice(0, 8);
  const certificateId = `ALS-AI-ML-${year}-DEMO-${demoHash}`;
  const courseStartDate = progress.enrolledDateISO
    ? formatCertificateDate(progress.enrolledDateISO)
    : 'Not Recorded';
  const courseEndDate = formatCertificateDate(todayISO);

  const checksum = computeCertificateChecksum({
    certificateId,
    certificateType: 'demo',
    trackId: 'complete-ml-mastery',
    studentName,
    completionPct: overallPct,
    scorePct: 0,
    issuedDateISO: todayISO,
  });

  const certBase: Omit<IssuedCertificate, 'verificationUrl'> = {
    certificateId,
    certificateType: 'demo',
    verificationStatus: 'DEMO – NOT OFFICIALLY VERIFIED',
    trackId: 'complete-ml-mastery',
    trackName: 'Complete Machine Learning Program (Demo Preview)',
    programTitle: 'Complete Machine Learning Program',
    achievementDescription:
      'Sample demonstration milestone issued upon reaching 60% overall Classical Machine Learning coursework inside ALOK ML LAB. This preview is for layout and verification testing and does not represent an earned final qualification.',
    studentName,
    completionPct: overallPct,
    scorePct: 0,
    courseStartDate,
    courseEndDate,
    issuedDateISO: todayISO,
    issuedDateFormatted: formatCertificateDate(todayISO),
    completedRequirementsCount: completedTotal,
    checksum,
    issuerName: 'ALS AI',
    issuerFullForm: 'Artificial Learning Systems',
    platformName: 'ALOK ML LAB',
    signatoryName: 'Alok Kumar',
  };

  const fullDemo: IssuedCertificate = {
    ...certBase,
    verificationUrl: buildVerificationUrl(certBase),
  };

  return {
    nextProgress: {
      ...progress,
      issuedDemoCertificate: fullDemo,
    },
    newlyIssuedDemo: fullDemo,
  };
}

/**
 * Unlocks Official ALS AI Earned Certificates strictly when mandatory lessons, math topics,
 * algorithms (100%) AND >= 90% in mandatory final assessment(s) are genuinely achieved.
 */
export function issueEligibleCertificates(
  progress: UserProgress,
  ownerUid?: string,
): {
  nextProgress: UserProgress;
  newlyIssued: IssuedCertificate[];
} {
  const existingMap = new Map<CertificateTrackId, IssuedCertificate>();
  for (const cert of progress.issuedCertificates) {
    if (cert.certificateType === 'official') {
      existingMap.set(cert.trackId, cert);
    }
  }

  const newlyIssued: IssuedCertificate[] = [];
  const todayISO = getTodayISO();
  const displayName = (progress.learnerName || 'Alok Kumar').trim() || 'Alok Kumar';
  const courseStartDate = progress.enrolledDateISO
    ? formatCertificateDate(progress.enrolledDateISO)
    : 'Not Recorded';
  const courseEndDate = formatCertificateDate(todayISO);

  for (const track of CERTIFICATE_TRACKS) {
    if (existingMap.has(track.id)) continue;
    const eligibility = evaluateTrackEligibility(track, progress);
    if (!eligibility.eligible || !eligibility.examResult) continue;

    // For complete-ml-mastery, record exact comprehensive exam pct (which is >= 90)
    const scorePct = eligibility.examResult.pct;
    const year = todayISO.slice(0, 4);
    const seed = `${ownerUid || displayName.toUpperCase()}|${track.code}|${displayName.toUpperCase()}|${scorePct}|${todayISO}|${eligibility.totalRequiredUnits}`;
    const shortHash = fnv1aHash(seed).slice(0, 8);
    const certificateId = `ALS-AI-ML-${year}-${track.code}-${shortHash}`;

    const checksum = computeCertificateChecksum({
      certificateId,
      certificateType: 'official',
      trackId: track.id,
      studentName: displayName,
      completionPct: 100,
      scorePct,
      issuedDateISO: todayISO,
    });

    const certBase: Omit<IssuedCertificate, 'verificationUrl'> = {
      certificateId,
      certificateType: 'official',
      verificationStatus: 'OFFICIALLY VERIFIED',
      trackId: track.id,
      trackName: track.name,
      programTitle: track.programTitle,
      achievementDescription: track.achievementDescription,
      studentName: displayName,
      completionPct: 100,
      scorePct,
      courseStartDate,
      courseEndDate,
      issuedDateISO: todayISO,
      issuedDateFormatted: formatCertificateDate(todayISO),
      completedRequirementsCount: eligibility.totalRequiredUnits,
      checksum,
      issuerName: 'ALS AI',
      issuerFullForm: 'Artificial Learning Systems',
      platformName: 'ALOK ML LAB',
      signatoryName: 'Alok Kumar',
    };

    const fullCert: IssuedCertificate = {
      ...certBase,
      verificationUrl: buildVerificationUrl(certBase),
    };

    existingMap.set(track.id, fullCert);
    newlyIssued.push(fullCert);
  }

  if (newlyIssued.length === 0) {
    return { nextProgress: progress, newlyIssued: [] };
  }

  return {
    nextProgress: {
      ...progress,
      issuedCertificates: Array.from(existingMap.values()),
    },
    newlyIssued,
  };
}
