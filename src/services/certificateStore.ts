import {
  collection,
  deleteDoc,
  doc,
  getDoc,
  getDocs,
  limit,
  query,
  serverTimestamp,
  setDoc,
  updateDoc,
  where,
} from 'firebase/firestore';
import { auth, db, handleFirestoreError, OperationType, withFirestoreRetry } from '../firebase';
import {
  AdminCertificateRecord,
  AdminRoleRecord,
  AdminStudentRecord,
  CertificateExamResult,
  CertificateTrackId,
  IssuedCertificate,
  UserProgress,
} from '../types';
import { buildVerificationUrl } from '../utils/progressStore';

interface FirestoreCertificateDoc {
  certificateId: string;
  ownerUid: string;
  certificateType: 'demo' | 'official';
  verificationStatus: 'DEMO – NOT OFFICIALLY VERIFIED' | 'OFFICIALLY VERIFIED';
  trackId: IssuedCertificate['trackId'];
  trackName: string;
  programTitle: string;
  achievementDescription: string;
  studentName: string;
  completionPct: number;
  scorePct: number;
  courseStartDate: string;
  courseEndDate: string;
  issuedDateFormatted: string;
  issuedDateISO: string;
  completedRequirementsCount: number;
  checksum: string;
  issuerName: 'ALS AI';
  issuerFullForm: 'Artificial Learning Systems';
  platformName: 'ALOK ML LAB';
  signatoryName: 'Alok Kumar';
  revoked?: boolean;
  revokedReason?: string;
}

function docToIssuedCertificate(d: FirestoreCertificateDoc): IssuedCertificate {
  const base: Omit<IssuedCertificate, 'verificationUrl'> = {
    certificateId: d.certificateId,
    certificateType: d.certificateType,
    verificationStatus: d.verificationStatus,
    trackId: d.trackId,
    trackName: d.trackName,
    programTitle: d.programTitle,
    achievementDescription: d.achievementDescription,
    studentName: d.studentName,
    completionPct: d.completionPct,
    scorePct: d.scorePct,
    courseStartDate: d.courseStartDate,
    courseEndDate: d.courseEndDate,
    issuedDateISO: d.issuedDateISO,
    issuedDateFormatted: d.issuedDateFormatted,
    completedRequirementsCount: d.completedRequirementsCount,
    checksum: d.checksum,
    issuerName: d.issuerName,
    issuerFullForm: d.issuerFullForm,
    platformName: d.platformName,
    signatoryName: d.signatoryName,
    revoked: Boolean(d.revoked),
    revokedReason: d.revokedReason,
  };
  return {
    ...base,
    verificationUrl: buildVerificationUrl(base),
  };
}

/**
 * Verifies Admin / Owner privilege directly against Firestore Security Rules (`isAdmin()`).
 * Never relies on client email alone: Firestore server rules must allow admin reads.
 */
export async function verifyAdminAccessInFirestore(): Promise<{
  isAdmin: boolean;
  isBootstrappedOwner: boolean;
}> {
  const user = auth.currentUser;
  if (!user || !user.emailVerified) {
    return { isAdmin: false, isBootstrappedOwner: false };
  }

  try {
    // 1. Probe admin-only list rule on /learnerProgress (rejected with permission-denied for non-admins)
    await withFirestoreRetry(() => getDocs(query(collection(db, 'learnerProgress'), limit(1))), 2);
    // 2. Check whether this account is bootstrapped owner vs delegated /admins/{uid}
    const adminSnap = await withFirestoreRetry(() => getDoc(doc(db, 'admins', user.uid)), 2);
    const roleData = adminSnap.exists() ? (adminSnap.data() as Partial<AdminRoleRecord>) : null;

    // Also attempt checking owner-gated /admins probe if not marked owner
    const isOwner = roleData?.role === 'owner' || user.email === 'alokkumar954677@gmail.com';
    return {
      isAdmin: true,
      isBootstrappedOwner: isOwner,
    };
  } catch {
    // Expected permission-denied for regular student accounts or unreachable backend
    return { isAdmin: false, isBootstrappedOwner: false };
  }
}

export async function saveCertificateToFirestore(
  cert: IssuedCertificate,
): Promise<{ saved: boolean; certificateId: string }> {
  const user = auth.currentUser;
  if (!user || !user.emailVerified) {
    return { saved: false, certificateId: cert.certificateId };
  }

  const path = `certificates/${cert.certificateId}`;
  try {
    const docRef = doc(db, 'certificates', cert.certificateId);
    const existingSnap = await withFirestoreRetry(() => getDoc(docRef));
    if (existingSnap.exists()) {
      const existingData = existingSnap.data() as Partial<FirestoreCertificateDoc>;
      return {
        saved: existingData?.ownerUid === user.uid,
        certificateId: cert.certificateId,
      };
    }

    const payload: FirestoreCertificateDoc & { createdAt: ReturnType<typeof serverTimestamp> } = {
      certificateId: cert.certificateId,
      ownerUid: user.uid,
      certificateType: cert.certificateType,
      verificationStatus: cert.verificationStatus,
      trackId: cert.trackId,
      trackName: cert.trackName.slice(0, 120),
      programTitle: cert.programTitle.slice(0, 140),
      achievementDescription: cert.achievementDescription.slice(0, 600),
      studentName: cert.studentName.slice(0, 100),
      completionPct: cert.completionPct,
      scorePct: cert.scorePct,
      courseStartDate: cert.courseStartDate.slice(0, 40),
      courseEndDate: cert.courseEndDate.slice(0, 40),
      issuedDateFormatted: cert.issuedDateFormatted.slice(0, 40),
      issuedDateISO: cert.issuedDateISO,
      completedRequirementsCount: Math.min(106, Math.max(0, cert.completedRequirementsCount)),
      checksum: cert.checksum,
      issuerName: 'ALS AI',
      issuerFullForm: 'Artificial Learning Systems',
      platformName: 'ALOK ML LAB',
      signatoryName: 'Alok Kumar',
      createdAt: serverTimestamp(),
    };

    await withFirestoreRetry(() => setDoc(docRef, payload));
    return { saved: true, certificateId: cert.certificateId };
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, path);
  }
}

export async function lookupCertificateInFirestore(
  certificateId: string,
): Promise<IssuedCertificate | null> {
  const trimmed = certificateId.trim();
  if (!trimmed || !/^[a-zA-Z0-9_-]{3,128}$/.test(trimmed)) {
    return null;
  }

  const path = `certificates/${trimmed}`;
  try {
    const snap = await withFirestoreRetry(() => getDoc(doc(db, 'certificates', trimmed)));
    if (!snap.exists()) return null;
    const data = snap.data() as FirestoreCertificateDoc;
    return docToIssuedCertificate(data);
  } catch (error) {
    handleFirestoreError(error, OperationType.GET, path);
  }
}

export async function fetchUserCertificatesFromFirestore(uid: string): Promise<IssuedCertificate[]> {
  if (!uid) return [];
  const path = 'certificates';
  try {
    const q = query(collection(db, path), where('ownerUid', '==', uid), limit(25));
    const snap = await withFirestoreRetry(() => getDocs(q));
    return snap.docs.map((docItem) => docToIssuedCertificate(docItem.data() as FirestoreCertificateDoc));
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}

export async function syncProgressToFirestore(progress: UserProgress): Promise<void> {
  const user = auth.currentUser;
  if (!user || !user.emailVerified) return;

  const docPath = `learnerProgress/${user.uid}`;
  const uniqueLessons = Array.from(new Set(progress.completedLessonIds)).slice(0, 47);
  const uniqueMath = Array.from(new Set(progress.completedMathIds)).slice(0, 14);
  const uniqueAlgo = Array.from(new Set(progress.completedAlgoIds)).slice(0, 45);

  try {
    const ref = doc(db, 'learnerProgress', user.uid);
    const existingSnap = await withFirestoreRetry(() => getDoc(ref));
    const existingData = existingSnap.exists()
      ? (existingSnap.data() as {
          enrolledDateISO?: string;
          completedLessonIds?: string[];
          completedMathIds?: string[];
          completedAlgoIds?: string[];
        })
      : null;

    // Preserve monotonic union & immutable enrollment date to stay aligned with security rules
    const mergedLessons = Array.from(
      new Set([...(existingData?.completedLessonIds || []), ...uniqueLessons]),
    ).slice(0, 47);
    const mergedMath = Array.from(
      new Set([...(existingData?.completedMathIds || []), ...uniqueMath]),
    ).slice(0, 14);
    const mergedAlgos = Array.from(
      new Set([...(existingData?.completedAlgoIds || []), ...uniqueAlgo]),
    ).slice(0, 45);
    const enrolledISO =
      existingData && typeof existingData.enrolledDateISO === 'string'
        ? existingData.enrolledDateISO
        : (progress.enrolledDateISO || '').slice(0, 10);

    const basePayload: Record<string, unknown> = {
      ownerUid: user.uid,
      learnerName: (progress.learnerName || user.displayName || 'Alok Kumar').slice(0, 100),
      enrolledDateISO: enrolledISO,
      completedLessonIds: mergedLessons,
      completedMathIds: mergedMath,
      completedAlgoIds: mergedAlgos,
      updatedAt: serverTimestamp(),
    };
    if (user.email) {
      basePayload.studentEmail = user.email.slice(0, 120);
    }

    await withFirestoreRetry(() => setDoc(ref, basePayload, { merge: true }));

    const examEntries = Object.entries(progress.certificateExamResults);
    for (const [trackId, result] of examEntries) {
      if (!/^[a-zA-Z0-9_-]{2,64}$/.test(trackId)) continue;
      if (!result || result.total < 1 || result.score < 0 || result.score > result.total) continue;
      const computedPct = Math.round((result.score / result.total) * 100);
      const examPath = `learnerProgress/${user.uid}/examResults/${trackId}`;
      try {
        const examRef = doc(db, 'learnerProgress', user.uid, 'examResults', trackId);
        const existingExam = await withFirestoreRetry(() => getDoc(examRef));
        if (existingExam.exists()) {
          const prev = existingExam.data() as { passed?: boolean };
          // Students cannot overwrite an already-passed (>=90%) exam record in Firestore
          if (prev?.passed) {
            continue;
          }
        }
        await withFirestoreRetry(() =>
          setDoc(examRef, {
            ownerUid: user.uid,
            trackId,
            score: result.score,
            total: result.total,
            pct: computedPct,
            passed: computedPct >= 90,
            updatedAt: serverTimestamp(),
          }),
        );
      } catch (err) {
        handleFirestoreError(err, OperationType.WRITE, examPath);
      }
    }

    if (progress.issuedDemoCertificate && !progress.issuedDemoCertificate.certificateId.endsWith('-DEMO-OWNER')) {
      await saveCertificateToFirestore(progress.issuedDemoCertificate);
    }
    for (const cert of progress.issuedCertificates) {
      await saveCertificateToFirestore(cert);
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, docPath);
  }
}

export async function loadCloudProgressForUser(uid: string): Promise<{
  completedLessonIds: string[];
  completedMathIds: string[];
  completedAlgoIds: string[];
  learnerName?: string;
  enrolledDateISO?: string;
  examResults: Record<string, CertificateExamResult>;
  certificates: IssuedCertificate[];
} | null> {
  if (!uid) return null;
  const docPath = `learnerProgress/${uid}`;
  try {
    const snap = await withFirestoreRetry(() => getDoc(doc(db, 'learnerProgress', uid)));
    const examSnap = await withFirestoreRetry(() =>
      getDocs(
        query(collection(db, 'learnerProgress', uid, 'examResults'), where('ownerUid', '==', uid), limit(20)),
      ),
    );
    const certificates = await fetchUserCertificatesFromFirestore(uid);

    const examResults: Record<string, CertificateExamResult> = {};
    examSnap.forEach((docItem) => {
      const d = docItem.data() as {
        trackId: string;
        score: number;
        total: number;
        pct: number;
        passed: boolean;
      };
      examResults[d.trackId] = {
        score: d.score,
        total: d.total,
        pct: d.pct,
        passed: d.passed,
        timestamp: new Date().toISOString(),
      };
    });

    if (!snap.exists() && certificates.length === 0 && Object.keys(examResults).length === 0) {
      return null;
    }

    const data = snap.exists()
      ? (snap.data() as {
          learnerName?: string;
          enrolledDateISO?: string;
          completedLessonIds?: string[];
          completedMathIds?: string[];
          completedAlgoIds?: string[];
        })
      : {};

    return {
      learnerName: data.learnerName,
      enrolledDateISO: data.enrolledDateISO,
      completedLessonIds: Array.isArray(data.completedLessonIds) ? data.completedLessonIds : [],
      completedMathIds: Array.isArray(data.completedMathIds) ? data.completedMathIds : [],
      completedAlgoIds: Array.isArray(data.completedAlgoIds) ? data.completedAlgoIds : [],
      examResults,
      certificates,
    };
  } catch (error) {
    handleFirestoreError(error, OperationType.GET, docPath);
  }
}

// ============================================================================
// Admin Dashboard Operations (Strictly enforced server-side by firestore.rules)
// ============================================================================

export async function fetchAllStudentsForAdmin(): Promise<AdminStudentRecord[]> {
  const path = 'learnerProgress';
  try {
    const snap = await withFirestoreRetry(() => getDocs(query(collection(db, path), limit(100))));
    const students: AdminStudentRecord[] = [];

    for (const studentDoc of snap.docs) {
      const d = studentDoc.data() as {
        ownerUid?: string;
        learnerName?: string;
        studentEmail?: string;
        enrolledDateISO?: string;
        completedLessonIds?: string[];
        completedMathIds?: string[];
        completedAlgoIds?: string[];
        updatedAt?: { toDate?: () => Date };
      };
      const uid = d.ownerUid || studentDoc.id;

      const examResults: Record<string, CertificateExamResult> = {};
      try {
        const examSnap = await withFirestoreRetry(() =>
          getDocs(query(collection(db, 'learnerProgress', uid, 'examResults'), limit(12))),
        );
        examSnap.forEach((ed) => {
          const r = ed.data() as { trackId: string; score: number; total: number; pct: number; passed: boolean };
          examResults[r.trackId] = {
            score: r.score,
            total: r.total,
            pct: r.pct,
            passed: r.passed,
            timestamp: new Date().toISOString(),
          };
        });
      } catch (subErr) {
        handleFirestoreError(subErr, OperationType.LIST, `learnerProgress/${uid}/examResults`);
      }

      students.push({
        ownerUid: uid,
        learnerName: d.learnerName || 'Unnamed Student',
        studentEmail: d.studentEmail,
        enrolledDateISO: d.enrolledDateISO || '',
        completedLessonIds: Array.isArray(d.completedLessonIds) ? d.completedLessonIds : [],
        completedMathIds: Array.isArray(d.completedMathIds) ? d.completedMathIds : [],
        completedAlgoIds: Array.isArray(d.completedAlgoIds) ? d.completedAlgoIds : [],
        examResults,
        updatedAtISO: d.updatedAt?.toDate ? d.updatedAt.toDate().toISOString().slice(0, 10) : undefined,
      });
    }

    return students;
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}

export async function fetchAllCertificatesForAdmin(): Promise<AdminCertificateRecord[]> {
  const path = 'certificates';
  try {
    const snap = await withFirestoreRetry(() => getDocs(query(collection(db, path), limit(100))));
    return snap.docs.map((docItem) => {
      const raw = docItem.data() as FirestoreCertificateDoc;
      return {
        ...docToIssuedCertificate(raw),
        ownerUid: raw.ownerUid,
      };
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}

export async function fetchAdminRolesForAdmin(): Promise<AdminRoleRecord[]> {
  const path = 'admins';
  try {
    const snap = await withFirestoreRetry(() => getDocs(query(collection(db, path), limit(50))));
    return snap.docs.map((docItem) => docItem.data() as AdminRoleRecord);
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}

export async function adminUpdateStudentProgress(
  studentUid: string,
  patch: {
    learnerName: string;
    studentEmail?: string;
    enrolledDateISO: string;
    completedLessonIds: string[];
    completedMathIds: string[];
    completedAlgoIds: string[];
  },
): Promise<void> {
  const path = `learnerProgress/${studentUid}`;
  try {
    const payload: Record<string, unknown> = {
      ownerUid: studentUid,
      learnerName: patch.learnerName.trim().slice(0, 100) || 'Student',
      enrolledDateISO: patch.enrolledDateISO.slice(0, 10),
      completedLessonIds: Array.from(new Set(patch.completedLessonIds)).slice(0, 47),
      completedMathIds: Array.from(new Set(patch.completedMathIds)).slice(0, 14),
      completedAlgoIds: Array.from(new Set(patch.completedAlgoIds)).slice(0, 45),
      updatedAt: serverTimestamp(),
    };
    if (patch.studentEmail) {
      payload.studentEmail = patch.studentEmail.trim().slice(0, 120);
    }
    await withFirestoreRetry(() => setDoc(doc(db, 'learnerProgress', studentUid), payload));
  } catch (error) {
    handleFirestoreError(error, OperationType.UPDATE, path);
  }
}

export async function adminSetStudentExamScore(
  studentUid: string,
  trackId: CertificateTrackId,
  score: number,
  total: number,
): Promise<void> {
  const safeTotal = Math.min(100, Math.max(1, Math.round(total)));
  const safeScore = Math.min(safeTotal, Math.max(0, Math.round(score)));
  const pct = Math.round((safeScore / safeTotal) * 100);
  const path = `learnerProgress/${studentUid}/examResults/${trackId}`;
  try {
    await withFirestoreRetry(() =>
      setDoc(doc(db, 'learnerProgress', studentUid, 'examResults', trackId), {
        ownerUid: studentUid,
        trackId,
        score: safeScore,
        total: safeTotal,
        pct,
        passed: pct >= 90,
        updatedAt: serverTimestamp(),
      }),
    );
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, path);
  }
}

export async function adminResetStudentExamResult(
  studentUid: string,
  trackId: CertificateTrackId,
): Promise<void> {
  const path = `learnerProgress/${studentUid}/examResults/${trackId}`;
  try {
    await withFirestoreRetry(() => deleteDoc(doc(db, 'learnerProgress', studentUid, 'examResults', trackId)));
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, path);
  }
}

export async function adminToggleCertificateRevocation(
  certificateId: string,
  revoked: boolean,
  revokedReason = '',
): Promise<void> {
  const path = `certificates/${certificateId}`;
  try {
    await withFirestoreRetry(() =>
      updateDoc(doc(db, 'certificates', certificateId), {
        revoked,
        revokedReason: revokedReason.trim().slice(0, 200),
        revokedAt: serverTimestamp(),
      }),
    );
  } catch (error) {
    handleFirestoreError(error, OperationType.UPDATE, path);
  }
}

export async function adminDeleteCertificate(certificateId: string): Promise<void> {
  const path = `certificates/${certificateId}`;
  try {
    await withFirestoreRetry(() => deleteDoc(doc(db, 'certificates', certificateId)));
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, path);
  }
}

export async function adminGrantAdminRole(
  targetUid: string,
  targetEmail: string,
  role: 'admin' | 'owner' = 'admin',
): Promise<void> {
  const user = auth.currentUser;
  if (!user) return;
  const path = `admins/${targetUid}`;
  try {
    await withFirestoreRetry(() =>
      setDoc(doc(db, 'admins', targetUid), {
        uid: targetUid.trim(),
        email: targetEmail.trim().slice(0, 120),
        role,
        grantedBy: user.uid,
        createdAt: serverTimestamp(),
      }),
    );
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, path);
  }
}

export async function adminRevokeAdminRole(targetUid: string): Promise<void> {
  const path = `admins/${targetUid}`;
  try {
    await withFirestoreRetry(() => deleteDoc(doc(db, 'admins', targetUid)));
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, path);
  }
}
