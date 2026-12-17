import {
  Award,
  CheckCircle2,
  Eye,
  Lock,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  ShieldOff,
  Trash2,
  UserCog,
  UserPlus,
  Users,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { ALL_ALGORITHMS } from '../data/algorithms';
import { CERTIFICATE_TRACKS } from '../data/certificateTracks';
import { DATA_SCIENCE_LESSONS, FOUNDATIONS_LESSONS } from '../data/curriculumFoundations';
import { PYTHON_LESSONS } from '../data/curriculumPython';
import { MATH_TOPICS } from '../data/mathUniversity';
import {
  adminDeleteCertificate,
  adminGrantAdminRole,
  adminResetStudentExamResult,
  adminRevokeAdminRole,
  adminSetStudentExamScore,
  adminToggleCertificateRevocation,
  adminUpdateStudentProgress,
  fetchAdminRolesForAdmin,
  fetchAllCertificatesForAdmin,
  fetchAllStudentsForAdmin,
} from '../services/certificateStore';
import {
  AdminCertificateRecord,
  AdminRoleRecord,
  AdminStudentRecord,
  AppRoute,
  CertificateTrackId,
  IssuedCertificate,
  UserProgress,
} from '../types';
import { buildOwnerDemoPreviewCertificate, computeOverallProgress } from '../utils/progressStore';

interface AdminDashboardPageProps {
  progress: UserProgress;
  isAdminVerified: boolean;
  isBootstrappedOwner: boolean;
  adminEmail: string | null;
  onPreviewCertificate: (cert: IssuedCertificate) => void;
  onOpenVerify: (certId: string) => void;
  onNavigate: (route: AppRoute) => void;
}

const GRAND_TOTAL_ITEMS =
  FOUNDATIONS_LESSONS.length + PYTHON_LESSONS.length + DATA_SCIENCE_LESSONS.length + MATH_TOPICS.length + ALL_ALGORITHMS.length;

export function AdminDashboardPage({
  progress,
  isAdminVerified,
  isBootstrappedOwner,
  adminEmail,
  onPreviewCertificate,
  onOpenVerify,
  onNavigate,
}: AdminDashboardPageProps) {
  const [activeTab, setActiveTab] = useState<'students' | 'certificates' | 'roles'>('students');
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [actionMsg, setActionMsg] = useState<string | null>(null);

  const [students, setStudents] = useState<AdminStudentRecord[]>([]);
  const [certificates, setCertificates] = useState<AdminCertificateRecord[]>([]);
  const [adminRoles, setAdminRoles] = useState<AdminRoleRecord[]>([]);

  const [studentQuery, setStudentQuery] = useState('');
  const [selectedStudentUid, setSelectedStudentUid] = useState<string | null>(null);
  const [editName, setEditName] = useState('');
  const [examScoreInputs, setExamScoreInputs] = useState<Record<string, number>>({});

  const [certFilter, setCertFilter] = useState<'all' | 'official' | 'demo' | 'revoked'>('all');
  const [certQuery, setCertQuery] = useState('');

  const [newAdminUid, setNewAdminUid] = useState('');
  const [newAdminEmail, setNewAdminEmail] = useState('');
  const [confirmResetUid, setConfirmResetUid] = useState<string | null>(null);

  const ownerOverall = computeOverallProgress(progress);

  const loadAdminData = useCallback(async () => {
    if (!isAdminVerified) return;
    setLoading(true);
    setErrorMsg(null);
    try {
      const [studentRows, certRows, roleRows] = await Promise.all([
        fetchAllStudentsForAdmin(),
        fetchAllCertificatesForAdmin(),
        fetchAdminRolesForAdmin(),
      ]);
      setStudents(studentRows);
      setCertificates(certRows);
      setAdminRoles(roleRows);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to load admin records from Firestore.');
    } finally {
      setLoading(false);
    }
  }, [isAdminVerified]);

  useEffect(() => {
    void loadAdminData();
  }, [loadAdminData]);

  const selectedStudent = useMemo(
    () => students.find((s) => s.ownerUid === selectedStudentUid) || null,
    [students, selectedStudentUid],
  );

  useEffect(() => {
    if (selectedStudent) {
      setEditName(selectedStudent.learnerName);
      const nextInputs: Record<string, number> = {};
      for (const tr of CERTIFICATE_TRACKS) {
        nextInputs[tr.id] = selectedStudent.examResults[tr.id]?.score ?? 0;
      }
      setExamScoreInputs(nextInputs);
      setConfirmResetUid(null);
    }
  }, [selectedStudent]);

  const filteredStudents = useMemo(() => {
    const q = studentQuery.trim().toLowerCase();
    if (!q) return students;
    return students.filter(
      (s) =>
        s.learnerName.toLowerCase().includes(q) ||
        (s.studentEmail || '').toLowerCase().includes(q) ||
        s.ownerUid.toLowerCase().includes(q),
    );
  }, [students, studentQuery]);

  const filteredCerts = useMemo(() => {
    const q = certQuery.trim().toLowerCase();
    return certificates.filter((c) => {
      if (certFilter === 'official' && (c.certificateType !== 'official' || c.revoked)) return false;
      if (certFilter === 'demo' && c.certificateType !== 'demo') return false;
      if (certFilter === 'revoked' && !c.revoked) return false;
      if (!q) return true;
      return (
        c.certificateId.toLowerCase().includes(q) ||
        c.studentName.toLowerCase().includes(q) ||
        c.trackName.toLowerCase().includes(q)
      );
    });
  }, [certificates, certFilter, certQuery]);

  if (!isAdminVerified) {
    return (
      <div className="max-w-3xl mx-auto px-4 sm:px-6 py-14">
        <div className="rounded-xl bg-[#121216] border border-rose-500/40 p-8 text-center space-y-4">
          <Lock className="w-8 h-8 text-rose-400 mx-auto" />
          <h1 className="font-display text-2xl font-bold text-white">Owner &amp; Admin Access Required</h1>
          <p className="text-sm text-slate-300 leading-relaxed">
            This Admin Dashboard is restricted by Firebase Authentication and server-side Firestore Security Rules (
            <span className="font-mono text-rose-300">isAdmin()</span>). Regular student accounts cannot access
            multi-student progress records, exam overrides, or certificate administration.
          </p>
          <button
            type="button"
            onClick={() => onNavigate('home')}
            className="inline-flex items-center justify-center px-5 py-2.5 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white text-xs font-bold cursor-pointer"
          >
            Return to Home
          </button>
        </div>
      </div>
    );
  }

  const handleOwnerDemoPreview = () => {
    const preview = buildOwnerDemoPreviewCertificate(progress);
    onPreviewCertificate(preview);
  };

  const handleSaveStudentName = async () => {
    if (!selectedStudent) return;
    setErrorMsg(null);
    setActionMsg(null);
    try {
      await adminUpdateStudentProgress(selectedStudent.ownerUid, {
        learnerName: editName,
        studentEmail: selectedStudent.studentEmail,
        enrolledDateISO: selectedStudent.enrolledDateISO,
        completedLessonIds: selectedStudent.completedLessonIds,
        completedMathIds: selectedStudent.completedMathIds,
        completedAlgoIds: selectedStudent.completedAlgoIds,
      });
      setActionMsg(`Updated student profile for ${editName || selectedStudent.ownerUid}.`);
      await loadAdminData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to update student profile.');
    }
  };

  const handleResetStudentProgress = async (student: AdminStudentRecord) => {
    setErrorMsg(null);
    setActionMsg(null);
    try {
      await adminUpdateStudentProgress(student.ownerUid, {
        learnerName: student.learnerName,
        studentEmail: student.studentEmail,
        enrolledDateISO: student.enrolledDateISO,
        completedLessonIds: [],
        completedMathIds: [],
        completedAlgoIds: [],
      });
      setConfirmResetUid(null);
      setActionMsg(`Reset coursework progress to 0% for ${student.learnerName}.`);
      await loadAdminData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to reset student coursework.');
    }
  };

  const handleSetExamScore = async (studentUid: string, trackId: CertificateTrackId) => {
    setErrorMsg(null);
    setActionMsg(null);
    const track = CERTIFICATE_TRACKS.find((t) => t.id === trackId);
    const total = track?.examQuestions.length || 10;
    const score = examScoreInputs[trackId] ?? 0;
    try {
      await adminSetStudentExamScore(studentUid, trackId, score, total);
      setActionMsg(`Saved exam score (${score}/${total}) for ${track?.name || trackId}.`);
      await loadAdminData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to update student exam score.');
    }
  };

  const handleResetExam = async (studentUid: string, trackId: CertificateTrackId) => {
    setErrorMsg(null);
    setActionMsg(null);
    try {
      await adminResetStudentExamResult(studentUid, trackId);
      setActionMsg(`Reset exam attempt for ${trackId}.`);
      await loadAdminData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to reset exam attempt.');
    }
  };

  const handleToggleRevoke = async (cert: AdminCertificateRecord) => {
    setErrorMsg(null);
    setActionMsg(null);
    const nextRevoked = !cert.revoked;
    try {
      await adminToggleCertificateRevocation(
        cert.certificateId,
        nextRevoked,
        nextRevoked ? 'Revoked by ALS AI Administrator' : '',
      );
      setActionMsg(
        nextRevoked
          ? `Revoked certificate ${cert.certificateId}.`
          : `Restored certificate ${cert.certificateId}.`,
      );
      await loadAdminData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to update certificate revocation status.');
    }
  };

  const handleDeleteCertificate = async (certificateId: string) => {
    setErrorMsg(null);
    setActionMsg(null);
    try {
      await adminDeleteCertificate(certificateId);
      setActionMsg(`Deleted certificate ${certificateId} from Firestore.`);
      await loadAdminData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to delete certificate.');
    }
  };

  const handleAddAdmin = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newAdminUid.trim() || !newAdminEmail.trim()) return;
    setErrorMsg(null);
    setActionMsg(null);
    try {
      await adminGrantAdminRole(newAdminUid.trim(), newAdminEmail.trim(), 'admin');
      setNewAdminUid('');
      setNewAdminEmail('');
      setActionMsg('Granted admin role in Firestore /admins.');
      await loadAdminData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Only the bootstrapped platform owner can grant admin roles.');
    }
  };

  const handleRemoveAdmin = async (uid: string) => {
    setErrorMsg(null);
    setActionMsg(null);
    try {
      await adminRevokeAdminRole(uid);
      setActionMsg(`Removed admin role for ${uid}.`);
      await loadAdminData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to revoke admin role.');
    }
  };

  const officialCount = certificates.filter((c) => c.certificateType === 'official' && !c.revoked).length;
  const demoCount = certificates.filter((c) => c.certificateType === 'demo').length;
  const avgCompletionPct =
    students.length > 0
      ? Math.round(
          students.reduce((acc, s) => {
            const done = s.completedLessonIds.length + s.completedMathIds.length + s.completedAlgoIds.length;
            return acc + Math.round((done / GRAND_TOTAL_ITEMS) * 100);
          }, 0) / students.length,
        )
      : 0;

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      {/* Header & Top Action Bar */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-white/10 pb-5">
        <div className="space-y-1">
          <div className="text-xs font-semibold uppercase tracking-wider text-[#E2C068]">
            ALS AI Platform Governance · Firestore RBAC Verified ({adminEmail || 'Owner'})
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white">
            Owner Admin Dashboard
          </h1>
          <p className="text-sm text-slate-300">
            Manage registered students, exam results, issued ALS AI certificates, and preview Demo Certificates at any
            completion percentage.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={handleOwnerDemoPreview}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] text-xs font-extrabold cursor-pointer whitespace-nowrap"
          >
            <Eye className="w-4 h-4" />
            Preview Demo Certificate ({ownerOverall.overallPct}% Owner Mode)
          </button>

          <button
            type="button"
            onClick={() => void loadAdminData()}
            disabled={loading}
            className="inline-flex items-center gap-2 px-3.5 py-2.5 rounded-lg bg-[#121216] hover:bg-white/10 border border-white/15 text-xs font-semibold text-white cursor-pointer whitespace-nowrap"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh Data
          </button>
        </div>
      </div>

      {/* Owner 0% Preview Policy Clarification */}
      <div className="rounded-xl bg-[#0B162C]/80 border border-[#C8A046]/45 p-4 sm:p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="inline-flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-amber-300">
            <ShieldAlert className="w-4 h-4" />
            Owner Sample Demo Preview Mode ({ownerOverall.overallPct}% Coursework)
          </div>
          <p className="text-xs text-slate-300 leading-relaxed">
            As the authorized platform owner, you can preview{' '}
            <strong className="text-white">SAMPLE – DEMO CERTIFICATE</strong> at <strong className="text-white">0%</strong>{' '}
            or any completion percentage without affecting regular student 60% rules or issuing an official credential.
            Status remains permanently <span className="font-mono text-amber-300">DEMO – NOT OFFICIALLY VERIFIED</span>.
          </p>
        </div>
        <button
          type="button"
          onClick={handleOwnerDemoPreview}
          className="px-4 py-2 rounded-lg border border-[#C8A046]/60 bg-[#0A162E] hover:bg-[#13284F] text-[#E2C068] text-xs font-bold cursor-pointer whitespace-nowrap shrink-0"
        >
          Open 0% Owner Preview
        </button>
      </div>

      {errorMsg && (
        <div className="p-3.5 rounded-lg bg-rose-950/50 border border-rose-500/40 text-xs text-rose-200">
          {errorMsg}
        </div>
      )}
      {actionMsg && (
        <div className="p-3.5 rounded-lg bg-emerald-950/45 border border-emerald-500/40 text-xs text-emerald-200">
          {actionMsg}
        </div>
      )}

      {/* KPI Metrics Row */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="p-5 rounded-xl bg-[#121216] border border-white/10 space-y-1">
          <div className="text-xs text-slate-400">Registered Students</div>
          <div className="text-3xl font-mono font-bold text-white tabular-nums">{students.length}</div>
          <div className="text-xs text-slate-400">Firestore profiles</div>
        </div>
        <div className="p-5 rounded-xl bg-[#121216] border border-white/10 space-y-1">
          <div className="text-xs text-slate-400">Avg. Course Completion</div>
          <div className="text-3xl font-mono font-bold text-sky-400 tabular-nums">{avgCompletionPct}%</div>
          <div className="text-xs text-slate-400">Across {GRAND_TOTAL_ITEMS} units</div>
        </div>
        <div className="p-5 rounded-xl bg-[#121216] border border-white/10 space-y-1">
          <div className="text-xs text-slate-400">Official Verified Certs</div>
          <div className="text-3xl font-mono font-bold text-emerald-400 tabular-nums">{officialCount}</div>
          <div className="text-xs text-slate-400">100% + &gt;= 90% exam</div>
        </div>
        <div className="p-5 rounded-xl bg-[#121216] border border-white/10 space-y-1">
          <div className="text-xs text-slate-400">Demo Certificates</div>
          <div className="text-3xl font-mono font-bold text-amber-300 tabular-nums">{demoCount}</div>
          <div className="text-xs text-slate-400">60% milestone previews</div>
        </div>
      </div>

      {/* Section Tabs */}
      <div className="flex flex-wrap items-center gap-1 p-1 bg-[#121216] border border-white/10 rounded-lg w-fit">
        {(
          [
            ['students', `Students & Progress (${students.length})`, Users],
            ['certificates', `Certificates Registry (${certificates.length})`, Award],
            ['roles', `Admin Roles (${adminRoles.length + 1})`, UserCog],
          ] as const
        ).map(([tabId, label, Icon]) => (
          <button
            key={tabId}
            type="button"
            onClick={() => setActiveTab(tabId)}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap ${
              activeTab === tabId ? 'bg-[#F2542D] text-white' : 'text-slate-300 hover:text-white hover:bg-white/5'
            }`}
          >
            <Icon className="w-3.5 h-3.5" />
            {label}
          </button>
        ))}
      </div>

      {/* TAB 1: STUDENTS & PROGRESS MANAGEMENT */}
      {activeTab === 'students' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-7 rounded-xl bg-[#121216] border border-white/10 overflow-hidden">
            <div className="p-4 border-b border-white/10 flex flex-wrap items-center justify-between gap-3">
              <div className="font-display text-base font-bold text-white">Student Directory</div>
              <div className="relative w-full sm:w-64">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                <input
                  type="text"
                  value={studentQuery}
                  onChange={(e) => setStudentQuery(e.target.value)}
                  placeholder="Filter by name, email, UID..."
                  className="w-full bg-[#08080A] border border-white/15 rounded-lg pl-8 pr-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-[#F2542D]"
                />
              </div>
            </div>

            {loading ? (
              <div className="p-6 text-xs text-slate-400">Loading student records from Firestore...</div>
            ) : filteredStudents.length === 0 ? (
              <div className="p-8 text-center text-xs text-slate-400">
                No registered student documents matched your query yet.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#08080A] text-slate-400 border-b border-white/10">
                    <tr>
                      <th className="py-2.5 px-4 font-semibold">Student</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Coursework</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Exams &gt;=90%</th>
                      <th className="py-2.5 px-4 font-semibold text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/10">
                    {filteredStudents.map((s) => {
                      const done =
                        s.completedLessonIds.length + s.completedMathIds.length + s.completedAlgoIds.length;
                      const pct = Math.round((done / GRAND_TOTAL_ITEMS) * 100);
                      const passedExams = Object.values(s.examResults).filter((r) => r.passed).length;
                      const selected = selectedStudentUid === s.ownerUid;

                      return (
                        <tr
                          key={s.ownerUid}
                          className={`hover:bg-white/5 transition-colors ${selected ? 'bg-[#F2542D]/10' : ''}`}
                        >
                          <td className="py-2.5 px-4">
                            <div className="font-semibold text-white truncate max-w-[190px]">{s.learnerName}</div>
                            <div className="text-[11px] text-slate-400 font-mono truncate max-w-[210px]">
                              {s.studentEmail || s.ownerUid}
                            </div>
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-200">
                            {pct}% ({done}/{GRAND_TOTAL_ITEMS})
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-emerald-300">
                            {passedExams} / 8
                          </td>
                          <td className="py-2.5 px-4 text-right">
                            <button
                              type="button"
                              onClick={() => setSelectedStudentUid(s.ownerUid)}
                              className="px-3 py-1 rounded-md bg-white/10 hover:bg-[#F2542D] text-white font-semibold cursor-pointer whitespace-nowrap"
                            >
                              {selected ? 'Inspecting' : 'Manage'}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Selected Student Management Panel */}
          <div className="lg:col-span-5 rounded-xl bg-[#121216] border border-white/10 p-5 space-y-5">
            {selectedStudent ? (
              <>
                <div className="space-y-1 border-b border-white/10 pb-3">
                  <div className="text-[11px] font-mono text-slate-400 break-all">UID: {selectedStudent.ownerUid}</div>
                  <h2 className="font-display text-lg font-bold text-white">{selectedStudent.learnerName}</h2>
                  <div className="text-xs text-slate-300">
                    {selectedStudent.studentEmail || 'Email not yet recorded'} · Enrolled:{' '}
                    {selectedStudent.enrolledDateISO || 'Not Recorded'}
                  </div>
                </div>

                {/* Edit Display Name */}
                <div className="space-y-2">
                  <label className="block text-xs font-semibold text-slate-300">Update Printed Student Name</label>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={editName}
                      onChange={(e) => setEditName(e.target.value)}
                      className="flex-1 bg-[#08080A] border border-white/15 rounded-lg px-3 py-1.5 text-xs text-white focus:outline-none focus:border-[#F2542D]"
                    />
                    <button
                      type="button"
                      onClick={handleSaveStudentName}
                      className="px-3.5 py-1.5 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] text-xs font-bold cursor-pointer whitespace-nowrap"
                    >
                      Save Name
                    </button>
                  </div>
                </div>

                {/* Completion Summary & Reset Progress */}
                <div className="p-3.5 rounded-lg bg-[#08080A] border border-white/10 space-y-2 text-xs">
                  <div className="flex justify-between font-mono tabular-nums">
                    <span className="text-slate-400">Lessons Completed:</span>
                    <span className="text-white">{selectedStudent.completedLessonIds.length} / 47</span>
                  </div>
                  <div className="flex justify-between font-mono tabular-nums">
                    <span className="text-slate-400">Math Topics Completed:</span>
                    <span className="text-white">{selectedStudent.completedMathIds.length} / 14</span>
                  </div>
                  <div className="flex justify-between font-mono tabular-nums">
                    <span className="text-slate-400">Algorithms Completed:</span>
                    <span className="text-white">{selectedStudent.completedAlgoIds.length} / 45</span>
                  </div>

                  <div className="pt-2 border-t border-white/10">
                    {confirmResetUid === selectedStudent.ownerUid ? (
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-rose-300 font-semibold">Reset coursework to 0%?</span>
                        <div className="flex gap-2">
                          <button
                            type="button"
                            onClick={() => handleResetStudentProgress(selectedStudent)}
                            className="px-2.5 py-1 rounded bg-rose-600 text-white font-bold cursor-pointer"
                          >
                            Confirm Reset
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmResetUid(null)}
                            className="px-2.5 py-1 rounded border border-white/15 text-slate-300 cursor-pointer"
                          >
                            Cancel
                          </button>
                        </div>
                      </div>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setConfirmResetUid(selectedStudent.ownerUid)}
                        className="text-rose-300 hover:text-rose-200 underline underline-offset-4 cursor-pointer"
                      >
                        Reset Student Coursework to 0%
                      </button>
                    )}
                  </div>
                </div>

                {/* Exam Results Management */}
                <div className="space-y-2.5">
                  <div className="text-xs font-bold uppercase tracking-wider text-slate-300">
                    Exam Results Moderation (8 Tracks)
                  </div>
                  <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
                    {CERTIFICATE_TRACKS.map((tr) => {
                      const ex = selectedStudent.examResults[tr.id];
                      const maxQ = tr.examQuestions.length;
                      return (
                        <div
                          key={tr.id}
                          className="p-2.5 rounded-lg bg-[#08080A] border border-white/10 flex flex-wrap items-center justify-between gap-2 text-xs"
                        >
                          <div className="min-w-0">
                            <div className="font-semibold text-white truncate max-w-[180px]">{tr.name}</div>
                            <div className="font-mono text-[11px] tabular-nums text-slate-400">
                              {ex ? `${ex.score}/${ex.total} (${ex.pct}%) · ${ex.passed ? 'PASS' : 'FAIL'}` : 'Not attempted'}
                            </div>
                          </div>
                          <div className="flex items-center gap-1.5 shrink-0">
                            <input
                              type="number"
                              min={0}
                              max={maxQ}
                              value={examScoreInputs[tr.id] ?? 0}
                              onChange={(e) =>
                                setExamScoreInputs((prev) => ({
                                  ...prev,
                                  [tr.id]: Number(e.target.value),
                                }))
                              }
                              aria-label={`${tr.name} score`}
                              className="w-12 bg-[#121216] border border-white/15 rounded px-1.5 py-1 text-center font-mono text-white"
                            />
                            <button
                              type="button"
                              onClick={() => handleSetExamScore(selectedStudent.ownerUid, tr.id)}
                              className="px-2 py-1 rounded bg-white/10 hover:bg-white/20 text-white font-semibold cursor-pointer"
                            >
                              Set
                            </button>
                            {ex && (
                              <button
                                type="button"
                                onClick={() => handleResetExam(selectedStudent.ownerUid, tr.id)}
                                title="Reset exam record"
                                className="p-1 rounded text-rose-300 hover:bg-rose-950/50 cursor-pointer"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </>
            ) : (
              <div className="py-12 text-center text-xs text-slate-400 space-y-2">
                <Users className="w-6 h-6 text-slate-500 mx-auto" />
                <div>Select any student from the directory to inspect progress, adjust names, or moderate exams.</div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 2: ISSUED CERTIFICATES REGISTRY */}
      {activeTab === 'certificates' && (
        <div className="rounded-xl bg-[#121216] border border-white/10 overflow-hidden">
          <div className="p-4 border-b border-white/10 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-1 p-1 bg-[#08080A] rounded-lg">
              {(
                [
                  ['all', 'All'],
                  ['official', 'Official Verified'],
                  ['demo', 'Demo 60%'],
                  ['revoked', 'Revoked'],
                ] as const
              ).map(([f, lbl]) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setCertFilter(f)}
                  className={`px-3 py-1 rounded text-xs font-semibold cursor-pointer ${
                    certFilter === f ? 'bg-white text-[#08080A]' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>

            <div className="relative w-full sm:w-72">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={certQuery}
                onChange={(e) => setCertQuery(e.target.value)}
                placeholder="Search ID, student name, track..."
                className="w-full bg-[#08080A] border border-white/15 rounded-lg pl-8 pr-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-[#F2542D]"
              />
            </div>
          </div>

          {filteredCerts.length === 0 ? (
            <div className="p-8 text-center text-xs text-slate-400">No certificates match the current filter.</div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#08080A] text-slate-400 border-b border-white/10">
                  <tr>
                    <th className="py-2.5 px-4 font-semibold">ALS Certificate ID</th>
                    <th className="py-2.5 px-3 font-semibold">Student</th>
                    <th className="py-2.5 px-3 font-semibold">Track / Type</th>
                    <th className="py-2.5 px-3 font-semibold text-right">Completion / Exam</th>
                    <th className="py-2.5 px-3 font-semibold">Status</th>
                    <th className="py-2.5 px-4 font-semibold text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/10">
                  {filteredCerts.map((c) => (
                    <tr key={c.certificateId} className="hover:bg-white/5">
                      <td className="py-2.5 px-4 font-mono text-white">{c.certificateId}</td>
                      <td className="py-2.5 px-3 text-slate-200">{c.studentName}</td>
                      <td className="py-2.5 px-3 text-slate-300">
                        {c.trackName} ({c.certificateType.toUpperCase()})
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-200">
                        {c.completionPct}% {c.certificateType === 'official' ? `· ${c.scorePct}%` : ''}
                      </td>
                      <td className="py-2.5 px-3">
                        {c.revoked ? (
                          <span className="text-rose-300 font-semibold">REVOKED</span>
                        ) : c.certificateType === 'official' ? (
                          <span className="text-emerald-300 font-semibold">OFFICIALLY VERIFIED</span>
                        ) : (
                          <span className="text-amber-300 font-semibold">DEMO – NOT VERIFIED</span>
                        )}
                      </td>
                      <td className="py-2.5 px-4 text-right space-x-2 whitespace-nowrap">
                        <button
                          type="button"
                          onClick={() => onOpenVerify(c.certificateId)}
                          className="text-sky-300 hover:text-sky-200 underline underline-offset-4 cursor-pointer"
                        >
                          Verify
                        </button>
                        <button
                          type="button"
                          onClick={() => handleToggleRevoke(c)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-white/10 hover:bg-amber-500/25 text-amber-200 cursor-pointer"
                        >
                          <ShieldOff className="w-3 h-3" />
                          {c.revoked ? 'Restore' : 'Revoke'}
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteCertificate(c.certificateId)}
                          aria-label={`Delete ${c.certificateId}`}
                          className="p-1 rounded text-rose-300 hover:bg-rose-950/60 cursor-pointer align-middle"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* TAB 3: ADMIN ROLE ACCESS */}
      {activeTab === 'roles' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-7 rounded-xl bg-[#121216] border border-white/10 p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="font-display text-base font-bold text-white">Authorized Platform Administrators</h2>
              <span className="text-xs text-emerald-300 inline-flex items-center gap-1">
                <ShieldCheck className="w-4 h-4" />
                Firestore Rules Enforced
              </span>
            </div>

            <div className="p-3.5 rounded-lg bg-[#08080A] border border-[#C8A046]/45 flex items-center justify-between gap-3 text-xs">
              <div>
                <div className="font-bold text-white">alokkumar954677@gmail.com</div>
                <div className="text-slate-400">Bootstrapped Platform Owner · Permanent Rule Privilege</div>
              </div>
              <span className="inline-flex items-center gap-1 text-[#E2C068] font-semibold">
                <CheckCircle2 className="w-4 h-4" />
                Owner
              </span>
            </div>

            <div className="space-y-2">
              {adminRoles.map((r) => (
                <div
                  key={r.uid}
                  className="p-3.5 rounded-lg bg-[#08080A] border border-white/10 flex items-center justify-between gap-3 text-xs"
                >
                  <div>
                    <div className="font-semibold text-white">{r.email}</div>
                    <div className="font-mono text-[11px] text-slate-400">
                      UID: {r.uid} · Role: {r.role}
                    </div>
                  </div>
                  {isBootstrappedOwner && (
                    <button
                      type="button"
                      onClick={() => handleRemoveAdmin(r.uid)}
                      className="px-2.5 py-1 rounded bg-rose-950/60 hover:bg-rose-900 text-rose-200 font-semibold cursor-pointer"
                    >
                      Revoke
                    </button>
                  )}
                </div>
              ))}
              {adminRoles.length === 0 && (
                <p className="text-xs text-slate-400">No additional delegated admins have been granted access.</p>
              )}
            </div>
          </div>

          <form
            onSubmit={handleAddAdmin}
            className="lg:col-span-5 rounded-xl bg-[#121216] border border-white/10 p-5 space-y-4"
          >
            <div className="flex items-center gap-2 text-sm font-bold text-white">
              <UserPlus className="w-4 h-4 text-[#E2C068]" />
              Grant Delegated Admin Role
            </div>
            <p className="text-xs text-slate-400">
              Only the bootstrapped owner account can write to <span className="font-mono">/admins/&#123;uid&#125;</span>{' '}
              in Firestore.
            </p>
            <div className="space-y-3 text-xs">
              <div>
                <label className="block text-slate-300 font-semibold mb-1">Firebase User UID</label>
                <input
                  type="text"
                  required
                  value={newAdminUid}
                  onChange={(e) => setNewAdminUid(e.target.value)}
                  placeholder="Paste target user Firebase UID"
                  className="w-full bg-[#08080A] border border-white/15 rounded-lg px-3 py-2 text-white font-mono focus:outline-none focus:border-[#F2542D]"
                />
              </div>
              <div>
                <label className="block text-slate-300 font-semibold mb-1">Verified Google Email</label>
                <input
                  type="email"
                  required
                  value={newAdminEmail}
                  onChange={(e) => setNewAdminEmail(e.target.value)}
                  placeholder="assistant@example.com"
                  className="w-full bg-[#08080A] border border-white/15 rounded-lg px-3 py-2 text-white focus:outline-none focus:border-[#F2542D]"
                />
              </div>
              <button
                type="submit"
                disabled={!isBootstrappedOwner}
                className="w-full py-2.5 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] disabled:opacity-50 text-[#0A162E] font-bold cursor-pointer"
              >
                Grant Admin Access
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
