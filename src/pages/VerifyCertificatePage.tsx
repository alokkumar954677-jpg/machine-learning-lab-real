import { Award, CheckCircle2, Download, Printer, RefreshCw, Search, ShieldAlert, ShieldCheck } from 'lucide-react';
import { useEffect, useState } from 'react';
import { CertificateCardA4 } from '../components/CertificateCardA4';
import { isTransientFirestoreError } from '../firebase';
import { lookupCertificateInFirestore } from '../services/certificateStore';
import { AppRoute, IssuedCertificate, UserProgress } from '../types';
import { downloadCertificatePdf } from '../utils/certificatePdf';
import { computeCertificateChecksum, verifySignedToken } from '../utils/progressStore';

interface VerifyCertificatePageProps {
  progress: UserProgress;
  suppressPagePrint?: boolean;
  initialVerifyId?: string;
  initialToken?: string;
  onNavigate: (route: AppRoute, targetId?: string) => void;
}

export function VerifyCertificatePage({
  progress,
  suppressPagePrint = false,
  initialVerifyId = '',
  initialToken = '',
  onNavigate,
}: VerifyCertificatePageProps) {
  const [queryInput, setQueryInput] = useState(initialVerifyId);
  const [tokenInput, setTokenInput] = useState(initialToken);
  const [verifiedCert, setVerifiedCert] = useState<IssuedCertificate | null>(null);
  const [verificationSource, setVerificationSource] = useState<'firestore' | 'local' | 'token' | null>(null);
  const [status, setStatus] = useState<'idle' | 'loading' | 'valid' | 'invalid'>('idle');
  const [dbUnreachable, setDbUnreachable] = useState(false);
  const [downloading, setDownloading] = useState(false);

  const runVerification = async (rawId: string, rawToken?: string) => {
    const trimmed = rawId.trim();
    if (!trimmed) {
      setVerifiedCert(null);
      setVerificationSource(null);
      setDbUnreachable(false);
      setStatus('idle');
      return;
    }

    let lookupId = trimmed;
    let lookupToken = rawToken?.trim() || '';
    if (trimmed.includes('verify=')) {
      try {
        const parsed = new URL(
          trimmed.startsWith('http') ? trimmed : `https://example.com/?${trimmed.split('?')[1] || trimmed}`,
        );
        lookupId = parsed.searchParams.get('verify') || trimmed;
        lookupToken = parsed.searchParams.get('d') || lookupToken;
      } catch {
        // Fallback to raw text
      }
    }

    setStatus('loading');
    setDbUnreachable(false);

    // 1. Check live Firestore database registry first
    try {
      const fromDb = await lookupCertificateInFirestore(lookupId);
      if (fromDb) {
        if (fromDb.revoked) {
          setVerifiedCert(null);
          setVerificationSource(null);
          setStatus('invalid');
          return;
        }
        const validChecksum =
          computeCertificateChecksum({
            certificateId: fromDb.certificateId,
            certificateType: fromDb.certificateType,
            trackId: fromDb.trackId,
            studentName: fromDb.studentName,
            completionPct: fromDb.completionPct,
            scorePct: fromDb.scorePct,
            issuedDateISO: fromDb.issuedDateISO,
          }) === fromDb.checksum;

        if (validChecksum) {
          setVerifiedCert(fromDb);
          setVerificationSource('firestore');
          setStatus('valid');
          return;
        }
      }
    } catch (err) {
      if (isTransientFirestoreError(err)) {
        setDbUnreachable(true);
      }
      // Fall back to local/signed token checks only when offline or non-public permission blocks lookup
    }

    // 2. Check locally stored Demo + Official certificates
    const allLocal: IssuedCertificate[] = [
      ...(progress.issuedDemoCertificate ? [progress.issuedDemoCertificate] : []),
      ...progress.issuedCertificates,
    ];
    const localMatch = allLocal.find(
      (c) => c.certificateId.toUpperCase() === lookupId.toUpperCase(),
    );
    if (localMatch) {
      const validChecksum =
        computeCertificateChecksum({
          certificateId: localMatch.certificateId,
          certificateType: localMatch.certificateType,
          trackId: localMatch.trackId,
          studentName: localMatch.studentName,
          completionPct: localMatch.completionPct,
          scorePct: localMatch.scorePct,
          issuedDateISO: localMatch.issuedDateISO,
        }) === localMatch.checksum;

      const officialGuard =
        localMatch.certificateType === 'demo' ||
        (localMatch.scorePct >= 90 && localMatch.completionPct === 100);

      if (validChecksum && officialGuard) {
        setVerifiedCert(localMatch);
        setVerificationSource('local');
        setStatus('valid');
        return;
      }
    }

    // 3. Check signed QR verification payload token
    if (lookupToken) {
      const fromToken = verifySignedToken(lookupId, lookupToken);
      if (fromToken) {
        setVerifiedCert(fromToken);
        setVerificationSource('token');
        setStatus('valid');
        return;
      }
    }

    setVerifiedCert(null);
    setVerificationSource(null);
    setStatus('invalid');
  };

  useEffect(() => {
    if (initialVerifyId) {
      setQueryInput(initialVerifyId);
      setTokenInput(initialToken);
      void runVerification(initialVerifyId, initialToken);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialVerifyId, initialToken, progress.issuedCertificates.length, progress.issuedDemoCertificate?.certificateId]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void runVerification(queryInput, tokenInput);
  };

  const handleDownloadPdf = async () => {
    if (!verifiedCert) return;
    setDownloading(true);
    try {
      await downloadCertificatePdf(verifiedCert);
    } finally {
      setDownloading(false);
    }
  };

  const isDemo = verifiedCert?.certificateType === 'demo';

  return (
    <div className="max-w-6xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-white/10 pb-5">
        <div className="space-y-1">
          <div className="text-xs font-semibold uppercase tracking-wider text-[#E2C068]">
            ALS AI Credential Registry · Artificial Learning Systems
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white">
            Verify Certificate Status
          </h1>
          <p className="text-sm text-slate-300">
            Verify any ALS Certificate ID or scanned QR code issued through ALOK ML LAB.
          </p>
        </div>

        <button
          type="button"
          onClick={() => onNavigate('achievements')}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#121216] hover:bg-white/10 border border-white/15 text-xs font-semibold text-white cursor-pointer whitespace-nowrap"
        >
          <Award className="w-4 h-4 text-[#E2C068]" />
          My Achievements
        </button>
      </div>

      {/* Verification Lookup Form */}
      <form onSubmit={handleSubmit} className="p-5 rounded-xl bg-[#121216] border border-white/10 space-y-4">
        <div className="flex flex-col sm:flex-row gap-3">
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={queryInput}
              onChange={(e) => {
                setQueryInput(e.target.value);
                if (!e.target.value.includes('verify=')) setTokenInput('');
              }}
              placeholder="Enter ALS Certificate ID (e.g., ALS-AI-ML-2026-DEMO-...) or paste QR URL"
              aria-label="Certificate ID or verification URL"
              className="w-full bg-[#08080A] border border-white/15 focus:border-[#E2C068] rounded-lg pl-10 pr-4 py-2.5 text-sm font-mono text-white placeholder-slate-500 focus:outline-none"
            />
          </div>
          <button
            type="submit"
            disabled={status === 'loading'}
            className="px-5 py-2.5 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] text-xs font-bold cursor-pointer whitespace-nowrap disabled:opacity-60"
          >
            {status === 'loading' ? 'Checking Registry...' : 'Verify Credential'}
          </button>
        </div>

        {(progress.issuedDemoCertificate || progress.issuedCertificates.length > 0) && (
          <div className="flex flex-wrap items-center gap-3 pt-1 text-xs text-slate-400">
            <span>Quick lookup:</span>
            {progress.issuedDemoCertificate && (
              <button
                key={progress.issuedDemoCertificate.certificateId}
                type="button"
                onClick={() => {
                  const cid = progress.issuedDemoCertificate!.certificateId;
                  setQueryInput(cid);
                  setTokenInput('');
                  void runVerification(cid);
                }}
                className="font-mono text-amber-300 hover:text-amber-200 underline underline-offset-4 cursor-pointer"
              >
                {progress.issuedDemoCertificate.certificateId} (Demo)
              </button>
            )}
            {progress.issuedCertificates.map((c) => (
              <button
                key={c.certificateId}
                type="button"
                onClick={() => {
                  setQueryInput(c.certificateId);
                  setTokenInput('');
                  void runVerification(c.certificateId);
                }}
                className="font-mono text-emerald-300 hover:text-emerald-200 underline underline-offset-4 cursor-pointer"
              >
                {c.certificateId} (Official)
              </button>
            ))}
          </div>
        )}
      </form>

      {/* Verified Output: STRICT separation between DEMO and OFFICIAL */}
      {status === 'valid' && verifiedCert && (
        <div className="space-y-6">
          <div
            className={`p-5 sm:p-6 rounded-xl border space-y-5 ${
              isDemo
                ? 'bg-amber-950/25 border-amber-500/45'
                : 'bg-emerald-950/30 border-emerald-500/45'
            }`}
          >
            <div
              className={`flex flex-wrap items-center justify-between gap-4 border-b pb-4 ${
                isDemo ? 'border-amber-500/25' : 'border-emerald-500/20'
              }`}
            >
              <div className="flex items-center gap-3">
                <div
                  className={`w-10 h-10 rounded-full flex items-center justify-center border ${
                    isDemo
                      ? 'bg-amber-500/15 border-amber-400/50'
                      : 'bg-emerald-500/20 border-emerald-400/50'
                  }`}
                >
                  {isDemo ? (
                    <ShieldAlert className="w-5 h-5 text-amber-300" />
                  ) : (
                    <ShieldCheck className="w-5 h-5 text-emerald-300" />
                  )}
                </div>
                <div>
                  <div
                    className={`text-xs font-bold uppercase tracking-wider ${
                      isDemo ? 'text-amber-300' : 'text-emerald-300'
                    }`}
                  >
                    {isDemo ? 'SAMPLE – DEMO CERTIFICATE · DEMO – NOT OFFICIALLY VERIFIED' : 'OFFICIALLY VERIFIED ALS AI CREDENTIAL'}
                  </div>
                  <div className="font-display text-lg font-bold text-white">
                    {verifiedCert.programTitle}
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleDownloadPdf}
                  disabled={downloading}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] text-xs font-bold cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  {downloading ? 'Generating PDF...' : 'Download PDF'}
                </button>
                <button
                  type="button"
                  onClick={() => window.print()}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-white/10 hover:bg-white/15 border border-white/15 text-white text-xs font-semibold cursor-pointer"
                >
                  <Printer className="w-3.5 h-3.5" />
                  Print A4
                </button>
              </div>
            </div>

            {isDemo && (
              <div className="p-3.5 rounded-lg bg-[#08080A] border border-amber-500/35 text-xs text-amber-200 leading-relaxed">
                <strong>Sample Demo Notice:</strong> This credential is a preview generated at{' '}
                <strong>{verifiedCert.completionPct}%</strong> course completion for display and design testing. It is{' '}
                <strong>not officially earned or verified</strong>. Official certification requires completing all
                mandatory lessons and scoring &gt;= 90% in each mandatory final assessment.
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
              <div className="p-3.5 rounded-lg bg-[#08080A] border border-white/10 space-y-1">
                <div className="text-slate-400 uppercase font-semibold">Student Name</div>
                <div className="text-sm font-bold text-white">{verifiedCert.studentName}</div>
              </div>
              <div className="p-3.5 rounded-lg bg-[#08080A] border border-white/10 space-y-1">
                <div className="text-slate-400 uppercase font-semibold">Course Completion</div>
                <div className="text-sm font-mono font-bold text-white tabular-nums">
                  {verifiedCert.completionPct}%
                  {!isDemo && <span className="text-emerald-300"> · Exam {verifiedCert.scorePct}%</span>}
                </div>
              </div>
              <div className="p-3.5 rounded-lg bg-[#08080A] border border-white/10 space-y-1">
                <div className="text-slate-400 uppercase font-semibold">Issue Date &amp; Start Date</div>
                <div className="text-sm font-bold text-white">{verifiedCert.issuedDateFormatted}</div>
                <div className="text-[11px] text-slate-400">Started: {verifiedCert.courseStartDate}</div>
              </div>
              <div className="p-3.5 rounded-lg bg-[#08080A] border border-white/10 space-y-1">
                <div className="text-slate-400 uppercase font-semibold">Status &amp; ALS ID</div>
                <div className={`text-xs font-bold ${isDemo ? 'text-amber-300' : 'text-emerald-300'}`}>
                  {verifiedCert.verificationStatus}
                </div>
                <div className="font-mono text-[11px] text-slate-300">{verifiedCert.certificateId}</div>
              </div>
            </div>

            {dbUnreachable && verificationSource !== 'firestore' && (
              <div className="p-3 rounded-lg bg-amber-950/40 border border-amber-500/35 text-xs text-amber-200 flex flex-wrap items-center justify-between gap-2">
                <span>
                  Live Firestore registry could not be reached right now; verified using signed checksum record.
                </span>
                <button
                  type="button"
                  onClick={() => void runVerification(queryInput, tokenInput)}
                  className="inline-flex items-center gap-1 font-semibold underline underline-offset-2 text-amber-100 hover:text-white cursor-pointer"
                >
                  <RefreshCw className="w-3 h-3" />
                  Retry Live Check
                </button>
              </div>
            )}

            <div className="text-xs text-slate-300 flex flex-wrap items-center gap-x-3 gap-y-1">
              <span className="inline-flex items-center gap-1 font-semibold text-white">
                <CheckCircle2 className={`w-3.5 h-3.5 ${isDemo ? 'text-amber-300' : 'text-emerald-400'}`} />
                ALS AI (Artificial Learning Systems)
              </span>
              <span aria-hidden="true">·</span>
              <span>ALOK ML LAB</span>
              <span aria-hidden="true">·</span>
              <span>Signatory: Alok Kumar</span>
              <span aria-hidden="true">·</span>
              <span className="font-mono text-slate-400">
                Source: {verificationSource === 'firestore' ? 'Firestore Database' : 'Signed Credential Record'}
              </span>
            </div>
          </div>

          <CertificateCardA4 certificate={verifiedCert} forPrint={!suppressPagePrint} />
        </div>
      )}

      {status === 'invalid' && dbUnreachable && (
        <div className="p-6 rounded-xl bg-amber-950/35 border border-amber-500/45 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-start gap-3.5">
            <ShieldAlert className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <h2 className="font-display text-base font-bold text-white">
                Cloud Firestore Registry Unreachable
              </h2>
              <p className="text-xs text-amber-200/90 leading-relaxed">
                Could not connect to Cloud Firestore to verify{' '}
                <span className="font-mono text-white">{queryInput}</span>, and no matching local or signed QR payload
                was found. Check your network connection and retry.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => void runVerification(queryInput, tokenInput)}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 border border-amber-400/50 text-amber-100 text-xs font-semibold cursor-pointer whitespace-nowrap shrink-0"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Retry Verification
          </button>
        </div>
      )}

      {status === 'invalid' && !dbUnreachable && (
        <div className="p-6 rounded-xl bg-rose-950/30 border border-rose-500/40 flex items-start gap-3.5">
          <ShieldAlert className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h2 className="font-display text-base font-bold text-white">
              Certificate ID Not Found or Invalid
            </h2>
            <p className="text-xs text-slate-300 leading-relaxed">
              No certificate record matched <span className="font-mono text-white">{queryInput}</span>. Verify the ALS
              Certificate ID or scan the official QR verification link printed on the PDF.
            </p>
          </div>
        </div>
      )}

      {/* Transparency Notice */}
      <div className="p-4 rounded-xl bg-[#121216] border border-white/10 text-xs text-slate-400 leading-relaxed">
        <strong className="text-slate-200">Verification &amp; Scope Notice:</strong> ALS AI (Artificial Learning Systems)
        credentials issued via ALOK ML LAB verify coursework completion and assessment records within this platform.
        Demo certificates issued at 60% completion always carry <strong>DEMO – NOT OFFICIALLY VERIFIED</strong> status.
        This credential represents independent platform skill verification and does not claim government recognition or
        formal university accreditation.
      </div>
    </div>
  );
}
