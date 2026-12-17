import { Award, CheckCircle2, Download, Eye, Printer, ShieldAlert, ShieldCheck, X } from 'lucide-react';
import { useState } from 'react';
import { IssuedCertificate } from '../types';
import { downloadCertificatePdf } from '../utils/certificatePdf';
import { CertificateCardA4 } from './CertificateCardA4';

interface CertificateUnlockModalProps {
  certificate: IssuedCertificate | null;
  onClose: () => void;
  onOpenAchievements: () => void;
  onOpenVerify: (certId: string) => void;
}

export function CertificateUnlockModal({
  certificate,
  onClose,
  onOpenAchievements,
  onOpenVerify,
}: CertificateUnlockModalProps) {
  const [downloading, setDownloading] = useState(false);

  if (!certificate) return null;

  const isDemo = certificate.certificateType === 'demo';

  const handleDownloadPdf = async () => {
    setDownloading(true);
    try {
      await downloadCertificatePdf(certificate);
    } finally {
      setDownloading(false);
    }
  };

  const handlePrint = () => {
    window.print();
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/85 backdrop-blur-sm flex items-center justify-center p-3 sm:p-6 overflow-y-auto"
      role="dialog"
      aria-modal="true"
      aria-label={isDemo ? 'Demo Certificate Unlocked' : 'Official Certificate Unlocked'}
    >
      <div className="w-full max-w-5xl bg-[#0F172A] border border-[#C8A046]/55 rounded-2xl shadow-2xl overflow-hidden animate-cert-reveal">
        {/* Header */}
        <div className="bg-gradient-to-r from-[#0A162E] via-[#13284F] to-[#0A162E] px-5 sm:px-7 py-5 border-b border-[#C8A046]/35 flex items-start justify-between gap-4">
          <div className="flex items-start gap-3.5">
            <div className="w-11 h-11 rounded-xl bg-[#C8A046]/15 border border-[#C8A046]/50 flex items-center justify-center shrink-0">
              <Award className="w-6 h-6 text-[#E2C068]" />
            </div>
            <div className="space-y-1">
              <div className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[#E2C068]">
                {isDemo ? (
                  <>
                    <Eye className="w-3.5 h-3.5" />
                    60% Course Milestone · Sample Demo Certificate Unlocked
                  </>
                ) : (
                  <>
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                    Official ALS AI Credential Unlocked · Score {certificate.scorePct}%
                  </>
                )}
              </div>
              <h2 className="font-display text-xl sm:text-2xl font-bold text-white">
                {isDemo
                  ? `Your ALS AI Demo Certificate is Ready, ${certificate.studentName}`
                  : `Congratulations, ${certificate.studentName}!`}
              </h2>
              <p className="text-xs sm:text-sm text-slate-300">
                {isDemo
                  ? `You reached ${certificate.completionPct}% overall Machine Learning progress. Preview, print, or download your sample demo certificate below (marked DEMO – NOT OFFICIALLY VERIFIED; saved in My Achievements).`
                  : `You completed all mandatory coursework and passed with ${certificate.scorePct}%. Your official ALS AI certificate has been saved to My Achievements.`}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close certificate preview"
            className="p-2 rounded-lg text-slate-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer shrink-0"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Landscape A4 Preview */}
        <div className="p-4 sm:p-7 bg-[#08080A]">
          <div className="max-w-4xl mx-auto">
            <CertificateCardA4 certificate={certificate} forPrint />
          </div>
        </div>

        {/* Action Toolbar */}
        <div className="px-5 sm:px-7 py-4 bg-[#0A162E] border-t border-white/10 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <span className="font-mono text-white font-semibold">{certificate.certificateId}</span>
            <span
              className={`inline-flex items-center gap-1 font-semibold ${
                isDemo ? 'text-amber-300' : 'text-emerald-300'
              }`}
            >
              {isDemo ? <ShieldAlert className="w-3.5 h-3.5" /> : <ShieldCheck className="w-3.5 h-3.5" />}
              {certificate.verificationStatus}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={handleDownloadPdf}
              disabled={downloading}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#C8A046] hover:bg-[#E2C068] text-[#0A162E] text-xs font-bold transition-colors cursor-pointer disabled:opacity-60 whitespace-nowrap"
            >
              <Download className="w-4 h-4" />
              {downloading ? 'Generating PDF...' : 'Download A4 PDF'}
            </button>

            <button
              type="button"
              onClick={handlePrint}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-white/10 hover:bg-white/15 border border-white/20 text-white text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap"
            >
              <Printer className="w-4 h-4" />
              Print A4
            </button>

            <button
              type="button"
              onClick={() => {
                onClose();
                onOpenVerify(certificate.certificateId);
              }}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 text-emerald-200 text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap"
            >
              <ShieldCheck className="w-4 h-4" />
              Open Verification Page
            </button>

            <button
              type="button"
              onClick={() => {
                onClose();
                onOpenAchievements();
              }}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap"
            >
              View My Achievements
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
