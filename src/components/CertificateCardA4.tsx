import { useEffect, useState } from 'react';
import { getCertificateTrack } from '../data/certificateTracks';
import { IssuedCertificate } from '../types';
import { generateCertificateQrDataUrl } from '../utils/certificatePdf';

interface CertificateCardA4Props {
  certificate: IssuedCertificate;
  forPrint?: boolean;
}

export function CertificateCardA4({ certificate, forPrint = false }: CertificateCardA4Props) {
  const [qrUrl, setQrUrl] = useState<string>('');
  const track = getCertificateTrack(certificate.trackId);
  const isDemo = certificate.certificateType === 'demo';
  const trackCode = track?.code || 'ML';

  useEffect(() => {
    let active = true;
    generateCertificateQrDataUrl(certificate.verificationUrl)
      .then((url) => {
        if (active) setQrUrl(url);
      })
      .catch(() => {
        if (active) setQrUrl('');
      });
    return () => {
      active = false;
    };
  }, [certificate.verificationUrl]);

  return (
    <div
      className={`relative w-full aspect-[297/210] bg-white text-[#0A162E] overflow-hidden shadow-2xl select-none border border-[#C8A046]/50 ${
        forPrint ? 'print-certificate-sheet' : ''
      }`}
      style={{
        containerType: 'inline-size',
      }}
    >
      {/* Subtle White-to-Cool Ivory Depth */}
      <div
        className="absolute inset-0 pointer-events-none"
        style={{
          background:
            'radial-gradient(circle at 50% 45%, rgba(255,255,255,1) 0%, rgba(241,244,249,0.72) 100%)',
        }}
      />

      {/* AI-Inspired Geometric Grid, Double Gold Border & Navy Corner Sweeps */}
      <svg
        className="absolute inset-0 w-full h-full pointer-events-none"
        viewBox="0 0 1188 840"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        <defs>
          <linearGradient id={`als-gold-${certificate.certificateId}`} x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#A67C2E" />
            <stop offset="35%" stopColor="#E2C068" />
            <stop offset="65%" stopColor="#C8A046" />
            <stop offset="100%" stopColor="#A67C2E" />
          </linearGradient>
          <pattern id={`als-grid-${certificate.certificateId}`} width="44" height="44" patternUnits="userSpaceOnUse">
            <path d="M 44 0 L 0 0 0 44" fill="none" stroke="#0A162E" strokeOpacity="0.032" strokeWidth="1" />
            <circle cx="0" cy="0" r="1.1" fill="#0A162E" fillOpacity="0.06" />
          </pattern>
        </defs>

        <rect x="44" y="44" width="1100" height="752" fill={`url(#als-grid-${certificate.certificateId})`} />

        {/* Subtle geometric orbital arcs */}
        <circle cx="594" cy="420" r="216" fill="none" stroke="#C8A046" strokeOpacity="0.12" strokeWidth="1.2" />
        <circle cx="594" cy="420" r="248" fill="none" stroke="#0A162E" strokeOpacity="0.05" strokeWidth="1" />

        {/* Navy Corner Sweeps with Metallic Gold Trim */}
        <path d="M 928 0 L 1188 0 L 1188 160 Q 1118 78 928 0 Z" fill="#0A162E" />
        <path
          d="M 928 0 Q 1118 78 1188 160"
          fill="none"
          stroke={`url(#als-gold-${certificate.certificateId})`}
          strokeWidth="4.2"
        />

        <path d="M 0 680 L 0 840 L 260 840 Q 70 762 0 680 Z" fill="#0A162E" />
        <path
          d="M 0 680 Q 70 762 260 840"
          fill="none"
          stroke={`url(#als-gold-${certificate.certificateId})`}
          strokeWidth="4.2"
        />

        {/* Navy Base Frame + Elegant Double Gold Border */}
        <rect x="28" y="28" width="1132" height="784" fill="none" stroke="#0A162E" strokeWidth="4" />
        <rect
          x="37"
          y="37"
          width="1114"
          height="766"
          fill="none"
          stroke={`url(#als-gold-${certificate.certificateId})`}
          strokeWidth="2.2"
        />
        <rect x="44" y="44" width="1100" height="752" fill="none" stroke="#C8A046" strokeWidth="1.1" />

        {/* Precision Corner L-Brackets */}
        <path d="M 55 86 L 55 55 L 86 55" fill="none" stroke="#A67C2E" strokeWidth="1.8" />
        <path d="M 1133 754 L 1133 785 L 1102 785" fill="none" stroke="#A67C2E" strokeWidth="1.8" />
      </svg>

      {/* Proportional Executive Content Layer */}
      <div
        className="relative z-10 w-full h-full flex flex-col justify-between px-[6.4%] py-[4.6%]"
        style={{ fontSize: '1.08cqw' }}
      >
        {/* Top Brand Area: ALS AI Logo + Artificial Learning Systems + Demo Stamp */}
        <div className="flex flex-col items-center text-center">
          <div className="inline-flex items-center gap-[0.8em]">
            <svg width="2.5em" height="2.5em" viewBox="0 0 44 44" aria-hidden="true">
              <polygon
                points="22,2 40,12 40,32 22,42 4,32 4,12"
                fill="#0A162E"
                stroke="#E2C068"
                strokeWidth="2.4"
              />
              <polyline points="13,29 22,12 31,29" fill="none" stroke="#FFFFFF" strokeWidth="2.4" />
              <circle cx="22" cy="24" r="2.8" fill="#E2C068" />
            </svg>
            <div className="text-left leading-tight">
              <div
                className="font-display font-extrabold tracking-[0.22em] text-[#0A162E]"
                style={{ fontSize: '1.5em' }}
              >
                ALS AI
              </div>
              <div
                className="font-display font-bold tracking-[0.14em] text-[#A67C2E]"
                style={{ fontSize: '0.68em' }}
              >
                ARTIFICIAL LEARNING SYSTEMS · ALOK ML LAB
              </div>
            </div>
          </div>

          {isDemo && (
            <div
              className="mt-[0.45em] px-[1.4em] py-[0.22em] bg-amber-50 border border-amber-700 text-amber-900 font-display font-extrabold tracking-[0.16em]"
              style={{ fontSize: '0.88em' }}
            >
              SAMPLE – DEMO CERTIFICATE · PREVIEW ONLY
            </div>
          )}

          <h2
            className="font-cert-serif font-bold tracking-[0.04em] text-[#0A162E] leading-none mt-[0.35em]"
            style={{ fontSize: '2.95em' }}
          >
            Certificate of Achievement
          </h2>

          <div
            className="mt-[0.35em] h-[2px] w-[22%]"
            style={{
              background: 'linear-gradient(90deg, #A67C2E, #E2C068, #A67C2E)',
            }}
          />
        </div>

        {/* Center Presentation: Student Name + Course + Structured Info Grid */}
        <div className="flex flex-col items-center text-center my-auto space-y-[0.28em]">
          <p className="font-cert-serif italic text-slate-600 font-semibold" style={{ fontSize: '1.25em' }}>
            This certificate is proudly presented to
          </p>

          <div
            className="font-display font-extrabold uppercase tracking-[0.06em] text-[#0A162E] px-[1.1em] pb-[0.12em] border-b-[2px] border-[#C8A046]"
            style={{ fontSize: '3.05em' }}
          >
            {certificate.studentName}
          </div>

          <p className="font-cert-serif italic text-slate-600 font-semibold pt-[0.15em]" style={{ fontSize: '1.18em' }}>
            {isDemo
              ? 'For completing the 60% coursework milestone in'
              : 'For successfully completing all requirements of'}
          </p>

          <div
            className="font-display font-extrabold uppercase tracking-[0.06em] text-[#13284F]"
            style={{ fontSize: '1.72em' }}
          >
            {certificate.programTitle}
          </div>

          <p className="text-slate-700 max-w-[80%] leading-[1.38] font-medium" style={{ fontSize: '0.92em' }}>
            {certificate.achievementDescription}
          </p>

          {/* Gold Embossed Seal + Credential Metadata Grid */}
          <div className="pt-[0.45em] flex items-center justify-center gap-[1.5em] w-full max-w-[94%]">
            {/* Gold Embossed Achievement Seal */}
            <div
              className="w-[5.4em] h-[5.4em] rounded-full flex items-center justify-center shrink-0 shadow-md"
              style={{
                background: 'radial-gradient(circle at 32% 30%, #F7E7B4, #D4AF37 58%, #9E7423 100%)',
              }}
            >
              <div className="w-[4.45em] h-[4.45em] rounded-full border-[1.8px] border-[#0A162E] flex flex-col items-center justify-center leading-tight">
                <span className="text-[0.46em] font-extrabold tracking-widest text-[#0A162E]">
                  {isDemo ? 'SAMPLE' : 'ALS AI'}
                </span>
                <span className="font-mono font-extrabold text-[1.12em] text-[#0A162E] tabular-nums">
                  {isDemo ? `${certificate.completionPct}%` : trackCode}
                </span>
                <span className="text-[0.42em] font-bold tracking-wider text-[#0A162E]">
                  {isDemo ? 'DEMO SEAL' : `${certificate.scorePct}% PASS`}
                </span>
              </div>
            </div>

            {/* Required Fields Strip */}
            <div className="flex-1 grid grid-cols-4 border border-[#C8A046] bg-slate-50/90 divide-x divide-slate-300 text-center py-[0.55em] px-[0.4em]">
              <div className="px-[0.4em]">
                <div className="text-[0.62em] font-bold uppercase tracking-wider text-slate-500">
                  Course Completion
                </div>
                <div className="font-display font-extrabold text-[#0A162E] text-[1.08em] tabular-nums">
                  {certificate.completionPct}%
                </div>
                <div className="text-[0.58em] text-slate-600">
                  {isDemo ? 'Demo Milestone' : `Exam Score: ${certificate.scorePct}%`}
                </div>
              </div>

              <div className="px-[0.4em]">
                <div className="text-[0.62em] font-bold uppercase tracking-wider text-slate-500">
                  Course Start Date
                </div>
                <div className="font-bold text-[#0A162E] text-[0.88em] truncate">
                  {certificate.courseStartDate}
                </div>
                <div className="text-[0.58em] text-slate-600">Enrollment Date</div>
              </div>

              <div className="px-[0.4em]">
                <div className="text-[0.62em] font-bold uppercase tracking-wider text-slate-500">
                  Course End Date
                </div>
                <div className="font-bold text-[#0A162E] text-[0.88em] truncate">
                  {certificate.courseEndDate}
                </div>
                <div className="text-[0.58em] text-slate-600">
                  {isDemo ? 'Demo Completion' : 'Program Completion'}
                </div>
              </div>

              <div className="px-[0.4em]">
                <div className="text-[0.62em] font-bold uppercase tracking-wider text-slate-500">
                  Verification Status
                </div>
                <div
                  className={`font-display font-extrabold text-[0.76em] leading-tight mt-[0.12em] ${
                    isDemo ? 'text-amber-700' : 'text-emerald-700'
                  }`}
                >
                  {certificate.verificationStatus}
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Footer: ALS Certificate ID & Issue Date | Alok Kumar Signature | QR Code */}
        <div className="grid grid-cols-12 items-end gap-[0.8em] pt-[0.2em]">
          {/* Left: ALS Certificate ID & Issue Date */}
          <div className="col-span-4 text-left space-y-[0.45em]">
            <div>
              <div className="text-[0.64em] font-bold uppercase tracking-[0.12em] text-slate-500">
                ALS CERTIFICATE ID
              </div>
              <div className="font-mono text-[0.9em] font-extrabold text-[#0A162E] tabular-nums">
                {certificate.certificateId}
              </div>
            </div>
            <div>
              <div className="text-[0.64em] font-bold uppercase tracking-[0.12em] text-slate-500">
                CERTIFICATE ISSUE DATE
              </div>
              <div className="text-[0.88em] font-bold text-[#0A162E]">
                {certificate.issuedDateFormatted}
              </div>
            </div>
          </div>

          {/* Center: Founder & Authorized Signatory Line for Alok Kumar */}
          <div className="col-span-5 text-center flex flex-col items-center">
            <svg viewBox="0 0 220 42" className="w-[10.5em] h-[2em] mb-[0.08em]" aria-hidden="true">
              <path
                d="M16 30 C 42 4, 68 36, 92 14 C 112 -2, 124 34, 152 18 C 168 8, 186 24, 204 16"
                fill="none"
                stroke="#0A162E"
                strokeWidth="2.3"
                strokeLinecap="round"
              />
            </svg>
            <div className="w-[78%] h-[1.5px] bg-[#C8A046] mb-[0.28em]" />
            <div className="font-display font-extrabold text-[#0A162E] text-[1.02em]">
              Alok Kumar
            </div>
            <div className="text-[0.68em] text-slate-600 font-semibold">
              Founder &amp; Authorized Signatory · ALS AI (Artificial Learning Systems)
            </div>
            <div className="font-cert-serif italic text-[#A67C2E] font-bold text-[0.84em]">
              Issued via ALOK ML LAB · Learn. Build. Prove Your Skills.
            </div>
          </div>

          {/* Right: Working Scannable QR Code */}
          <div className="col-span-3 flex flex-col items-end">
            <div className="p-[0.28em] bg-white border-[1.5px] border-[#C8A046]">
              {qrUrl ? (
                <img
                  src={qrUrl}
                  alt={`Verification QR Code for ${certificate.certificateId}`}
                  className="w-[5.2em] h-[5.2em] block"
                />
              ) : (
                <div className="w-[5.2em] h-[5.2em] bg-slate-100 flex items-center justify-center text-[0.65em] text-slate-500">
                  QR
                </div>
              )}
            </div>
            <div className="text-[0.6em] font-bold uppercase tracking-[0.12em] text-slate-600 mt-[0.2em]">
              Scan to Verify
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
