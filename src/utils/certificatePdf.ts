import { jsPDF } from 'jspdf';
import QRCode from 'qrcode';
import { getCertificateTrack } from '../data/certificateTracks';
import { IssuedCertificate } from '../types';

export async function generateCertificateQrDataUrl(verificationUrl: string): Promise<string> {
  return QRCode.toDataURL(verificationUrl, {
    width: 280,
    margin: 1,
    color: {
      dark: '#0A162E',
      light: '#FFFFFF',
    },
    errorCorrectionLevel: 'M',
  });
}

function wrapLines(ctx: CanvasRenderingContext2D, text: string, maxWidth: number): string[] {
  const words = text.split(/\s+/);
  const lines: string[] = [];
  let current = '';

  for (const word of words) {
    const candidate = current ? `${current} ${word}` : word;
    if (ctx.measureText(candidate).width <= maxWidth) {
      current = candidate;
    } else {
      if (current) lines.push(current);
      current = word;
    }
  }
  if (current) lines.push(current);
  return lines;
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = (err) => reject(err);
    img.src = src;
  });
}

/**
 * Generates an executive landscape A4 PDF (297mm x 210mm) at 2970x2100 resolution
 * featuring ALS AI (Artificial Learning Systems) branding, double metallic gold borders,
 * embossed gold seal, Alok Kumar Founder & Authorized Signatory block, actual dates,
 * verification status, explicit SAMPLE – DEMO CERTIFICATE marking when demo, and QR code.
 */
export async function downloadCertificatePdf(cert: IssuedCertificate): Promise<void> {
  if (typeof document !== 'undefined' && document.fonts?.ready) {
    try {
      await document.fonts.ready;
    } catch {
      // Proceed cleanly with serif/sans fallback
    }
  }

  const W = 2970;
  const H = 2100;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context unavailable');

  const track = getCertificateTrack(cert.trackId);
  const isDemo = cert.certificateType === 'demo';
  const navyDeep = '#0A162E';
  const navyMid = '#13284F';
  const goldDark = '#A67C2E';
  const goldBright = '#E2C068';
  const goldMid = '#C8A046';

  // Metallic Gold Gradient helper
  const goldGrad = ctx.createLinearGradient(0, 0, W, H);
  goldGrad.addColorStop(0, goldDark);
  goldGrad.addColorStop(0.35, goldBright);
  goldGrad.addColorStop(0.65, goldMid);
  goldGrad.addColorStop(1, goldDark);

  // 1. Crisp White / Subtle Ivory-White Background
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, W, H);

  const paperRadial = ctx.createRadialGradient(W / 2, H / 2, 160, W / 2, H / 2, 1650);
  paperRadial.addColorStop(0, 'rgba(255, 255, 255, 1)');
  paperRadial.addColorStop(1, 'rgba(241, 244, 249, 0.72)');
  ctx.fillStyle = paperRadial;
  ctx.fillRect(0, 0, W, H);

  // 2. Subtle AI-Inspired Geometric Network Background Pattern
  ctx.save();
  ctx.strokeStyle = 'rgba(10, 22, 46, 0.032)';
  ctx.lineWidth = 1.8;
  const grid = 110;
  for (let x = 150; x <= W - 150; x += grid) {
    ctx.beginPath();
    ctx.moveTo(x, 150);
    ctx.lineTo(x, H - 150);
    ctx.stroke();
  }
  for (let y = 150; y <= H - 150; y += grid) {
    ctx.beginPath();
    ctx.moveTo(150, y);
    ctx.lineTo(W - 150, y);
    ctx.stroke();
  }
  // Faint orbital precision vectors
  ctx.strokeStyle = 'rgba(200, 160, 70, 0.08)';
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.arc(W / 2, H / 2, 540, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(W / 2, H / 2, 620, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // 3. Navy Blue Executive Corner Sweeps with Metallic Gold Trim
  ctx.save();
  ctx.fillStyle = navyDeep;
  ctx.beginPath();
  ctx.moveTo(W - 650, 0);
  ctx.lineTo(W, 0);
  ctx.lineTo(W, 400);
  ctx.quadraticCurveTo(W - 175, 195, W - 650, 0);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = goldGrad;
  ctx.lineWidth = 10;
  ctx.beginPath();
  ctx.moveTo(W - 650, 0);
  ctx.quadraticCurveTo(W - 175, 195, W, 400);
  ctx.stroke();

  ctx.fillStyle = navyDeep;
  ctx.beginPath();
  ctx.moveTo(0, H - 400);
  ctx.lineTo(0, H);
  ctx.lineTo(650, H);
  ctx.quadraticCurveTo(175, H - 195, 0, H - 400);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = goldGrad;
  ctx.lineWidth = 10;
  ctx.beginPath();
  ctx.moveTo(0, H - 400);
  ctx.quadraticCurveTo(175, H - 195, 650, H);
  ctx.stroke();
  ctx.restore();

  // 4. Outer Navy Frame + Double Metallic Gold Border
  ctx.strokeStyle = navyDeep;
  ctx.lineWidth = 10;
  ctx.strokeRect(72, 72, W - 144, H - 144);

  ctx.strokeStyle = goldGrad;
  ctx.lineWidth = 5;
  ctx.strokeRect(94, 94, W - 188, H - 188);

  ctx.strokeStyle = goldMid;
  ctx.lineWidth = 2.5;
  ctx.strokeRect(112, 112, W - 224, H - 224);

  // Corner L-brackets
  const drawBracket = (cx: number, cy: number, sx: number, sy: number) => {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(sx, sy);
    ctx.strokeStyle = goldDark;
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(0, 74);
    ctx.lineTo(0, 0);
    ctx.lineTo(74, 0);
    ctx.stroke();
    ctx.restore();
  };
  drawBracket(136, 136, 1, 1);
  drawBracket(W - 136, H - 136, -1, -1);

  // 5. ALS AI Official Logo + Full Form Top Bar
  ctx.save();
  const logoCenterX = W / 2 - 285;
  const logoCenterY = 212;
  ctx.fillStyle = navyDeep;
  ctx.beginPath();
  for (let i = 0; i < 6; i++) {
    const ang = (Math.PI / 3) * i - Math.PI / 6;
    const px = logoCenterX + 42 * Math.cos(ang);
    const py = logoCenterY + 42 * Math.sin(ang);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = goldBright;
  ctx.lineWidth = 4;
  ctx.stroke();

  // Geometric "A" inside crest
  ctx.strokeStyle = '#FFFFFF';
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.moveTo(logoCenterX - 18, logoCenterY + 14);
  ctx.lineTo(logoCenterX, logoCenterY - 18);
  ctx.lineTo(logoCenterX + 18, logoCenterY + 14);
  ctx.stroke();
  ctx.fillStyle = goldBright;
  ctx.beginPath();
  ctx.arc(logoCenterX, logoCenterY + 4, 5.5, 0, Math.PI * 2);
  ctx.fill();

  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = navyDeep;
  ctx.font = '800 44px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('ALS AI', logoCenterX + 60, logoCenterY - 12);

  ctx.fillStyle = goldDark;
  ctx.font = '700 21px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('ARTIFICIAL LEARNING SYSTEMS · ALOK ML LAB', logoCenterX + 60, logoCenterY + 24);
  ctx.restore();

  // 6. Demo Banner Stamp (ONLY for Demo Certificate)
  if (isDemo) {
    ctx.save();
    ctx.fillStyle = '#FFFBEB';
    ctx.strokeStyle = '#B45309';
    ctx.lineWidth = 3;
    const bw = 720;
    const bh = 54;
    ctx.fillRect(W / 2 - bw / 2, 278, bw, bh);
    ctx.strokeRect(W / 2 - bw / 2, 278, bw, bh);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#92400E';
    ctx.font = '800 26px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('SAMPLE – DEMO CERTIFICATE · PREVIEW ONLY', W / 2, 305);
    ctx.restore();
  }

  // 7. Certificate Title
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = navyDeep;
  ctx.font = '700 84px "Cormorant Garamond", Georgia, serif';
  ctx.fillText('Certificate of Achievement', W / 2, isDemo ? 392 : 352);

  ctx.strokeStyle = goldGrad;
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.moveTo(W / 2 - 280, isDemo ? 444 : 406);
  ctx.lineTo(W / 2 + 280, isDemo ? 444 : 406);
  ctx.stroke();

  // 8. Recipient Presentation
  ctx.fillStyle = '#475569';
  ctx.font = 'italic 600 38px "Cormorant Garamond", Georgia, serif';
  ctx.fillText('This certificate is proudly presented to', W / 2, isDemo ? 506 : 478);

  const studentDisplay = cert.studentName.toUpperCase();
  ctx.fillStyle = navyDeep;
  ctx.font = '800 102px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(studentDisplay, W / 2, isDemo ? 610 : 585, W - 560);

  const nameW = Math.min(ctx.measureText(studentDisplay).width + 140, 1480);
  ctx.strokeStyle = goldMid;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(W / 2 - nameW / 2, isDemo ? 674 : 652);
  ctx.lineTo(W / 2 + nameW / 2, isDemo ? 674 : 652);
  ctx.stroke();

  // 9. Course & Completion Statement
  ctx.fillStyle = '#475569';
  ctx.font = 'italic 600 36px "Cormorant Garamond", Georgia, serif';
  ctx.fillText(
    isDemo ? 'For completing 60% milestone coursework in' : 'For successfully completing all requirements of',
    W / 2,
    isDemo ? 736 : 718,
  );

  ctx.fillStyle = navyMid;
  ctx.font = '800 58px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(cert.programTitle.toUpperCase(), W / 2, isDemo ? 810 : 795, W - 480);

  ctx.fillStyle = '#334155';
  ctx.font = '500 31px "DM Sans", sans-serif';
  const descLines = wrapLines(ctx, cert.achievementDescription, 1980);
  let dy = isDemo ? 884 : 872;
  for (const line of descLines.slice(0, 2)) {
    ctx.fillText(line, W / 2, dy);
    dy += 46;
  }

  // 10. Gold Embossed Achievement Seal (Left) + Structured Credential Strip (Center)
  const bandY = 1090;
  const sealX = 410;
  const sealY = bandY;

  // Embossed Multi-Ring Gold Seal
  ctx.save();
  const sealGrad = ctx.createRadialGradient(sealX - 30, sealY - 30, 18, sealX, sealY, 134);
  sealGrad.addColorStop(0, '#F7E7B4');
  sealGrad.addColorStop(0.55, '#D4AF37');
  sealGrad.addColorStop(1, '#9E7423');
  ctx.fillStyle = sealGrad;
  ctx.beginPath();
  ctx.arc(sealX, sealY, 124, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = navyDeep;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(sealX, sealY, 102, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = navyDeep;
  ctx.textAlign = 'center';
  ctx.font = '800 22px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(isDemo ? 'SAMPLE PREVIEW' : 'ALS AI SEAL', sealX, sealY - 36);
  ctx.font = '800 42px "JetBrains Mono", monospace';
  ctx.fillText(isDemo ? `${cert.completionPct}%` : track?.code || 'ML', sealX, sealY + 10);
  ctx.font = '700 18px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(isDemo ? 'DEMO EDITION' : `${cert.scorePct}% PASS`, sealX, sealY + 50);
  ctx.restore();

  // Structured Metrics Box (Course Completion, Score/Status, Dates)
  const cardX = 610;
  const cardW = 1980;
  const cardH = 220;
  ctx.fillStyle = '#F8FAFC';
  ctx.fillRect(cardX, bandY - cardH / 2, cardW, cardH);
  ctx.strokeStyle = goldMid;
  ctx.lineWidth = 2.5;
  ctx.strokeRect(cardX, bandY - cardH / 2, cardW, cardH);

  // Vertical hairline dividers inside box
  const colW = cardW / 4;
  ctx.strokeStyle = '#CBD5E1';
  ctx.lineWidth = 1.5;
  for (let c = 1; c <= 3; c++) {
    ctx.beginPath();
    ctx.moveTo(cardX + colW * c, bandY - cardH / 2 + 24);
    ctx.lineTo(cardX + colW * c, bandY + cardH / 2 - 24);
    ctx.stroke();
  }

  const drawCell = (colIdx: number, label: string, val: string, sub?: string, highlight?: string, twoLineVal?: string) => {
    const cx = cardX + colW * colIdx + colW / 2;
    ctx.textAlign = 'center';
    ctx.fillStyle = '#64748B';
    ctx.font = '700 21px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(label, cx, bandY - 62);

    ctx.fillStyle = highlight || navyDeep;
    if (twoLineVal) {
      ctx.font = '800 25px "Plus Jakarta Sans", sans-serif';
      ctx.fillText(val, cx, bandY - 12, colW - 28);
      ctx.fillText(twoLineVal, cx, bandY + 24, colW - 28);
    } else {
      ctx.font = '800 30px "Plus Jakarta Sans", sans-serif';
      ctx.fillText(val, cx, bandY + 4, colW - 36);
    }

    if (sub) {
      ctx.fillStyle = '#475569';
      ctx.font = '600 19px "DM Sans", sans-serif';
      ctx.fillText(sub, cx, bandY + 64, colW - 32);
    }
  };

  drawCell(
    0,
    'COURSE COMPLETION',
    `${cert.completionPct}%`,
    isDemo ? '60% Demo Milestone' : `Score: ${cert.scorePct}% (Verified)`,
  );
  drawCell(1, 'COURSE START DATE', cert.courseStartDate, 'Actual Enrollment');
  drawCell(
    2,
    'COURSE END DATE',
    cert.courseEndDate,
    isDemo ? 'Demo Generation Date' : 'Final Completion Date',
  );
  drawCell(
    3,
    'VERIFICATION STATUS',
    isDemo ? 'DEMO – NOT' : 'OFFICIALLY VERIFIED',
    isDemo ? 'Preview Only · Not Earned' : 'ALS AI Official Record',
    isDemo ? '#B45309' : '#047857',
    isDemo ? 'OFFICIALLY VERIFIED' : undefined,
  );

  // 11. Footer: Certificate ID & Issue Date (Left) | Alok Kumar Signature (Center) | QR Code (Right)
  const footerTop = 1445;

  ctx.textAlign = 'left';
  ctx.fillStyle = '#64748B';
  ctx.font = '700 22px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('ALS CERTIFICATE ID', 220, footerTop);
  ctx.fillStyle = navyDeep;
  ctx.font = '800 32px "JetBrains Mono", monospace';
  ctx.fillText(cert.certificateId, 220, footerTop + 46);

  ctx.fillStyle = '#64748B';
  ctx.font = '700 22px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('CERTIFICATE ISSUE DATE', 220, footerTop + 128);
  ctx.fillStyle = navyDeep;
  ctx.font = '700 30px "DM Sans", sans-serif';
  ctx.fillText(cert.issuedDateFormatted, 220, footerTop + 174);

  // Center Signature Line for Alok Kumar
  ctx.textAlign = 'center';
  ctx.save();
  ctx.strokeStyle = navyDeep;
  ctx.lineWidth = 4.2;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(W / 2 - 170, footerTop + 34);
  ctx.bezierCurveTo(W / 2 - 125, footerTop - 32, W / 2 - 70, footerTop + 44, W / 2 - 20, footerTop - 10);
  ctx.bezierCurveTo(W / 2 + 25, footerTop - 48, W / 2 + 52, footerTop + 36, W / 2 + 110, footerTop + 2);
  ctx.bezierCurveTo(W / 2 + 145, footerTop - 14, W / 2 + 172, footerTop + 18, W / 2 + 195, footerTop + 6);
  ctx.stroke();
  ctx.restore();

  ctx.strokeStyle = goldMid;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(W / 2 - 250, footerTop + 68);
  ctx.lineTo(W / 2 + 250, footerTop + 68);
  ctx.stroke();

  ctx.fillStyle = navyDeep;
  ctx.font = '800 32px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Alok Kumar', W / 2, footerTop + 112);

  ctx.fillStyle = '#475569';
  ctx.font = '600 23px "DM Sans", sans-serif';
  ctx.fillText('Founder & Authorized Signatory · ALS AI (Artificial Learning Systems)', W / 2, footerTop + 156);

  ctx.fillStyle = goldDark;
  ctx.font = 'italic 600 25px "Cormorant Garamond", Georgia, serif';
  ctx.fillText('Issued via ALOK ML LAB · Learn. Build. Prove Your Skills.', W / 2, footerTop + 198);

  // Right Block: Working Scannable QR Code
  const qrDataUrl = await generateCertificateQrDataUrl(cert.verificationUrl);
  const qrImg = await loadImage(qrDataUrl);
  const qrSize = 235;
  const qrX = W - 220 - qrSize;
  const qrY = footerTop - 34;

  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(qrX - 14, qrY - 14, qrSize + 28, qrSize + 28);
  ctx.strokeStyle = goldMid;
  ctx.lineWidth = 3;
  ctx.strokeRect(qrX - 14, qrY - 14, qrSize + 28, qrSize + 28);
  ctx.drawImage(qrImg, qrX, qrY, qrSize, qrSize);

  ctx.textAlign = 'center';
  ctx.fillStyle = navyDeep;
  ctx.font = '700 20px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('SCAN TO VERIFY', qrX + qrSize / 2, qrY + qrSize + 36);

  // Bottom verification note
  ctx.fillStyle = '#64748B';
  ctx.font = '500 20px "DM Sans", sans-serif';
  ctx.fillText(
    isDemo
      ? 'SAMPLE – DEMO CERTIFICATE · Status: DEMO – NOT OFFICIALLY VERIFIED · Official ALS AI credentials require 100% coursework & >= 90% exams.'
      : `Verification Status: ${cert.verificationStatus} · ALS AI (Artificial Learning Systems) · ALOK ML LAB · Learn. Build. Prove Your Skills.`,
    W / 2,
    H - 142,
  );

  const imgData = canvas.toDataURL('image/png', 1.0);
  const pdf = new jsPDF({
    orientation: 'landscape',
    unit: 'mm',
    format: 'a4',
    compress: true,
  });
  pdf.addImage(imgData, 'PNG', 0, 0, 297, 210, undefined, 'FAST');
  const safeName = cert.studentName.trim().toLowerCase().replace(/[^a-z0-9]+/g, '-') || 'student';
  const prefix = isDemo ? 'ALS-AI-DEMO' : 'ALS-AI';
  pdf.save(`${prefix}-${safeName}-${cert.certificateId}.pdf`);
}
