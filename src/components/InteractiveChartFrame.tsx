import { Download, Maximize2, RotateCcw, X, ZoomIn, ZoomOut } from 'lucide-react';
import React, { useEffect, useRef, useState } from 'react';

interface LegendItem {
  label: string;
  color: string;
}

interface InteractiveChartFrameProps {
  title: string;
  subtitle?: string;
  controls?: React.ReactNode;
  legend?: LegendItem[];
  fileNameSlug?: string;
  largeTypography?: boolean;
  className?: string;
  children: React.ReactNode;
}

export function InteractiveChartFrame({
  title,
  subtitle,
  controls,
  legend,
  fileNameSlug,
  largeTypography = false,
  className = '',
  children,
}: InteractiveChartFrameProps) {
  const [zoom, setZoom] = useState(1);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const bodyRef = useRef<HTMLDivElement>(null);
  const modalBodyRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!isFullscreen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setIsFullscreen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isFullscreen]);

  const handleDownloadPng = async () => {
    const container = (isFullscreen ? modalBodyRef.current : bodyRef.current) ?? bodyRef.current;
    if (!container) return;
    const svgEl = container.querySelector('svg');
    if (!svgEl) return;

    setDownloading(true);
    try {
      const clone = svgEl.cloneNode(true) as SVGSVGElement;
      clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
      const vb = svgEl.viewBox?.baseVal;
      const srcW = vb && vb.width > 0 ? vb.width : svgEl.clientWidth || 600;
      const srcH = vb && vb.height > 0 ? vb.height : svgEl.clientHeight || 340;
      const scale = Math.max(2, Math.ceil(1100 / Math.max(1, srcW)));
      const outW = Math.round(srcW * scale);
      const headerH = 56;
      const outH = Math.round(srcH * scale) + headerH;

      clone.setAttribute('width', String(outW));
      clone.setAttribute('height', String(Math.round(srcH * scale)));

      const serialized = new XMLSerializer().serializeToString(clone);
      const svgBlob = new Blob([serialized], { type: 'image/svg+xml;charset=utf-8' });
      const url = URL.createObjectURL(svgBlob);

      await new Promise<void>((resolve, reject) => {
        const img = new Image();
        img.onload = () => {
          const canvas = document.createElement('canvas');
          canvas.width = outW;
          canvas.height = outH;
          const ctx = canvas.getContext('2d');
          if (!ctx) {
            URL.revokeObjectURL(url);
            resolve();
            return;
          }
          ctx.fillStyle = '#08080A';
          ctx.fillRect(0, 0, outW, outH);
          ctx.fillStyle = '#FFFFFF';
          ctx.font = 'bold 20px system-ui, -apple-system, sans-serif';
          ctx.fillText(title, 24, 34);
          ctx.drawImage(img, 0, headerH, outW, Math.round(srcH * scale));
          URL.revokeObjectURL(url);

          const pngUrl = canvas.toDataURL('image/png');
          const a = document.createElement('a');
          const slug =
            fileNameSlug ||
            title
              .toLowerCase()
              .replace(/[^a-z0-9]+/g, '_')
              .replace(/^_|_$/g, '');
          a.href = pngUrl;
          a.download = `${slug || 'alok_ml_chart'}.png`;
          document.body.appendChild(a);
          a.click();
          document.body.removeChild(a);
          resolve();
        };
        img.onerror = () => {
          URL.revokeObjectURL(url);
          reject(new Error('SVG PNG export failed'));
        };
        img.src = url;
      });
    } catch {
      // Non-fatal fallback
    } finally {
      setDownloading(false);
    }
  };

  const renderToolbar = (inModal = false) => (
    <div className="flex items-center gap-1 shrink-0">
      <button
        type="button"
        onClick={() => setZoom((z) => Math.max(0.75, Number((z - 0.25).toFixed(2))))}
        title="Zoom Out"
        aria-label="Zoom Out"
        className="p-1.5 rounded bg-[#121216] border border-white/10 text-slate-300 hover:text-white hover:border-white/25 cursor-pointer"
      >
        <ZoomOut className="w-3.5 h-3.5" />
      </button>
      <span className={`px-1.5 font-mono tabular-nums text-slate-400 ${largeTypography ? 'text-xs md:text-sm' : 'text-[11px]'}`}>
        {Math.round(zoom * 100)}%
      </span>
      <button
        type="button"
        onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))}
        title="Zoom In"
        aria-label="Zoom In"
        className="p-1.5 rounded bg-[#121216] border border-white/10 text-slate-300 hover:text-white hover:border-white/25 cursor-pointer"
      >
        <ZoomIn className="w-3.5 h-3.5" />
      </button>
      <button
        type="button"
        onClick={() => setZoom(1)}
        title="Reset View"
        aria-label="Reset View"
        className="p-1.5 rounded bg-[#121216] border border-white/10 text-slate-300 hover:text-white hover:border-white/25 cursor-pointer"
      >
        <RotateCcw className="w-3.5 h-3.5" />
      </button>
      <button
        type="button"
        onClick={handleDownloadPng}
        disabled={downloading}
        title="Download Chart as PNG"
        aria-label="Download Chart as PNG"
        className="p-1.5 rounded bg-[#121216] border border-white/10 text-slate-300 hover:text-emerald-300 hover:border-emerald-500/40 cursor-pointer disabled:opacity-50"
      >
        <Download className="w-3.5 h-3.5" />
      </button>
      {!inModal ? (
        <button
          type="button"
          onClick={() => setIsFullscreen(true)}
          title="Open Full Screen"
          aria-label="Open Full Screen"
          className="p-1.5 rounded bg-[#121216] border border-white/10 text-slate-300 hover:text-[#F2542D] hover:border-[#F2542D]/40 cursor-pointer"
        >
          <Maximize2 className="w-3.5 h-3.5" />
        </button>
      ) : (
        <button
          type="button"
          onClick={() => setIsFullscreen(false)}
          title="Close Full Screen"
          aria-label="Close Full Screen"
          className="p-1.5 rounded bg-[#F2542D] text-white hover:bg-[#e04722] cursor-pointer"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      )}
    </div>
  );

  return (
    <>
      <div className={`p-4 rounded-xl bg-[#08080A] border border-white/10 space-y-3 ${className}`}>
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div className="min-w-0 space-y-0.5">
            <h3 className={`font-bold text-white truncate ${largeTypography ? 'text-base md:text-lg' : 'text-sm'}`}>{title}</h3>
            {subtitle && (
              <p className={`text-slate-300 ${largeTypography ? 'text-sm md:text-[15px]' : 'text-[11px] text-slate-400'}`}>
                {subtitle}
              </p>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {controls}
            {renderToolbar(false)}
          </div>
        </div>

        {legend && legend.length > 0 && (
          <div className={`flex flex-wrap items-center gap-3 text-slate-300 ${largeTypography ? 'text-sm md:text-[15px]' : 'text-[11px]'}`}>
            {legend.map((item) => (
              <span key={item.label} className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm inline-block" style={{ backgroundColor: item.color }} />
                <span>{item.label}</span>
              </span>
            ))}
          </div>
        )}

        <div className="overflow-auto rounded-lg">
          <div
            ref={bodyRef}
            style={{
              width: zoom === 1 ? '100%' : `${Math.round(zoom * 100)}%`,
              transition: 'width 150ms ease',
            }}
          >
            {children}
          </div>
        </div>
      </div>

      {isFullscreen && (
        <div
          className="fixed inset-0 z-50 bg-black/85 backdrop-blur-sm flex items-center justify-center p-4 sm:p-6"
          onClick={() => setIsFullscreen(false)}
        >
          <div
            className="w-full max-w-6xl max-h-[92vh] overflow-y-auto p-5 sm:p-6 rounded-2xl bg-[#08080A] border border-white/20 space-y-4 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex flex-wrap items-start justify-between gap-3 border-b border-white/10 pb-3">
              <div>
                <h3 className="font-display text-xl font-bold text-white">{title}</h3>
                {subtitle && <p className="text-sm md:text-base text-slate-300 mt-0.5">{subtitle}</p>}
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {controls}
                {renderToolbar(true)}
              </div>
            </div>

            {legend && legend.length > 0 && (
              <div className="flex flex-wrap items-center gap-4 text-sm md:text-[15px] text-slate-300">
                {legend.map((item) => (
                  <span key={item.label} className="inline-flex items-center gap-1.5">
                    <span className="w-3 h-3 rounded-sm inline-block" style={{ backgroundColor: item.color }} />
                    <span>{item.label}</span>
                  </span>
                ))}
              </div>
            )}

            <div className="overflow-auto rounded-xl">
              <div
                ref={modalBodyRef}
                style={{
                  width: zoom === 1 ? '100%' : `${Math.round(zoom * 100)}%`,
                }}
              >
                {children}
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
