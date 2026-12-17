import { Menu, X } from 'lucide-react';
import { useState } from 'react';
import { AppRoute } from '../types';

interface NavbarProps {
  currentRoute: AppRoute;
  isAdminVerified?: boolean;
  onNavigate: (route: AppRoute) => void;
}

const NAV_LINKS: { route: AppRoute; label: string }[] = [
  { route: 'curriculum', label: 'Curriculum' },
  { route: 'math', label: 'Mathematics' },
  { route: 'algorithms', label: 'Algorithms' },
  { route: 'visual-lab', label: 'Visual Lab' },
  { route: 'dataset-lab', label: 'Dataset Lab' },
];

export function Navbar({ currentRoute, isAdminVerified = false, onNavigate }: NavbarProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const handleNav = (route: AppRoute) => {
    onNavigate(route);
    setMobileOpen(false);
  };

  return (
    <header className="sticky top-0 z-40 bg-[#08080A]/92 backdrop-blur-md border-b border-zinc-800/80">
      <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-8">
        {/* Zone 1: Single-line Brand Wordmark */}
        <button
          type="button"
          onClick={() => handleNav('home')}
          className="text-left font-display text-lg font-extrabold tracking-tight text-white hover:text-[#F2542D] transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#F2542D] rounded px-1 flex items-center gap-2.5"
        >
          <span className="inline-flex items-center justify-center w-6 h-6 rounded-md bg-[#F2542D] text-[#08080A] font-mono text-xs font-black">
            A
          </span>
          <span>ALOK ML LAB</span>
        </button>

        {/* Zone 2: 5 concise single-line text nav links */}
        <nav className="hidden md:flex items-center gap-6" aria-label="Primary Navigation">
          {NAV_LINKS.map((link) => {
            const active = currentRoute === link.route;
            return (
              <button
                key={link.route}
                type="button"
                onClick={() => handleNav(link.route)}
                className={`text-sm font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer pb-0.5 border-b-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#F2542D] rounded-t ${
                  active
                    ? 'text-[#F2542D] border-[#F2542D]'
                    : 'text-zinc-300 border-transparent hover:text-white hover:border-zinc-600'
                }`}
              >
                {link.label}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: 1 Primary CTA */}
        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => handleNav('practice')}
            className={`hidden sm:inline-flex items-center justify-center px-4 py-2 text-xs font-semibold rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#F2542D] ${
              currentRoute === 'practice'
                ? 'bg-white text-[#08080A]'
                : 'bg-[#F2542D] hover:bg-[#FF6B47] text-white'
            }`}
          >
            Practice & Progress
          </button>

          <button
            type="button"
            onClick={() => setMobileOpen((v) => !v)}
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            className="md:hidden inline-flex items-center justify-center p-2 rounded-lg text-zinc-300 hover:text-white hover:bg-zinc-800/80 min-w-[44px] min-h-[44px] cursor-pointer"
          >
            {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </div>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="md:hidden border-t border-zinc-800 bg-[#121216] px-4 py-3 space-y-1">
          {NAV_LINKS.map((link) => (
            <button
              key={link.route}
              type="button"
              onClick={() => handleNav(link.route)}
              className={`w-full text-left px-3 py-2.5 rounded-lg text-sm font-medium transition-colors cursor-pointer ${
                currentRoute === link.route
                  ? 'bg-[#F2542D]/15 text-[#F2542D]'
                  : 'text-zinc-300 hover:bg-zinc-800/60 hover:text-white'
              }`}
            >
              {link.label}
            </button>
          ))}
          <button
            type="button"
            onClick={() => handleNav('final-dashboard')}
            className={`w-full text-left px-3 py-2.5 rounded-lg text-sm font-medium transition-colors cursor-pointer ${
              currentRoute === 'final-dashboard'
                ? 'bg-[#F2542D]/15 text-[#F2542D]'
                : 'text-zinc-300 hover:bg-zinc-800/60 hover:text-white'
            }`}
          >
            Final ML Dashboard
          </button>
          <button
            type="button"
            onClick={() => handleNav('evaluation')}
            className={`w-full text-left px-3 py-2.5 rounded-lg text-sm font-medium transition-colors cursor-pointer ${
              currentRoute === 'evaluation'
                ? 'bg-[#F2542D]/15 text-[#F2542D]'
                : 'text-zinc-300 hover:bg-zinc-800/60 hover:text-white'
            }`}
          >
            Model Evaluation
          </button>
          <button
            type="button"
            onClick={() => handleNav('achievements')}
            className={`w-full text-left px-3 py-2.5 rounded-lg text-sm font-medium transition-colors cursor-pointer ${
              currentRoute === 'achievements'
                ? 'bg-[#C59B43]/20 text-[#D4AF37]'
                : 'text-zinc-300 hover:bg-zinc-800/60 hover:text-white'
            }`}
          >
            Achievements &amp; Certificates
          </button>
          {isAdminVerified && (
            <button
              type="button"
              onClick={() => handleNav('admin')}
              className={`w-full text-left px-3 py-2.5 rounded-lg text-sm font-medium transition-colors cursor-pointer ${
                currentRoute === 'admin'
                  ? 'bg-[#C8A046]/25 text-[#E2C068]'
                  : 'text-[#E2C068] hover:bg-zinc-800/60'
              }`}
            >
              Admin Dashboard
            </button>
          )}
          <button
            type="button"
            onClick={() => handleNav('verify')}
            className={`w-full text-left px-3 py-2.5 rounded-lg text-sm font-medium transition-colors cursor-pointer ${
              currentRoute === 'verify'
                ? 'bg-emerald-500/15 text-emerald-300'
                : 'text-zinc-300 hover:bg-zinc-800/60 hover:text-white'
            }`}
          >
            Verify Certificate
          </button>
          <button
            type="button"
            onClick={() => handleNav('practice')}
            className="w-full text-center mt-2 px-4 py-2.5 rounded-lg text-sm font-semibold bg-[#F2542D] text-white cursor-pointer"
          >
            Practice &amp; Progress
          </button>
        </div>
      )}
    </header>
  );
}
