import { Search, X } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { AppRoute, SearchItem } from '../types';
import { MathFormula } from './MathFormula';

interface GlobalSearchModalProps {
  isOpen: boolean;
  onClose: () => void;
  items: SearchItem[];
  onSelect: (route: AppRoute, targetId?: string) => void;
}

export function GlobalSearchModal({ isOpen, onClose, items, onSelect }: GlobalSearchModalProps) {
  const [query, setQuery] = useState('');
  const [categoryFilter, setCategoryFilter] = useState<string>('All');

  useEffect(() => {
    if (!isOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isOpen, onClose]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return items
      .filter((item) => categoryFilter === 'All' || item.category === categoryFilter)
      .filter((item) => {
        if (!q) return true;
        return (
          item.title.toLowerCase().includes(q) ||
          item.subtitle.toLowerCase().includes(q) ||
          item.category.toLowerCase().includes(q)
        );
      })
      .slice(0, 30);
  }, [items, query, categoryFilter]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 bg-slate-950/75 backdrop-blur-sm flex items-start justify-center pt-16 px-4">
      <div className="w-full max-w-2xl bg-[#0F172A] border border-slate-700/80 rounded-xl shadow-2xl overflow-hidden">
        <div className="flex items-center gap-3 px-4 py-3 border-b border-slate-800">
          <Search className="w-4 h-4 text-sky-400 shrink-0" />
          <input
            type="text"
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search algorithms, math formulas, Python libraries, glossary terms..."
            className="w-full bg-transparent text-sm text-white placeholder-slate-400 focus:outline-none"
          />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close search"
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 px-4 py-2 border-b border-slate-800/80 bg-[#0B1222]">
          {['All', 'Algorithm', 'Mathematics', 'Lesson', 'Formula', 'Glossary', 'Visual Lab'].map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => setCategoryFilter(cat)}
              className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                categoryFilter === cat
                  ? 'bg-sky-500 text-slate-950 font-semibold'
                  : 'text-slate-300 hover:bg-slate-800'
              }`}
            >
              {cat}
            </button>
          ))}
        </div>

        <div className="max-h-96 overflow-y-auto divide-y divide-slate-800/70">
          {filtered.length === 0 ? (
            <div className="p-8 text-center text-sm text-slate-400">
              No matching topics or formulas found for "{query}".
            </div>
          ) : (
            filtered.map((item) => (
              <button
                key={`${item.category}-${item.id}`}
                type="button"
                onClick={() => {
                  onSelect(item.route, item.targetId);
                  onClose();
                }}
                className="w-full text-left px-4 py-3 hover:bg-slate-800/60 transition-colors flex items-center justify-between gap-4 cursor-pointer"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2 text-xs text-sky-400 mb-0.5">
                    <span>{item.category}</span>
                    <span aria-hidden="true">·</span>
                    <span className="text-slate-400 truncate">{item.subtitle}</span>
                  </div>
                  <div className="text-sm font-semibold text-white truncate">{item.title}</div>
                </div>
                {item.formulaLatex && (
                  <div className="shrink-0 text-xs text-slate-300 hidden sm:block">
                    <MathFormula latex={item.formulaLatex} />
                  </div>
                )}
              </button>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
