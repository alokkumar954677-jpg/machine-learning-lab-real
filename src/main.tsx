import { Component, ErrorInfo, ReactNode, StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import 'katex/dist/katex.min.css';
import App from './App.tsx';
import './index.css';

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

class AppErrorBoundary extends Component<{ children: ReactNode }, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false, message: '' };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || 'An unexpected error occurred in ALOK ML LAB.',
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('ALOK ML LAB Boundary:', error, info.componentStack);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[#08080A] text-slate-100 flex items-center justify-center p-6">
          <div className="max-w-lg w-full rounded-xl bg-[#121216] border border-rose-500/40 p-6 space-y-4">
            <div className="text-xs font-bold uppercase tracking-wider text-rose-400">
              ALS AI · ALOK ML LAB
            </div>
            <h1 className="font-display text-xl font-bold text-white">
              Something went wrong while loading this workspace
            </h1>
            <p className="text-xs text-slate-300 font-mono break-words">{this.state.message}</p>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="px-4 py-2 rounded-lg bg-[#F2542D] hover:bg-[#e04722] text-white text-xs font-semibold cursor-pointer"
            >
              Reload ALOK ML LAB
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <AppErrorBoundary>
      <App />
    </AppErrorBoundary>
  </StrictMode>,
);
