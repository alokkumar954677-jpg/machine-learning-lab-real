import { InteractiveVisualLab } from '../components/InteractiveVisualLab';
import { VisualLabId } from '../types';

interface VisualLabPageProps {
  initialLabId?: VisualLabId;
}

export function VisualLabPage({ initialLabId = 'linear-regression' }: VisualLabPageProps) {
  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      <div className="border-b border-slate-800 pb-4 space-y-1">
        <div className="text-xs text-sky-400 font-medium">Interactive Algorithm Visual Lab</div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold text-white">
          See Every Algorithm Compute Step by Step
        </h1>
        <p className="text-sm text-slate-300 max-w-3xl">
          Every simulator below runs live classical ML mathematics in real time. Adjust hyperparameters, play or step
          through iterations, and inspect intermediate numbers alongside the graph.
        </p>
      </div>

      <InteractiveVisualLab initialLabId={initialLabId} />
    </div>
  );
}
