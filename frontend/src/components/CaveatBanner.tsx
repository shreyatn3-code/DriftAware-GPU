import { AlertTriangle, Info, ShieldAlert } from 'lucide-react';

interface CaveatBannerProps {
  title: string;
  message: string;
  severity?: 'info' | 'warning' | 'limitation';
}

const SEVERITY_STYLES = {
  info: {
    box: 'border-cyan-500/30 bg-cyan-500/5 text-cyan-200',
    icon: Info,
    iconColor: 'text-cyan-400',
  },
  warning: {
    box: 'border-amber-500/30 bg-amber-500/5 text-amber-100',
    icon: AlertTriangle,
    iconColor: 'text-amber-400',
  },
  limitation: {
    box: 'border-rose-500/30 bg-rose-500/5 text-rose-100',
    icon: ShieldAlert,
    iconColor: 'text-rose-400',
  },
};

export function CaveatBanner({
  title,
  message,
  severity = 'warning',
}: CaveatBannerProps) {
  const cfg = SEVERITY_STYLES[severity];
  const Icon = cfg.icon;
  return (
    <div className={`flex items-start gap-3 rounded-xl border p-3.5 text-xs ${cfg.box}`}>
      <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${cfg.iconColor}`} />
      <div>
        <div className="font-semibold tracking-tight">{title}</div>
        <p className="mt-0.5 leading-relaxed opacity-90">{message}</p>
      </div>
    </div>
  );
}
