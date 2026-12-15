import React from "react";
import { Activity, ShieldAlert, HeartPulse, Sliders, FlaskConical } from "lucide-react";

export type TabKey = "live" | "case" | "health" | "simulator" | "experiments";

interface LayoutProps {
  activeTab: TabKey;
  onSelectTab: (tab: TabKey) => void;
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{ key: TabKey; label: string; icon: React.ReactNode }> = [
  { key: "live", label: "Live Feed", icon: <Activity className="w-4 h-4" /> },
  { key: "case", label: "Case Detail", icon: <ShieldAlert className="w-4 h-4" /> },
  { key: "health", label: "Model Health", icon: <HeartPulse className="w-4 h-4" /> },
  { key: "simulator", label: "Threshold Simulator", icon: <Sliders className="w-4 h-4" /> },
  { key: "experiments", label: "Experiments", icon: <FlaskConical className="w-4 h-4" /> }
];

export const Layout: React.FC<LayoutProps> = ({ activeTab, onSelectTab, children }) => {
  return (
    <div className="min-h-screen flex flex-col bg-canvas text-ink">
      <header className="border-b border-zinc-200 bg-white/90 backdrop-blur sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <span className="w-3 h-3 rounded-full bg-signal inline-block" />
            <span className="font-semibold tracking-tight text-lg">RiskLens</span>
            <span className="text-xs font-mono px-2 py-0.5 border border-zinc-200 rounded text-zinc-600">
              UPI FRAUD ENGINE
            </span>
          </div>

          <nav className="flex items-center gap-1">
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.key;
              return (
                <button
                  key={item.key}
                  onClick={() => onSelectTab(item.key)}
                  className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-sm font-medium transition ${
                    active
                      ? "bg-ink text-white"
                      : "text-zinc-600 hover:text-ink hover:bg-zinc-100"
                  }`}
                >
                  {item.icon}
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-8">{children}</main>
    </div>
  );
};