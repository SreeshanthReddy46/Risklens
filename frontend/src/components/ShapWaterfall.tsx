import React from "react";
import type { ReasonCode } from "../types";

export const ShapWaterfall: React.FC<{ reasons: ReasonCode[] }> = ({ reasons }) => {
  if (!reasons || reasons.length === 0) {
    return <p className="text-sm text-zinc-500">No SHAP attributions available.</p>;
  }
  const maxAbs = Math.max(...reasons.map((r) => Math.abs(r.weight)), 0.01);

  return (
    <div className="space-y-3">
      {reasons.map((r) => {
        const pct = Math.min(100, Math.round((Math.abs(r.weight) / maxAbs) * 100));
        const isRisk = r.direction === "increases_risk";
        return (
          <div key={r.code} className="space-y-1">
            <div className="flex justify-between text-xs">
              <span className="font-medium text-ink">
                {r.description}{" "}
                <span className="font-mono text-zinc-400">({r.feature}={r.feature_value})</span>
              </span>
              <span className={`font-mono font-semibold ${isRisk ? "text-red-600" : "text-emerald-700"}`}>
                {r.weight >= 0 ? `+${r.weight.toFixed(4)}` : r.weight.toFixed(4)}
              </span>
            </div>
            <div className="w-full h-2 bg-zinc-100 rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full ${isRisk ? "bg-red-500" : "bg-signal"}`}
                style={{ width: `${pct}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
};