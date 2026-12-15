import React from "react";
import { useQuery } from "@tanstack/react-query";
import { apiClient } from "../api/client";

export const Experiments: React.FC = () => {
  const { data } = useQuery({
    queryKey: ["monitoringSummary"],
    queryFn: apiClient.getMonitoringSummary
  });

  const ablation =
    (data?.ablation as {
      ablation_table?: Array<Record<string, unknown>>;
      imbalance_comparison?: Array<Record<string, unknown>>;
    }) || {};

  const rows = ablation.ablation_table || [];
  const imbRows = ablation.imbalance_comparison || [];

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Ablation & Imbalance Benchmarks</h1>
        <p className="text-sm text-zinc-500">
          Progressive layer contributions evaluated on purged out-of-time test window.
        </p>
      </div>

      <div className="bg-white border border-zinc-200 rounded-xl overflow-hidden">
        <table className="w-full text-left border-collapse text-sm">
          <thead>
            <tr className="border-b border-zinc-200 bg-zinc-50 text-xs uppercase text-zinc-500">
              <th className="py-3 px-4">Run</th>
              <th className="py-3 px-4">Feature Set</th>
              <th className="py-3 px-4">Model</th>
              <th className="py-3 px-4">PR-AUC</th>
              <th className="py-3 px-4">Recall @ 1% FPR</th>
              <th className="py-3 px-4">Total Cost (INR)</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={6} className="py-8 text-center text-zinc-400">
                  Run <code className="font-mono">make evaluate</code> to populate ablation metrics.
                </td>
              </tr>
            ) : (
              rows.map((r, i) => (
                <tr key={i} className="border-b border-zinc-100">
                  <td className="py-3 px-4 font-mono">{String(r.run)}</td>
                  <td className="py-3 px-4">{String(r.features)}</td>
                  <td className="py-3 px-4 font-medium">{String(r.model)}</td>
                  <td className="py-3 px-4 font-mono">{Number(r.pr_auc).toFixed(4)}</td>
                  <td className="py-3 px-4 font-mono">
                    {(Number(r.recall_at_1pct_fpr) * 100).toFixed(2)}%
                  </td>
                  <td className="py-3 px-4 font-mono">
                    ₹{Number(r.rupee_cost_inr).toLocaleString()}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {imbRows.length > 0 && (
        <div className="bg-white border border-zinc-200 rounded-xl overflow-hidden">
          <div className="px-4 py-3 border-b border-zinc-200 font-semibold text-sm">
            Imbalance Handling Strategy Comparison
          </div>
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-zinc-200 bg-zinc-50 text-xs uppercase text-zinc-500">
                <th className="py-3 px-4">Strategy</th>
                <th className="py-3 px-4">PR-AUC</th>
                <th className="py-3 px-4">Recall @ 1% FPR</th>
                <th className="py-3 px-4">Total Cost (INR)</th>
              </tr>
            </thead>
            <tbody>
              {imbRows.map((r, i) => (
                <tr key={i} className="border-b border-zinc-100">
                  <td className="py-3 px-4 font-mono">{String(r.strategy)}</td>
                  <td className="py-3 px-4 font-mono">{Number(r.pr_auc).toFixed(4)}</td>
                  <td className="py-3 px-4 font-mono">
                    {(Number(r.recall_at_1pct_fpr) * 100).toFixed(2)}%
                  </td>
                  <td className="py-3 px-4 font-mono">
                    ₹{Number(r.rupee_cost_inr).toLocaleString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};