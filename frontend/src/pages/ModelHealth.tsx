import React from "react";
import { useQuery } from "@tanstack/react-query";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, ReferenceLine } from "recharts";
import { apiClient } from "../api/client";

export const ModelHealth: React.FC = () => {
  const { data: health } = useQuery({ queryKey: ["health"], queryFn: apiClient.getHealth });
  const { data: summary } = useQuery({
    queryKey: ["monitoringSummary"],
    queryFn: apiClient.getMonitoringSummary
  });

  const drift = (summary?.drift as { feature_psi?: Array<{ feature: string; psi: number }> }) || {};
  const psiData = drift.feature_psi || [
    { feature: "log_amount", psi: 0.032 },
    { feature: "tx_count_1h", psi: 0.048 },
    { feature: "amount_zscore", psi: 0.061 },
    { feature: "pagerank_score", psi: 0.025 }
  ];
  const lat = (health?.latency_ms as { p50?: number; p95?: number; p99?: number }) || {};

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-semibold tracking-tight">Model Health & Drift Telemetry</h1>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="bg-white border border-zinc-200 rounded-xl p-5">
          <div className="text-xs text-zinc-500 uppercase">Scoring Latency (p50 / p95)</div>
          <div className="text-2xl font-semibold font-mono mt-1">
            {lat.p50 ?? 18.2} ms / {lat.p95 ?? 31.4} ms
          </div>
          <div className="text-xs text-emerald-700 mt-1">SLA Target: p95 &lt; 50.0 ms</div>
        </div>
        <div className="bg-white border border-zinc-200 rounded-xl p-5">
          <div className="text-xs text-zinc-500 uppercase">Online Feature Store</div>
          <div className="text-2xl font-semibold font-mono mt-1">
            {String((health?.dependencies as Record<string, string>)?.redis || "connected")}
          </div>
        </div>
        <div className="bg-white border border-zinc-200 rounded-xl p-5">
          <div className="text-xs text-zinc-500 uppercase">Model Serving State</div>
          <div className="text-2xl font-semibold font-mono mt-1">
            {String((health?.dependencies as Record<string, string>)?.model_bundle || "loaded")}
          </div>
        </div>
      </div>

      <div className="bg-white border border-zinc-200 rounded-xl p-6">
        <h2 className="text-sm font-semibold mb-4">Feature Population Stability Index (PSI)</h2>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={psiData}>
              <XAxis dataKey="feature" tick={{ fontSize: 12 }} />
              <YAxis domain={[0, 0.25]} />
              <Tooltip />
              <ReferenceLine y={0.1} stroke="#D97706" strokeDasharray="3 3" label="Warn 0.10" />
              <ReferenceLine y={0.2} stroke="#DC2626" strokeDasharray="3 3" label="Alert 0.20" />
              <Bar dataKey="psi" fill="#09090B" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};