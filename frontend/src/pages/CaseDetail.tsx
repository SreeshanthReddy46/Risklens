import React, { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "../api/client";
import { ShapWaterfall } from "../components/ShapWaterfall";
import { EntityGraph } from "../components/EntityGraph";

export const CaseDetail: React.FC<{ selectedTxId: string | null }> = ({ selectedTxId }) => {
  const queryClient = useQueryClient();
  const [manualId, setManualId] = useState(selectedTxId || "");
  const activeId = selectedTxId || manualId;

  const { data: cases } = useQuery({
    queryKey: ["cases"],
    queryFn: () => apiClient.getCases("all")
  });

  const { data: detail, isLoading } = useQuery({
    queryKey: ["caseDetail", activeId],
    queryFn: () => apiClient.getCaseDetail(activeId),
    enabled: Boolean(activeId)
  });

  const labelMutation = useMutation({
    mutationFn: (label: 0 | 1) => apiClient.labelCase(activeId, label, "Reviewed in analyst console"),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["caseDetail", activeId] });
      queryClient.invalidateQueries({ queryKey: ["cases"] });
    }
  });

  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
      <div className="bg-white border border-zinc-200 rounded-xl p-4 space-y-3 h-fit">
        <h2 className="font-semibold text-sm uppercase tracking-wider text-zinc-500">Recent Cases</h2>
        <div className="space-y-1.5 max-h-[540px] overflow-y-auto">
          {(cases || []).map((c) => (
            <button
              key={c.transaction_id}
              onClick={() => setManualId(c.transaction_id)}
              className={`w-full text-left p-2.5 rounded-lg border text-xs flex justify-between items-center ${
                activeId === c.transaction_id
                  ? "bg-ink text-white border-ink"
                  : "bg-zinc-50 hover:bg-zinc-100 border-zinc-200"
              }`}
            >
              <span className="font-mono">{c.transaction_id}</span>
              <span className="font-semibold">{(c.fraud_probability * 100).toFixed(1)}%</span>
            </button>
          ))}
        </div>
      </div>

      <div className="lg:col-span-2 bg-white border border-zinc-200 rounded-xl p-6 space-y-6">
        {!activeId ? (
          <p className="text-sm text-zinc-500">Select a transaction from the queue or Live Feed to inspect.</p>
        ) : isLoading || !detail ? (
          <p className="text-sm text-zinc-500">Loading case telemetry and SHAP attributions...</p>
        ) : (
          <>
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-zinc-200 pb-4">
              <div>
                <h1 className="text-xl font-semibold font-mono">{detail.transaction_id}</h1>
                <p className="text-xs text-zinc-500">
                  Amount: ₹{detail.amount.toLocaleString()} · Channel: {detail.channel} · Score:{" "}
                  {(detail.fraud_probability * 100).toFixed(2)}%
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => labelMutation.mutate(1)}
                  className="px-4 py-2 rounded-lg bg-red-600 text-white text-xs font-semibold hover:bg-red-700"
                >
                  Mark Fraud (1)
                </button>
                <button
                  onClick={() => labelMutation.mutate(0)}
                  className="px-4 py-2 rounded-lg bg-signal text-white text-xs font-semibold hover:opacity-90"
                >
                  Mark Legit (0)
                </button>
              </div>
            </div>

            <div className="p-4 rounded-xl bg-zinc-50 border border-zinc-200 space-y-1">
              <div className="text-xs font-mono uppercase text-zinc-400">
                Analyst Narrative ({detail.explanation_provider})
              </div>
              <p className="text-sm leading-relaxed text-zinc-800">{detail.llm_explanation}</p>
            </div>

            <div className="space-y-2">
              <h3 className="text-sm font-semibold">Top SHAP Reason Codes</h3>
              <ShapWaterfall reasons={detail.reason_codes} />
            </div>

            <div className="space-y-2">
              <h3 className="text-sm font-semibold">Entity & Mule-Ring Neighbourhood</h3>
              <EntityGraph graph={detail.entity_graph} />
            </div>
          </>
        )}
      </div>
    </div>
  );
};