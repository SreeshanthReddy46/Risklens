import React, { useState } from "react";
import { useLiveFeed } from "../hooks/useLiveFeed";
import type { DecisionAction } from "../types";

const BADGE_STYLES: Record<DecisionAction, string> = {
  approve: "bg-emerald-50 text-emerald-800 border-emerald-200",
  step_up: "bg-amber-50 text-amber-800 border-amber-200",
  review: "bg-orange-50 text-orange-800 border-orange-200",
  block: "bg-red-50 text-red-800 border-red-200"
};

export const LiveFeed: React.FC<{ onInspectCase: (txId: string) => void }> = ({ onInspectCase }) => {
  const { events, connected } = useLiveFeed();
  const [filter, setFilter] = useState<string>("all");

  const filtered = filter === "all" ? events : events.filter((e) => e.action === filter);

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Real-Time Scoring Feed</h1>
          <p className="text-sm text-zinc-500">
            Live Server-Sent Events stream from <code className="font-mono">/v1/score</code>
          </p>
        </div>
        <div className="flex items-center gap-3">
          <span
            className={`text-xs font-mono px-2.5 py-1 rounded-full border ${
              connected ? "bg-emerald-50 text-emerald-700 border-emerald-200" : "bg-zinc-100 text-zinc-500"
            }`}
          >
            {connected ? "SSE CONNECTED" : "WAITING FOR STREAM"}
          </span>
          {(["all", "approve", "step_up", "review", "block"] as const).map((act) => (
            <button
              key={act}
              onClick={() => setFilter(act)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium border ${
                filter === act ? "bg-ink text-white border-ink" : "bg-white text-zinc-700 border-zinc-200"
              }`}
            >
              {act.toUpperCase()}
            </button>
          ))}
        </div>
      </div>

      <div className="bg-white border border-zinc-200 rounded-xl overflow-hidden">
        <table className="w-full text-left border-collapse text-sm">
          <thead>
            <tr className="border-b border-zinc-200 bg-zinc-50 text-xs uppercase text-zinc-500">
              <th className="py-3 px-4">Transaction ID</th>
              <th className="py-3 px-4">Sender</th>
              <th className="py-3 px-4">Amount (INR)</th>
              <th className="py-3 px-4">Fraud Prob</th>
              <th className="py-3 px-4">Action</th>
              <th className="py-3 px-4">Latency</th>
              <th className="py-3 px-4"></th>
            </tr>
          </thead>
          <tbody>
            {filtered.length === 0 ? (
              <tr>
                <td colSpan={7} className="py-12 text-center text-zinc-400">
                  No transactions streamed yet. Run <code className="font-mono">make replay</code> to stream traffic.
                </td>
              </tr>
            ) : (
              filtered.map((ev) => (
                <tr key={ev.transaction_id} className="border-b border-zinc-100 hover:bg-zinc-50">
                  <td className="py-3 px-4 font-mono text-xs">{ev.transaction_id}</td>
                  <td className="py-3 px-4 font-mono text-xs text-zinc-600">{ev.sender_id}</td>
                  <td className="py-3 px-4 font-medium">₹{ev.amount.toLocaleString()}</td>
                  <td className="py-3 px-4 font-mono">{(ev.fraud_probability * 100).toFixed(2)}%</td>
                  <td className="py-3 px-4">
                    <span className={`px-2 py-0.5 rounded border text-xs font-semibold ${BADGE_STYLES[ev.action]}`}>
                      {ev.action.toUpperCase()}
                    </span>
                  </td>
                  <td className="py-3 px-4 font-mono text-xs text-zinc-500">{ev.latency_ms.toFixed(1)} ms</td>
                  <td className="py-3 px-4 text-right">
                    <button
                      onClick={() => onInspectCase(ev.transaction_id)}
                      className="text-xs font-medium underline hover:text-signal"
                    >
                      Inspect
                    </button>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};