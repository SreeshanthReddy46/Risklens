import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiClient } from "../api/client";

export const ThresholdSimulator: React.FC = () => {
  const [tLow, setTLow] = useState(0.08);
  const [tMid, setTMid] = useState(0.34);
  const [tHigh, setTHigh] = useState(0.72);

  const { data } = useQuery({
    queryKey: ["simulate", tLow, tMid, tHigh],
    queryFn: () => apiClient.simulateThresholds(tLow, tMid, tHigh)
  });

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Rupee Cost Threshold Simulator</h1>
        <p className="text-sm text-zinc-500">
          Adjust decision boundaries to inspect expected INR loss, fraud recall, and analyst queue load.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 bg-white border border-zinc-200 rounded-xl p-6">
        <div>
          <label className="text-xs font-semibold uppercase text-zinc-500">
            t_low (Step-Up Boundary): {tLow.toFixed(2)}
          </label>
          <input
            type="range"
            min="0.02"
            max="0.30"
            step="0.01"
            value={tLow}
            onChange={(e) => setTLow(Math.min(Number(e.target.value), tMid - 0.02))}
            className="w-full mt-2 accent-ink"
          />
        </div>
        <div>
          <label className="text-xs font-semibold uppercase text-zinc-500">
            t_mid (Manual Review Boundary): {tMid.toFixed(2)}
          </label>
          <input
            type="range"
            min="0.15"
            max="0.65"
            step="0.01"
            value={tMid}
            onChange={(e) =>
              setTMid(Math.max(tLow + 0.02, Math.min(Number(e.target.value), tHigh - 0.02)))
            }
            className="w-full mt-2 accent-ink"
          />
        </div>
        <div>
          <label className="text-xs font-semibold uppercase text-zinc-500">
            t_high (Auto-Block Boundary): {tHigh.toFixed(2)}
          </label>
          <input
            type="range"
            min="0.50"
            max="0.95"
            step="0.01"
            value={tHigh}
            onChange={(e) => setTHigh(Math.max(Number(e.target.value), tMid + 0.02))}
            className="w-full mt-2 accent-ink"
          />
        </div>
      </div>

      {data && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="bg-white border border-zinc-200 rounded-xl p-5">
            <div className="text-xs text-zinc-500">Total Portfolio Cost</div>
            <div className="text-2xl font-semibold font-mono mt-1">
              ₹{data.total_cost_inr.toLocaleString()}
            </div>
          </div>
          <div className="bg-white border border-zinc-200 rounded-xl p-5">
            <div className="text-xs text-zinc-500">Effective Fraud Recall</div>
            <div className="text-2xl font-semibold font-mono mt-1 text-emerald-700">
              {(data.fraud_recall_caught * 100).toFixed(1)}%
            </div>
          </div>
          <div className="bg-white border border-zinc-200 rounded-xl p-5">
            <div className="text-xs text-zinc-500">Analyst Review Load</div>
            <div className="text-2xl font-semibold font-mono mt-1">
              {(data.review_rate * 100).toFixed(2)}%
            </div>
          </div>
          <div className="bg-white border border-zinc-200 rounded-xl p-5">
            <div className="text-xs text-zinc-500">Auto-Block Rate</div>
            <div className="text-2xl font-semibold font-mono mt-1">
              {(data.block_rate * 100).toFixed(2)}%
            </div>
          </div>
        </div>
      )}
    </div>
  );
};