import type { CaseDetail, ThresholdSimResult } from "../types";

export const API_BASE =
  (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE_URL ||
  "http://localhost:8000";

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init
  });
  if (!res.ok) {
    throw new Error(`API error ${res.status}: ${await res.text()}`);
  }
  return res.json() as Promise<T>;
}

export const apiClient = {
  getCases: (action = "all") => fetchJson<CaseDetail[]>(`/v1/cases?action=${action}&limit=100`),
  getCaseDetail: (txId: string) => fetchJson<CaseDetail>(`/v1/cases/${encodeURIComponent(txId)}`),
  labelCase: (txId: string, label: 0 | 1, notes = "") =>
    fetchJson<CaseDetail>(`/v1/cases/${encodeURIComponent(txId)}/label`, {
      method: "POST",
      body: JSON.stringify({ label, analyst_id: "analyst_console", notes })
    }),
  getModelInfo: () => fetchJson<Record<string, unknown>>("/v1/model/info"),
  getHealth: () => fetchJson<Record<string, unknown>>("/v1/health"),
  getMonitoringSummary: () => fetchJson<Record<string, unknown>>("/v1/monitoring/summary"),
  simulateThresholds: (t_low: number, t_mid: number, t_high: number) =>
    fetchJson<ThresholdSimResult>("/v1/simulate/threshold", {
      method: "POST",
      body: JSON.stringify({ t_low, t_mid, t_high })
    })
};