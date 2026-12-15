export type DecisionAction = "approve" | "step_up" | "review" | "block";

export interface LiveFeedEvent {
  transaction_id: string;
  timestamp: number;
  sender_id: string;
  receiver_id: string;
  amount: number;
  channel: string;
  fraud_probability: number;
  action: DecisionAction;
  degraded: boolean;
  latency_ms: number;
}

export interface ReasonCode {
  code: string;
  feature: string;
  description: string;
  direction: "increases_risk" | "decreases_risk";
  weight: number;
  feature_value: number;
}

export interface CaseDetail {
  transaction_id: string;
  timestamp: number;
  sender_id: string;
  receiver_id: string;
  device_id: string;
  amount: number;
  channel: string;
  fraud_probability: number;
  action: DecisionAction;
  model_version: string;
  degraded: boolean;
  latency_ms: number;
  reason_codes: ReasonCode[];
  llm_explanation: string;
  explanation_provider: string;
  ground_truth_label: number | null;
  analyst_id: string | null;
  entity_graph: {
    nodes: Array<{ id: string; type: string; risk: string }>;
    edges: Array<{ source: string; target: string; relation: string }>;
  };
}

export interface ThresholdSimResult {
  t_low: number;
  t_mid: number;
  t_high: number;
  sample_size: number;
  total_cost_inr: number;
  avg_cost_per_tx_inr: number;
  approve_rate: number;
  step_up_rate: number;
  review_rate: number;
  block_rate: number;
  fraud_recall_caught: number;
}