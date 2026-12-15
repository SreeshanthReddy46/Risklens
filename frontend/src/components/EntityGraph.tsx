import React from "react";

interface GraphProps {
  graph: {
    nodes: Array<{ id: string; type: string; risk: string }>;
    edges: Array<{ source: string; target: string; relation: string }>;
  };
}

export const EntityGraph: React.FC<GraphProps> = ({ graph }) => {
  const nodes = graph?.nodes || [];
  const edges = graph?.edges || [];

  return (
    <div className="border border-zinc-200 rounded-xl p-4 bg-zinc-50">
      <div className="flex flex-wrap gap-2 mb-3">
        {nodes.map((n) => (
          <span
            key={n.id}
            className={`px-2.5 py-1 rounded-md text-xs font-mono border ${
              n.risk === "focus"
                ? "bg-ink text-white border-ink"
                : n.risk === "linked_peer"
                ? "bg-amber-50 text-amber-900 border-amber-300"
                : "bg-white text-zinc-700 border-zinc-200"
            }`}
          >
            {n.type}: {n.id}
          </span>
        ))}
      </div>
      <div className="space-y-1 text-xs font-mono text-zinc-600">
        {edges.length === 0 ? (
          <span>No shared mule-ring edges observed in local window.</span>
        ) : (
          edges.map((e, i) => (
            <div key={i}>
              {e.source} —[{e.relation}]→ {e.target}
            </div>
          ))
        )}
      </div>
    </div>
  );
};