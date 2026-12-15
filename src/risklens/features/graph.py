from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd


@dataclass
class TransactionGraphBuilder:
    """
    Point-in-time progressive entity/device/receiver interaction graph.
    In batch mode, builds cumulative interaction degrees & mule-ring sharing metrics strictly
    prior to each transaction timestamp, and exports node state for online Redis seeding.
    """

    sender_out_degree: dict[str, int] = field(default_factory=dict)
    receiver_in_degree: dict[str, int] = field(default_factory=dict)
    pagerank_map: dict[str, float] = field(default_factory=dict)
    component_size_map: dict[str, int] = field(default_factory=dict)
    device_entities: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    receiver_entities: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))

    def fit_snapshot(self, train_df: pd.DataFrame) -> TransactionGraphBuilder:
        """Compute structural PageRank & connected component sizes on training graph only."""
        g = nx.DiGraph()
        for s, r, amt in zip(
            train_df["sender_id"].astype(str),
            train_df["receiver_id"].astype(str),
            train_df["amount"].astype(float),
            strict=False,
        ):
            if g.has_edge(s, r):
                g[s][r]["weight"] += amt
            else:
                g.add_edge(s, r, weight=amt)

        if len(g) > 0:
            self.pagerank_map = nx.pagerank(g, alpha=0.85, max_iter=50)
            undirected = g.to_undirected()
            for comp in nx.connected_components(undirected):
                comp_len = len(comp)
                for node in comp:
                    self.component_size_map[node] = comp_len
        return self

    def transform_point_in_time(
        self, df: pd.DataFrame, reset_dynamic_state: bool = True
    ) -> pd.DataFrame:
        """
        Compute strict point-in-time graph features row-by-row in chronological order.
        When `reset_dynamic_state=False`, continues accumulating from prior split (e.g. train -> val).
        """
        if reset_dynamic_state:
            self.sender_out_degree = defaultdict(int)
            self.receiver_in_degree = defaultdict(int)
            self.device_entities = defaultdict(set)
            self.receiver_entities = defaultdict(set)

        n = len(df)
        s_out = np.zeros(n, dtype=np.float64)
        r_in = np.zeros(n, dtype=np.float64)
        pr = np.zeros(n, dtype=np.float64)
        comp_sz = np.ones(n, dtype=np.float64)
        shared_dev = np.zeros(n, dtype=np.float64)
        shared_rcv = np.zeros(n, dtype=np.float64)

        senders = df["sender_id"].astype(str).to_numpy()
        receivers = df["receiver_id"].astype(str).to_numpy()
        devices = df["device_id"].astype(str).to_numpy()

        default_pr = 1.0 / max(1, len(self.pagerank_map))

        for i in range(n):
            s = senders[i]
            r = receivers[i]
            d = devices[i]

            s_out[i] = float(self.sender_out_degree.get(s, 0))
            r_in[i] = float(self.receiver_in_degree.get(r, 0))
            pr[i] = float(self.pagerank_map.get(s, default_pr))
            comp_sz[i] = float(self.component_size_map.get(s, 1))
            shared_dev[i] = float(len(self.device_entities[d] - {s}))
            shared_rcv[i] = float(len(self.receiver_entities[r] - {s}))

            # Update state AFTER reading features for current transaction
            self.sender_out_degree[s] = self.sender_out_degree.get(s, 0) + 1
            self.receiver_in_degree[r] = self.receiver_in_degree.get(r, 0) + 1
            self.device_entities[d].add(s)
            self.receiver_entities[r].add(s)

        out = df.copy()
        out["sender_out_degree"] = s_out
        out["receiver_in_degree"] = r_in
        out["pagerank_score"] = pr
        out["component_size"] = comp_sz
        out["shared_device_entity_count"] = shared_dev
        out["shared_receiver_entity_count"] = shared_rcv
        return out

    def query_online(
        self,
        sender_id: str,
        receiver_id: str,
        device_id: str,
        redis_graph_counts: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Online graph lookup combining Redis live degree counters + static PageRank snapshot."""
        default_pr = 1.0 / max(1, len(self.pagerank_map))
        if redis_graph_counts:
            return {
                "sender_out_degree": float(redis_graph_counts.get("sender_out_degree", 0.0)),
                "receiver_in_degree": float(redis_graph_counts.get("receiver_in_degree", 0.0)),
                "pagerank_score": float(self.pagerank_map.get(sender_id, default_pr)),
                "component_size": float(self.component_size_map.get(sender_id, 1)),
                "shared_device_entity_count": float(
                    redis_graph_counts.get("shared_device_entity_count", 0.0)
                ),
                "shared_receiver_entity_count": float(
                    redis_graph_counts.get("shared_receiver_entity_count", 0.0)
                ),
            }

        return {
            "sender_out_degree": float(self.sender_out_degree.get(sender_id, 0)),
            "receiver_in_degree": float(self.receiver_in_degree.get(receiver_id, 0)),
            "pagerank_score": float(self.pagerank_map.get(sender_id, default_pr)),
            "component_size": float(self.component_size_map.get(sender_id, 1)),
            "shared_device_entity_count": float(
                len(self.device_entities.get(device_id, set()) - {sender_id})
            ),
            "shared_receiver_entity_count": float(
                len(self.receiver_entities.get(receiver_id, set()) - {sender_id})
            ),
        }

    def get_neighbourhood_subgraph(self, entity_id: str, max_neighbors: int = 12) -> dict:
        """Return local 1-hop entity neighbourhood for the React Analyst Case Detail graph."""
        nodes = [{"id": entity_id, "type": "sender", "risk": "focus"}]
        edges = []
        seen = {entity_id}

        for rcv, senders_set in list(self.receiver_entities.items())[:250]:
            if entity_id in senders_set:
                if rcv not in seen and len(nodes) < max_neighbors:
                    nodes.append({"id": rcv, "type": "receiver", "risk": "counterparty"})
                    seen.add(rcv)
                if rcv in seen:
                    edges.append({"source": entity_id, "target": rcv, "relation": "sent_to"})
                for peer in list(senders_set - {entity_id})[:3]:
                    if peer not in seen and len(nodes) < max_neighbors:
                        nodes.append({"id": peer, "type": "sender", "risk": "linked_peer"})
                        seen.add(peer)
                    if peer in seen and rcv in seen:
                        edges.append({"source": peer, "target": rcv, "relation": "shared_receiver"})
        return {"nodes": nodes, "edges": edges}