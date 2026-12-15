import { useEffect, useState } from "react";
import { API_BASE } from "../api/client";
import type { LiveFeedEvent } from "../types";

export function useLiveFeed(maxEvents = 120) {
  const [events, setEvents] = useState<LiveFeedEvent[]>([]);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    const es = new EventSource(`${API_BASE}/v1/stream`);
    es.onopen = () => setConnected(true);
    es.onerror = () => setConnected(false);
    es.onmessage = (msg) => {
      try {
        const parsed = JSON.parse(msg.data) as LiveFeedEvent;
        setEvents((prev) => {
          const deduped = prev.filter((item) => item.transaction_id !== parsed.transaction_id);
          return [parsed, ...deduped].slice(0, maxEvents);
        });
      } catch {
        // Ignore keep-alive comments
      }
    };
    return () => es.close();
  }, [maxEvents]);

  return { events, connected };
}