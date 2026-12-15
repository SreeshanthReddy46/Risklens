import React, { useState } from "react";
import { Layout, type TabKey } from "./components/Layout";
import { LiveFeed } from "./pages/LiveFeed";
import { CaseDetail } from "./pages/CaseDetail";
import { ModelHealth } from "./pages/ModelHealth";
import { ThresholdSimulator } from "./pages/ThresholdSimulator";
import { Experiments } from "./pages/Experiments";

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>("live");
  const [selectedTxId, setSelectedTxId] = useState<string | null>(null);

  const handleInspectCase = (txId: string) => {
    setSelectedTxId(txId);
    setActiveTab("case");
  };

  return (
    <Layout activeTab={activeTab} onSelectTab={setActiveTab}>
      {activeTab === "live" && <LiveFeed onInspectCase={handleInspectCase} />}
      {activeTab === "case" && <CaseDetail selectedTxId={selectedTxId} />}
      {activeTab === "health" && <ModelHealth />}
      {activeTab === "simulator" && <ThresholdSimulator />}
      {activeTab === "experiments" && <Experiments />}
    </Layout>
  );
}