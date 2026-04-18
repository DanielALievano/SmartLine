import { useState } from "react";
import UploadPanel from "./components/UploadPanel";
import EvaluatePanel from "./components/EvaluatePanel";
import ResultsDashboard from "./components/ResultsDashboard";

const TABS = ["Upload", "Evaluate", "Results"];

export default function App() {
  const [tab, setTab] = useState("Upload");
  const [results, setResults] = useState(null);

  return (
    <div className="min-h-screen flex flex-col">
      {/* Header */}
      <header className="border-b border-slate-800 px-6 py-4 flex items-center gap-4">
        <span className="text-indigo-400 font-mono text-lg font-bold">SmartLine</span>
        <span className="text-slate-500 text-sm">RAG Eval Bench</span>
      </header>

      {/* Tabs */}
      <nav className="border-b border-slate-800 px-6 flex gap-1">
        {TABS.map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`px-4 py-3 text-sm font-medium transition-colors border-b-2 -mb-px ${
              tab === t
                ? "border-indigo-400 text-indigo-400"
                : "border-transparent text-slate-400 hover:text-slate-200"
            }`}
          >
            {t}
            {t === "Results" && results && (
              <span className="ml-2 bg-indigo-600 text-white text-xs rounded-full px-1.5 py-0.5">
                {results.results.length}
              </span>
            )}
          </button>
        ))}
      </nav>

      {/* Content */}
      <main className="flex-1 px-6 py-8 max-w-6xl w-full mx-auto">
        {tab === "Upload" && <UploadPanel />}
        {tab === "Evaluate" && (
          <EvaluatePanel
            onResults={(r) => {
              setResults(r);
              setTab("Results");
            }}
          />
        )}
        {tab === "Results" && <ResultsDashboard results={results} />}
      </main>
    </div>
  );
}
