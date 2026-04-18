import { useState } from "react";
import {
  RadarChart,
  Radar,
  PolarGrid,
  PolarAngleAxis,
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts";
import { RefreshCw } from "lucide-react";

const METRICS = [
  { key: "faithfulness", label: "Faithfulness" },
  { key: "answer_relevancy", label: "Answer Relevancy" },
  { key: "context_precision", label: "Context Precision" },
  { key: "context_recall", label: "Context Recall" },
  { key: "answer_correctness", label: "Answer Correctness" },
];

const PIPELINE_COLORS = {
  baseline: "#6366f1",
  better_chunking: "#22d3ee",
  better_retrieval: "#f59e0b",
  full_pipeline: "#10b981",
};

const PIPELINE_LABELS = {
  baseline: "Baseline",
  better_chunking: "Better Chunking",
  better_retrieval: "Better Retrieval",
  full_pipeline: "Full Pipeline",
};

function fmt(v) {
  if (v == null || isNaN(v)) return "—";
  return (v * 100).toFixed(1) + "%";
}

function score2color(v) {
  if (v == null || isNaN(v)) return "text-slate-500";
  if (v >= 0.8) return "text-emerald-400";
  if (v >= 0.6) return "text-amber-400";
  return "text-red-400";
}

export default function ResultsDashboard({ results }) {
  const [view, setView] = useState("bar"); // "bar" | "radar" | "table"

  if (!results) {
    return (
      <div className="flex flex-col items-center justify-center h-64 text-slate-500 gap-3">
        <RefreshCw size={32} />
        <p className="text-sm">No results yet — run an evaluation first.</p>
      </div>
    );
  }

  const { results: pipelines } = results;

  // Build bar chart data: one entry per metric, values per pipeline
  const barData = METRICS.map(({ key, label }) => {
    const entry = { metric: label };
    pipelines.forEach((p) => {
      entry[p.pipeline] = p[key] != null ? parseFloat((p[key] * 100).toFixed(1)) : 0;
    });
    return entry;
  });

  // Build radar data: one entry per metric
  const radarData = METRICS.map(({ key, label }) => {
    const entry = { metric: label };
    pipelines.forEach((p) => {
      entry[p.pipeline] = p[key] != null ? parseFloat((p[key] * 100).toFixed(1)) : 0;
    });
    return entry;
  });

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-semibold text-slate-100">Results</h2>
          <p className="text-slate-400 text-sm mt-1">
            Comparing {pipelines.length} pipeline variants across {METRICS.length} RAGAS metrics
          </p>
        </div>
        <div className="flex gap-1 bg-slate-900 border border-slate-800 rounded-lg p-1">
          {["bar", "radar", "table"].map((v) => (
            <button
              key={v}
              onClick={() => setView(v)}
              className={`px-3 py-1.5 rounded text-xs font-medium capitalize transition-colors ${
                view === v
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {v}
            </button>
          ))}
        </div>
      </div>

      {/* Score cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        {pipelines.map((p) => {
          const avg =
            METRICS.reduce((sum, { key }) => sum + (p[key] || 0), 0) / METRICS.length;
          return (
            <div
              key={p.pipeline}
              className="bg-slate-900 border border-slate-800 rounded-xl p-4"
            >
              <div
                className="w-2 h-2 rounded-full mb-2"
                style={{ backgroundColor: PIPELINE_COLORS[p.pipeline] }}
              />
              <p className="text-xs text-slate-400 font-medium">
                {PIPELINE_LABELS[p.pipeline] || p.pipeline}
              </p>
              <p className={`text-2xl font-bold mt-1 ${score2color(avg)}`}>
                {fmt(avg)}
              </p>
              <p className="text-xs text-slate-600 mt-0.5">avg across metrics</p>
            </div>
          );
        })}
      </div>

      {/* Bar chart */}
      {view === "bar" && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-medium text-slate-300 mb-4">
            Score by Metric &amp; Pipeline
          </h3>
          <ResponsiveContainer width="100%" height={320}>
            <BarChart data={barData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis
                dataKey="metric"
                tick={{ fill: "#94a3b8", fontSize: 11 }}
                tickLine={false}
                axisLine={{ stroke: "#334155" }}
              />
              <YAxis
                domain={[0, 100]}
                tick={{ fill: "#94a3b8", fontSize: 11 }}
                tickLine={false}
                axisLine={false}
                unit="%"
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0f172a",
                  border: "1px solid #1e293b",
                  borderRadius: "8px",
                  fontSize: "12px",
                }}
                formatter={(v) => [`${v}%`]}
              />
              <Legend
                wrapperStyle={{ fontSize: "12px", color: "#94a3b8" }}
                formatter={(v) => PIPELINE_LABELS[v] || v}
              />
              {pipelines.map((p) => (
                <Bar
                  key={p.pipeline}
                  dataKey={p.pipeline}
                  fill={PIPELINE_COLORS[p.pipeline]}
                  radius={[3, 3, 0, 0]}
                />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Radar chart */}
      {view === "radar" && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-medium text-slate-300 mb-4">Pipeline Radar</h3>
          <ResponsiveContainer width="100%" height={360}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="#1e293b" />
              <PolarAngleAxis
                dataKey="metric"
                tick={{ fill: "#94a3b8", fontSize: 11 }}
              />
              {pipelines.map((p) => (
                <Radar
                  key={p.pipeline}
                  name={PIPELINE_LABELS[p.pipeline] || p.pipeline}
                  dataKey={p.pipeline}
                  stroke={PIPELINE_COLORS[p.pipeline]}
                  fill={PIPELINE_COLORS[p.pipeline]}
                  fillOpacity={0.15}
                />
              ))}
              <Legend
                wrapperStyle={{ fontSize: "12px", color: "#94a3b8" }}
                formatter={(v) => PIPELINE_LABELS[v] || v}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0f172a",
                  border: "1px solid #1e293b",
                  borderRadius: "8px",
                  fontSize: "12px",
                }}
                formatter={(v) => [`${v}%`]}
              />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Table */}
      {view === "table" && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-800">
                <th className="text-left px-4 py-3 text-slate-400 font-medium">Pipeline</th>
                {METRICS.map(({ label }) => (
                  <th key={label} className="text-right px-4 py-3 text-slate-400 font-medium">
                    {label}
                  </th>
                ))}
                <th className="text-right px-4 py-3 text-slate-400 font-medium">Avg</th>
              </tr>
            </thead>
            <tbody>
              {pipelines.map((p, i) => {
                const avg =
                  METRICS.reduce((sum, { key }) => sum + (p[key] || 0), 0) / METRICS.length;
                return (
                  <tr
                    key={p.pipeline}
                    className={i < pipelines.length - 1 ? "border-b border-slate-800/50" : ""}
                  >
                    <td className="px-4 py-3 flex items-center gap-2">
                      <span
                        className="w-2 h-2 rounded-full inline-block"
                        style={{ backgroundColor: PIPELINE_COLORS[p.pipeline] }}
                      />
                      <span className="text-slate-200">
                        {PIPELINE_LABELS[p.pipeline] || p.pipeline}
                      </span>
                    </td>
                    {METRICS.map(({ key }) => (
                      <td key={key} className={`text-right px-4 py-3 ${score2color(p[key])}`}>
                        {fmt(p[key])}
                      </td>
                    ))}
                    <td className={`text-right px-4 py-3 font-semibold ${score2color(avg)}`}>
                      {fmt(avg)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
