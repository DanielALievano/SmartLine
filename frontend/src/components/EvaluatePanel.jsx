import { useState } from "react";
import { Plus, Trash2, Play, Loader, AlertCircle } from "lucide-react";

const EMPTY_Q = { question: "", ground_truth: "" };

export default function EvaluatePanel({ onResults }) {
  const [questions, setQuestions] = useState([{ ...EMPTY_Q }]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const update = (i, field, value) =>
    setQuestions((prev) =>
      prev.map((q, idx) => (idx === i ? { ...q, [field]: value } : q))
    );

  const addRow = () => setQuestions((prev) => [...prev, { ...EMPTY_Q }]);

  const removeRow = (i) =>
    setQuestions((prev) => prev.filter((_, idx) => idx !== i));

  const handleEvaluate = async () => {
    const valid = questions.filter((q) => q.question.trim());
    if (!valid.length) {
      setError("Add at least one question.");
      return;
    }
    setError("");
    setLoading(true);
    try {
      const res = await fetch("/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ questions: valid }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Evaluation failed");
      onResults(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-3xl space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-100">Evaluate Pipelines</h2>
        <p className="text-slate-400 text-sm mt-1">
          Add questions (and optional ground-truth answers) to benchmark all 4 pipeline
          variants with RAGAS.
        </p>
      </div>

      <div className="space-y-3">
        {questions.map((q, i) => (
          <div
            key={i}
            className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3"
          >
            <div className="flex items-center justify-between">
              <span className="text-xs text-slate-500 font-mono">Q{i + 1}</span>
              {questions.length > 1 && (
                <button
                  onClick={() => removeRow(i)}
                  className="text-slate-600 hover:text-red-400 transition-colors"
                >
                  <Trash2 size={14} />
                </button>
              )}
            </div>
            <input
              type="text"
              placeholder="Question *"
              value={q.question}
              onChange={(e) => update(i, "question", e.target.value)}
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-100 placeholder-slate-600 focus:outline-none focus:border-indigo-500 transition-colors"
            />
            <input
              type="text"
              placeholder="Ground truth answer (optional — enables context_recall & answer_correctness)"
              value={q.ground_truth}
              onChange={(e) => update(i, "ground_truth", e.target.value)}
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-100 placeholder-slate-600 focus:outline-none focus:border-indigo-500 transition-colors"
            />
          </div>
        ))}
      </div>

      <button
        onClick={addRow}
        className="flex items-center gap-1.5 text-sm text-indigo-400 hover:text-indigo-300 transition-colors"
      >
        <Plus size={14} />
        Add question
      </button>

      {error && (
        <div className="flex items-center gap-2 text-red-400 text-sm">
          <AlertCircle size={14} />
          {error}
        </div>
      )}

      <button
        onClick={handleEvaluate}
        disabled={loading}
        className="flex items-center gap-2 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed text-white px-5 py-2.5 rounded-lg text-sm font-medium transition-colors"
      >
        {loading ? (
          <Loader size={14} className="animate-spin" />
        ) : (
          <Play size={14} />
        )}
        {loading ? "Running evaluation… (this may take a minute)" : "Run Evaluation"}
      </button>
    </div>
  );
}
