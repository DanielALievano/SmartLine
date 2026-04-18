import { useState, useRef } from "react";
import { Upload, FileText, CheckCircle, AlertCircle, Loader } from "lucide-react";

export default function UploadPanel() {
  const [files, setFiles] = useState([]);
  const [status, setStatus] = useState(null); // null | "loading" | "ok" | "error"
  const [message, setMessage] = useState("");
  const inputRef = useRef();

  const handleFiles = (incoming) => {
    setFiles((prev) => [
      ...prev,
      ...Array.from(incoming).filter(
        (f) => !prev.some((p) => p.name === f.name)
      ),
    ]);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    handleFiles(e.dataTransfer.files);
  };

  const removeFile = (name) =>
    setFiles((prev) => prev.filter((f) => f.name !== name));

  const handleIngest = async () => {
    if (!files.length) return;
    setStatus("loading");
    setMessage("");
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    try {
      const res = await fetch("/ingest", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Ingest failed");
      setStatus("ok");
      setMessage(`Ingested ${data.documents_ingested} document(s) into all 4 pipeline collections.`);
      setFiles([]);
    } catch (err) {
      setStatus("error");
      setMessage(err.message);
    }
  };

  return (
    <div className="max-w-2xl space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-100">Upload Documents</h2>
        <p className="text-slate-400 text-sm mt-1">
          PDF or plain-text files. Documents are chunked and indexed into all 4 pipeline
          collections in Qdrant.
        </p>
      </div>

      {/* Drop zone */}
      <div
        onDrop={handleDrop}
        onDragOver={(e) => e.preventDefault()}
        onClick={() => inputRef.current?.click()}
        className="border-2 border-dashed border-slate-700 rounded-xl p-10 flex flex-col items-center gap-3 cursor-pointer hover:border-indigo-500 transition-colors"
      >
        <Upload className="text-slate-500" size={32} />
        <p className="text-slate-400 text-sm">
          Drag & drop files here, or <span className="text-indigo-400 underline">browse</span>
        </p>
        <p className="text-slate-600 text-xs">.pdf, .txt supported</p>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept=".pdf,.txt"
          className="hidden"
          onChange={(e) => handleFiles(e.target.files)}
        />
      </div>

      {/* File list */}
      {files.length > 0 && (
        <ul className="space-y-2">
          {files.map((f) => (
            <li
              key={f.name}
              className="flex items-center justify-between bg-slate-900 border border-slate-800 rounded-lg px-4 py-2 text-sm"
            >
              <span className="flex items-center gap-2 text-slate-300">
                <FileText size={14} className="text-indigo-400" />
                {f.name}
                <span className="text-slate-600 text-xs">
                  ({(f.size / 1024).toFixed(1)} KB)
                </span>
              </span>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  removeFile(f.name);
                }}
                className="text-slate-600 hover:text-red-400 transition-colors text-xs"
              >
                remove
              </button>
            </li>
          ))}
        </ul>
      )}

      {/* Status */}
      {status === "ok" && (
        <div className="flex items-center gap-2 text-emerald-400 text-sm">
          <CheckCircle size={16} />
          {message}
        </div>
      )}
      {status === "error" && (
        <div className="flex items-center gap-2 text-red-400 text-sm">
          <AlertCircle size={16} />
          {message}
        </div>
      )}

      <button
        onClick={handleIngest}
        disabled={!files.length || status === "loading"}
        className="flex items-center gap-2 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed text-white px-5 py-2.5 rounded-lg text-sm font-medium transition-colors"
      >
        {status === "loading" ? (
          <Loader size={14} className="animate-spin" />
        ) : (
          <Upload size={14} />
        )}
        {status === "loading" ? "Ingesting…" : "Ingest Documents"}
      </button>
    </div>
  );
}
