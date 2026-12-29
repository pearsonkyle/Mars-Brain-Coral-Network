import { useEffect, useRef, useState } from "react";
import type { Env } from "../estimate/rates";
import { loadResults } from "../map/data";
import type { Story } from "../story/data";
import { listModels, type Message, normalizeBase, PRESETS, runAgent } from "./agent";
import { toSafeHtml } from "./format";
import { type Composition, type Context, makeTools, TOOL_SPECS } from "./tools";

const BASE = import.meta.env.BASE_URL;
const STORE = "bcn-assistant-v1";
const EXAMPLES = [
  "Why does brain coral sit at 36–45°N and not further north?",
  "How much does the band move if a 'maybe' counts as zero?",
  "What sets the 20 m cell size, and how sure are we?",
  "Which parts of the story are not validated?",
];

interface Settings {
  base: string;
  model: string;
  /** Kept only in this browser's localStorage, and only when "remember" is ticked. */
  apiKey: string;
  remember: boolean;
}

function loadSettings(): Settings {
  try {
    const s = JSON.parse(localStorage.getItem(STORE) ?? "null") as Partial<Settings> | null;
    if (s && typeof s.base === "string") return { base: s.base, model: s.model ?? "", apiKey: s.remember ? (s.apiKey ?? "") : "", remember: !!s.remember };
  } catch {
    /* start over */
  }
  return { base: PRESETS[0].base, model: "", apiKey: "", remember: false };
}

let ctxPromise: Promise<Context> | null = null;
function loadContext(): Promise<Context> {
  const json = (f: string) => fetch(`${BASE}data/${f}`).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${f}: HTTP ${r.status}`))));
  // The composition file is optional: the other tools work without it.
  const optional = (f: string) => json(f).catch(() => undefined);
  ctxPromise ??= Promise.all([loadResults(`${BASE}data/results.json`), json("env.json"), json("story.json"), optional("composition.json")]).then(
    ([results, env, story, composition]) => ({
      results,
      env: env as Env,
      story: story as Story,
      composition: composition as Composition | undefined,
    }),
  );
  return ctxPromise;
}

function Turn({ m }: { m: Message }) {
  if (m.role === "user") return <div className="ask-msg user">{m.content}</div>;
  if (m.role === "tool") return null;
  if (m.tool_calls?.length)
    return (
      <div className="ask-tools">
        {m.tool_calls.map((c) => (
          <code key={c.id}>
            {c.function.name}({c.function.arguments.length > 80 ? `${c.function.arguments.slice(0, 80)}…` : c.function.arguments})
          </code>
        ))}
      </div>
    );
  // toSafeHtml runs the model's text through DOMPurify with a short allow-list.
  return <div className="ask-msg bot" dangerouslySetInnerHTML={{ __html: toSafeHtml(m.content ?? "") }} />;
}

export function AssistantPanel({ onClose }: { onClose: () => void }) {
  const [s, setS] = useState<Settings>(loadSettings);
  const [models, setModels] = useState<string[]>([]);
  const [history, setHistory] = useState<Message[]>([]);
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [setup, setSetup] = useState(!loadSettings().model);
  const abort = useRef<AbortController | null>(null);
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    localStorage.setItem(STORE, JSON.stringify({ ...s, apiKey: s.remember ? s.apiKey : "" }));
  }, [s]);
  useEffect(() => {
    // Newer browsers return a promise from scrollIntoView: keep it out of the effect's return value.
    void end.current?.scrollIntoView({ block: "end" });
  }, [history, busy]);

  const findModels = async () => {
    setError(null);
    try {
      const m = await listModels(s.base, s.apiKey);
      setModels(m);
      if (m.length && !m.includes(s.model)) setS({ ...s, model: m[0] });
      if (!m.length) setError("The server lists no chat models. Load one in your server first.");
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const ask = async (question: string) => {
    const text = question.trim().slice(0, 2000);
    if (!text || busy) return;
    if (!normalizeBase(s.base) || !s.model) {
      setSetup(true);
      setError("Choose a model server and a model first.");
      return;
    }
    setBusy(true);
    setError(null);
    setQ("");
    const shown = [...history, { role: "user" as const, content: text }];
    setHistory(shown);
    abort.current = new AbortController();
    try {
      const ctx = await loadContext();
      const r = await runAgent({
        base: s.base,
        model: s.model,
        apiKey: s.apiKey,
        tools: makeTools(ctx),
        specs: TOOL_SPECS,
        history,
        question: text,
        signal: abort.current.signal,
        onStep: (m) => setHistory((h) => [...h, m]),
      });
      setHistory(r.messages);
      if (r.stopped) setError("Stopped after 8 steps without an answer. Ask again more narrowly.");
    } catch (e) {
      setError((e as Error).name === "AbortError" ? "Stopped." : (e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <aside className="ask" aria-label="Assistant">
      <header className="ask-head">
        <strong>Ask about the story</strong>
        <button className="button secondary" onClick={() => setSetup(!setup)}>{setup ? "Done" : "Model"}</button>
        <button className="close" onClick={onClose} aria-label="Close the assistant">×</button>
      </header>
      {setup && (
        <div className="ask-setup">
          <p className="muted">
            The assistant runs on a language model you choose: one on this computer (LM Studio, Ollama, llama.cpp) or any
            OpenAI-compatible server. Questions go only to that address. A key, if your server needs one, stays in this browser.
          </p>
          <label className="slider">Server
            <select value={PRESETS.some((p) => p.base === s.base) ? s.base : "custom"} onChange={(e) => setS({ ...s, base: e.target.value === "custom" ? "" : e.target.value })}>
              {PRESETS.map((p) => <option key={p.id} value={p.base}>{p.label}</option>)}
              <option value="custom">Custom…</option>
            </select>
          </label>
          {!PRESETS.some((p) => p.base === s.base) && (
            <label className="slider">Address (ends in /v1)<input value={s.base} onChange={(e) => setS({ ...s, base: e.target.value })} placeholder="http://host:port/v1" /></label>
          )}
          <label className="slider">API key (if your server needs one)<input type="password" autoComplete="off" value={s.apiKey} onChange={(e) => setS({ ...s, apiKey: e.target.value })} /></label>
          <label className="toggle"><input type="checkbox" checked={s.remember} onChange={(e) => setS({ ...s, remember: e.target.checked })} />Remember the key in this browser</label>
          <div className="label-buttons">
            <button className="button secondary" onClick={findModels}>Find models</button>
            {models.length > 0 && (
              <select value={s.model} onChange={(e) => setS({ ...s, model: e.target.value })} aria-label="Model">
                {models.map((m) => <option key={m}>{m}</option>)}
              </select>
            )}
          </div>
          {s.model && <p className="muted">Model: {s.model}</p>}
          <p className="muted">LM Studio: Developer tab, start the server and switch on "Enable CORS". Ollama: set OLLAMA_ORIGINS to this site's address.</p>
        </div>
      )}
      <div className="ask-body">
        {history.length === 0 && (
          <div className="ask-examples">
            <p className="muted">It answers from the site's own numbers and shows each tool it calls.</p>
            {EXAMPLES.map((x) => <button key={x} className="button secondary" onClick={() => ask(x)}>{x}</button>)}
          </div>
        )}
        {history.map((m, i) => <Turn key={i} m={m} />)}
        {busy && <p className="muted">Thinking…</p>}
        {error && <p className="warn" role="alert">{error}</p>}
        <div ref={end} />
      </div>
      <form className="ask-input" onSubmit={(e) => { e.preventDefault(); ask(q); }}>
        <input value={q} maxLength={2000} onChange={(e) => setQ(e.target.value)} placeholder="Ask a question" aria-label="Question" />
        {busy ? <button type="button" className="button secondary" onClick={() => abort.current?.abort()}>Stop</button> : <button className="button">Ask</button>}
      </form>
    </aside>
  );
}
