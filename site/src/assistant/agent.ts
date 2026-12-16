/**
 * The assistant's harness: a tool-calling loop over an OpenAI-compatible /v1/chat/completions endpoint the reader
 * chooses (LM Studio, Ollama, vLLM, llama.cpp or a hosted API). No DOM, so the tests drive it with a fake server.
 *
 * The only network traffic is to the base URL the reader enters. An API key, if one is given, goes in the
 * Authorization header of those requests and nowhere else; the panel keeps it in this browser's localStorage.
 */

export interface ToolCall {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
}

export interface Message {
  role: "system" | "user" | "assistant" | "tool";
  content: string | null;
  tool_calls?: ToolCall[];
  tool_call_id?: string;
}

export type Tools = Record<string, (args: Record<string, unknown>) => Promise<string>>;

/** The one server the site suggests: LM Studio on this computer. Anything else is entered as Custom. */
export const PRESETS = [{ id: "lmstudio", label: "LM Studio on this computer", base: "http://localhost:1234/v1" }];

const TOOL_RESULT_CAP = 6000;

/** "host:port" -> "http://host:port/v1"; a pasted ".../v1/chat/completions" loses its tail; junk -> "". */
export function normalizeBase(url: string): string {
  let u = String(url || "").trim();
  if (!u || /\s/.test(u)) return "";
  if (!/^https?:\/\//i.test(u)) u = `http://${u}`;
  u = u.replace(/\/+$/, "").replace(/\/(chat\/completions|completions|models)$/i, "").replace(/\/+$/, "");
  try {
    const p = new URL(u);
    if (p.pathname === "" || p.pathname === "/") u = `${p.origin}/v1`;
  } catch {
    return "";
  }
  return u;
}

export const SYSTEM = `You are the assistant of the Mars Brain Coral site: brain coral terrain on Mars, where it is, why it looks like it does, and when it formed.
Answer from the site's own numbers: call a tool for every number you give, and say which tool or page it came from. If a number is not in the tools, say it was not measured; never estimate one yourself.
Be short and plain. Name what is measured, what is simulated, and what is read from a paper. Disagreeing with the literature is fine when our numbers say so; say how sure the check is.
Pages: Explore (map), Story, Analyze (classify an image, your own estimate, label images, frost heave model, rebuild it step by step), Methods (methods, training, data, validation, reproduce, references, how to cite).`;

export interface RunOptions {
  base: string;
  model: string;
  apiKey?: string;
  fetch?: typeof fetch;
  tools: Tools;
  specs?: unknown[];
  history: Message[];
  question: string;
  maxSteps?: number;
  signal?: AbortSignal;
  onStep?: (m: Message) => void;
}

export interface RunResult {
  answer: string;
  messages: Message[];
  steps: number;
  stopped: boolean;
}

export function describeError(status: number, body: string, base: string): string {
  if (status === 401 || status === 403) return `The server at ${base} refused the request (HTTP ${status}): it wants an API key, or the key is wrong.`;
  if (status === 404) return `${base} answered "not found". Is it an OpenAI-compatible address ending in /v1?`;
  return `The model server answered HTTP ${status}. ${body.replace(/\s+/g, " ").slice(0, 300)}`;
}

/** Ask, run the tools the model calls, and repeat until it answers in words or the step limit is reached. */
export async function runAgent(o: RunOptions): Promise<RunResult> {
  const base = normalizeBase(o.base);
  if (!base) throw new Error("Enter the address of your model server; it usually ends in /v1.");
  const f = o.fetch ?? globalThis.fetch.bind(globalThis);
  const messages: Message[] = [...o.history, { role: "user", content: o.question }];
  const maxSteps = o.maxSteps ?? 8;
  for (let step = 1; step <= maxSteps; step++) {
    const body = { model: o.model, temperature: 0.2, messages: [{ role: "system", content: SYSTEM }, ...messages], ...(o.specs ? { tools: o.specs } : {}) };
    let res: Response;
    try {
      res = await f(`${base}/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...(o.apiKey ? { Authorization: `Bearer ${o.apiKey}` } : {}) },
        body: JSON.stringify(body),
        credentials: "omit",
        signal: o.signal,
      } as RequestInit);
    } catch (e) {
      throw new Error(`Could not reach ${base}. Check that the server runs and allows calls from web pages (CORS). (${(e as Error).message})`);
    }
    if (!res.ok) throw new Error(describeError(res.status, await res.text().catch(() => ""), base));
    const j = (await res.json()) as { choices?: { message?: Message }[] };
    const m = j.choices?.[0]?.message;
    if (!m) throw new Error("The server's answer had no message.");
    const calls = m.tool_calls ?? [];
    messages.push({ role: "assistant", content: m.content ?? null, ...(calls.length ? { tool_calls: calls } : {}) });
    o.onStep?.(messages.at(-1)!);
    if (!calls.length) return { answer: m.content ?? "", messages, steps: step, stopped: false };
    for (const c of calls) {
      let out: string;
      const fn = o.tools[c.function.name];
      try {
        if (!fn) throw new Error(`no tool named ${c.function.name}`);
        const args = c.function.arguments ? (JSON.parse(c.function.arguments) as Record<string, unknown>) : {};
        out = await fn(args);
      } catch (e) {
        out = JSON.stringify({ error: (e as Error).message });
      }
      messages.push({ role: "tool", tool_call_id: c.id, content: out.slice(0, TOOL_RESULT_CAP) });
      o.onStep?.(messages.at(-1)!);
    }
  }
  return { answer: "", messages, steps: maxSteps, stopped: true };
}

/** The models a server lists (OpenAI's /models), embeddings left out. */
export async function listModels(base: string, apiKey = "", f: typeof fetch = globalThis.fetch.bind(globalThis)): Promise<string[]> {
  const b = normalizeBase(base);
  if (!b) throw new Error("Enter the address of your model server; it usually ends in /v1.");
  let res: Response;
  try {
    res = await f(`${b}/models`, { headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {}, credentials: "omit" });
  } catch (e) {
    throw new Error(`Could not reach ${b}. Check that the server runs and allows calls from web pages (CORS). (${(e as Error).message})`);
  }
  if (!res.ok) throw new Error(describeError(res.status, await res.text().catch(() => ""), b));
  const j = (await res.json()) as { data?: { id?: string }[]; models?: { name?: string }[] };
  const list = (j.data ?? j.models ?? []) as { id?: string; name?: string }[];
  return list.map((m) => m.id ?? m.name ?? "").filter((id) => id && !/embed/i.test(id));
}
