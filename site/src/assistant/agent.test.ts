import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { parseResults } from "../map/data";
import type { Story } from "../story/data";
import { normalizeBase, PRESETS, runAgent, type Message } from "./agent";
import { makeTools, TOOL_SPECS } from "./tools";

const pub = (f: string) => JSON.parse(readFileSync(resolve(__dirname, "../../public/data", f), "utf8"));
const ctx = { results: parseResults(pub("results.json")), env: pub("env.json"), story: pub("story.json") as Story, composition: pub("composition.json") };

/** A fake OpenAI-compatible server: answers each request with the next scripted reply, and records what it got. */
function fakeServer(replies: object[]) {
  const seen: { url: string; body: { messages: Message[]; tools?: unknown[] }; headers: Record<string, string> }[] = [];
  const f = async (url: string, init: { body: string; headers: Record<string, string> }) => {
    seen.push({ url, body: JSON.parse(init.body), headers: init.headers });
    const r = replies.shift();
    return new Response(JSON.stringify({ choices: [{ message: r }] }), { status: 200 });
  };
  return { f: f as unknown as typeof fetch, seen };
}

describe("model server address", () => {
  it("normalises what people paste", () => {
    expect(normalizeBase("localhost:1234")).toBe("http://localhost:1234/v1");
    expect(normalizeBase("https://x.org/v1/chat/completions")).toBe("https://x.org/v1");
    expect(normalizeBase("not a url at all")).toBe("");
  });
  it("ships one preset, a server on this computer, and no key", () => {
    expect(PRESETS.map((p) => p.base)).toEqual(["http://localhost:1234/v1"]);
    expect(JSON.stringify(PRESETS)).not.toMatch(/key|token|sk-/i);
  });
});

describe("tool loop", () => {
  it("runs the model's tool call on our data and returns its final answer", async () => {
    const { f, seen } = fakeServer([
      { role: "assistant", content: null, tool_calls: [{ id: "c1", type: "function", function: { name: "estimate_rates", arguments: '{"maybe_weight":0}' } }] },
      { role: "assistant", content: "The northern band is 36.6–45.1°N with maybes at zero." },
    ]);
    const out = await runAgent({ base: "http://localhost:1234/v1", model: "m", apiKey: "secret", fetch: f, tools: makeTools(ctx), history: [], question: "What if maybes count zero?" });
    expect(out.answer).toMatch(/36\.6/);
    expect(seen).toHaveLength(2);
    expect(seen[0].url).toBe("http://localhost:1234/v1/chat/completions");
    expect(seen[0].headers.Authorization).toBe("Bearer secret");
    const toolMsg = seen[1].body.messages.find((m) => m.role === "tool");
    expect(JSON.parse(toolMsg!.content!).band_N).toEqual([36.6, 45.1]);
  });
  it("stops after the step limit", async () => {
    const call = { role: "assistant", content: null, tool_calls: [{ id: "c", type: "function", function: { name: "story_numbers", arguments: "{}" } }] };
    const { f } = fakeServer(Array.from({ length: 10 }, () => ({ ...call })));
    const out = await runAgent({ base: "http://x/v1", model: "m", fetch: f, tools: makeTools(ctx), history: [], question: "loop", maxSteps: 3 });
    expect(out.stopped).toBe(true);
  });
  it("reports a tool error to the model instead of throwing", async () => {
    const { f, seen } = fakeServer([
      { role: "assistant", content: null, tool_calls: [{ id: "c1", type: "function", function: { name: "estimate_rates", arguments: '{"bin_deg":99}' } }] },
      { role: "assistant", content: "That bin width is not allowed." },
    ]);
    await runAgent({ base: "http://x/v1", model: "m", fetch: f, tools: makeTools(ctx), history: [], question: "q" });
    expect(seen[1].body.messages.at(-1)!.content).toMatch(/error.*bin/i);
  });
});

describe("tools over the published data", () => {
  const tools = makeTools(ctx);
  it("every spec has an implementation", () => {
    for (const s of TOOL_SPECS) expect(typeof tools[s.function.name]).toBe("function");
  });
  it("reads story numbers by path", async () => {
    const r = JSON.parse(await tools.story_numbers({ path: "latitude.observed_band.N" }));
    expect(r.value).toEqual([36.5, 45.3]);
    expect(JSON.parse(await tools.story_numbers({})).keys).toContain("polygon_scale");
  });
  it("looks up an image", async () => {
    const id = ctx.results.id[0];
    expect(JSON.parse(await tools.find_image({ id })).id).toBe(id);
    expect(JSON.parse(await tools.find_image({ id: "nope" })).error).toMatch(/not/);
  });
  it("reports the composition test, by group and by image", async () => {
    const all = JSON.parse(await tools.composition({}));
    expect(all.crism.registration).toBeDefined();
    expect(all.omega.summary).toBeDefined();
    const id = all.crism.images[0];
    expect(JSON.parse(await tools.composition({ image: id })).image).toBe(id);
    expect(JSON.parse(await tools.composition({ image: "ESP_000001_0001" })).error).toMatch(/no CRISM/);
    await expect(tools.composition({ image: "<script>" })).rejects.toThrow(/must look like/);
    expect(JSON.parse(await tools.composition({ part: "mms" })).by_vetting.yes.images).toBeGreaterThan(30);
    const compare = JSON.parse(await tools.composition({ part: "compare" }));
    const pair = compare.pairs.confirmed.find((x: { a: string; b: string }) => x.a === "crism_survey_bright" && x.b === "mms_bright");
    expect(pair.rho).toBeGreaterThan(0.8);
    const cassis = JSON.parse(await tools.composition({ part: "cassis" }));
    expect(cassis.images_placed).toBeGreaterThan(8);
    expect(cassis.by_vetting.yes.colour.above_null + cassis.by_vetting.yes.colour.below_null).toBe(0);
    expect(JSON.parse(await tools.composition({ part: "survey" })).registration.images).toBeGreaterThan(150);
    await expect(tools.composition({ part: "gamma" })).rejects.toThrow(/part must be/);
    expect(JSON.parse(await makeTools({ ...ctx, composition: undefined }).composition({})).error).toMatch(/did not load/);
  });
  it("finds validation rows and references", async () => {
    expect(JSON.parse(await tools.validation({ query: "cell" })).rows.length).toBeGreaterThan(0);
    expect(JSON.parse(await tools.references({ query: "Mellon" })).rows[0].short).toBe("Mellon et al. 2008");
  });
});

describe("model list", () => {
  it("lists chat models and leaves out embeddings", async () => {
    const f = (async () => new Response(JSON.stringify({ data: [{ id: "qwen3-8b" }, { id: "nomic-embed" }] }))) as unknown as typeof fetch;
    const { listModels } = await import("./agent");
    expect(await listModels("localhost:1234", "", f)).toEqual(["qwen3-8b"]);
  });
});
