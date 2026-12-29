import { useState } from "react";
import { REPO } from "../story/content";
import { STEPS } from "../rebuild/steps";

const PIP = 'pip install "brainterrain @ git+https://github.com/pearsonkyle/Mars-Brain-Coral-Network#subdirectory=python"';

function Copy({ text }: { text: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      className="button secondary copy"
      onClick={() => navigator.clipboard?.writeText(text).then(() => { setDone(true); setTimeout(() => setDone(false), 1200); })}
    >
      {done ? "Copied" : "Copy"}
    </button>
  );
}

export function RebuildPage() {
  return (
    <article className="about story rebuild">
      <h1>Rebuild it, step by step</h1>
      <p className="lede">
        The story is built from eleven pieces. Each one below says what it answers, where to run it in this browser with nothing to
        install, the same step in Python, how to reproduce it in full, and what it was checked against.
      </p>
      <div className="rebuild-pip">
        <pre><code>{PIP}</code></pre>
        <Copy text={PIP} />
      </div>
      <p className="muted">
        The Python kit is <a href={`${REPO}/tree/main/python`}>brainterrain</a>; the crater and climate components install with{" "}
        <code>brainterrain[all]</code>. The <strong>Ask</strong> button at the top answers questions from these same numbers with a
        language model you choose. How each dataset (HiRISE, THEMIS, CRISM, CTX, DTMs) is read and calibrated:{" "}
        <a href="#/analyze/process">Process the data</a>.
      </p>
      <ol className="rebuild-steps">
        {STEPS.map((s, i) => (
          <li key={s.id} id={`step-${s.id}`}>
            <h2><span className="step-n">{i + 1}</span>{s.title}</h2>
            <p><strong>{s.question}</strong> {s.answer}</p>
            <div className="rebuild-actions">
              {s.browser && (
                <a className="button" href={s.browser.href} {...(s.browser.href.startsWith("http") ? { target: "_blank", rel: "noreferrer" } : {})}>
                  {s.browser.label}{s.browser.href.startsWith("http") ? " ↗" : ""}
                </a>
              )}
              <a className="button secondary" href={s.code.url} target="_blank" rel="noreferrer">{s.code.label} ↗</a>
            </div>
            {s.python && (
              <details className="options">
                <summary>In Python</summary>
                <pre><code>{s.python}</code></pre>
              </details>
            )}
            <details className="options">
              <summary>Reproduce in full</summary>
              <pre><code>{s.reproduce}</code></pre>
            </details>
            <p className="muted">Check: {s.check}</p>
          </li>
        ))}
      </ol>
    </article>
  );
}
