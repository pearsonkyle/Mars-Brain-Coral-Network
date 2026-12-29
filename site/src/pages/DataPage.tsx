import { DATASETS, EXAMPLE_URL } from "../rebuild/datasets";

export function DataPage() {
  return (
    <article className="about story rebuild">
      <h1>Process the data</h1>
      <p className="lede">
        Every dataset in the story, read the way we read it: where it comes from, how it is calibrated, the mistakes we made or
        nearly made, the Python that does it, and what checks it.
      </p>
      <nav className="data-index" aria-label="Datasets">
        {DATASETS.map((d) => (
          <a key={d.id} href={`#data-${d.id}`} onClick={(e) => { e.preventDefault(); document.getElementById(`data-${d.id}`)?.scrollIntoView({ behavior: "smooth" }); }}>
            {d.title}
          </a>
        ))}
      </nav>
      <ol className="rebuild-steps">
        {DATASETS.map((d, i) => (
          <li key={d.id} id={`data-${d.id}`}>
            <h2><span className="step-n">{i + 1}</span>{d.title}</h2>
            <p>{d.what}</p>
            <h3>How it is read</h3>
            <ol className="data-steps">{d.steps.map((s) => <li key={s}>{s}</li>)}</ol>
            <h3>Pitfalls</h3>
            <ul>{d.pitfalls.map((s) => <li key={s}>{s}</li>)}</ul>
            {d.figures?.map((f) => (
              <figure key={f.src} className="chart">
                <a href={`${import.meta.env.BASE_URL}${f.src}`} target="_blank" rel="noreferrer">
                  <img src={`${import.meta.env.BASE_URL}${f.src}`} alt={f.alt} loading="lazy" style={{ width: "100%", height: "auto" }} />
                </a>
                <figcaption>{f.caption}</figcaption>
              </figure>
            ))}
            <div className="rebuild-actions">
              <a className="button" href={d.source.url} target="_blank" rel="noreferrer">Data: {d.source.label} ↗</a>
              {d.code.map((c) => (
                <a key={c.url} className="button secondary" href={c.url} target="_blank" rel="noreferrer">{c.label} ↗</a>
              ))}
              {d.example && (
                <a className="button secondary" href={`${EXAMPLE_URL}/${d.example}`} target="_blank" rel="noreferrer">Example {d.example} ↗</a>
              )}
            </div>
            {d.python && (
              <details className="options">
                <summary>In Python</summary>
                <pre><code>{d.python}</code></pre>
              </details>
            )}
            <p className="muted">Check: {d.check}</p>
          </li>
        ))}
      </ol>
    </article>
  );
}
