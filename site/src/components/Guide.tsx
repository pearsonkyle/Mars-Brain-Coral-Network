import { useEffect, useState } from "react";

/** A short, dismissible walkthrough shown the first time someone opens a page. */
export interface GuideStep {
  title: string;
  body: string;
}

export const GUIDES: Record<"map" | "classify", GuideStep[]> = {
  map: [
    {
      title: "Explore the search",
      body: "Each dot is a HiRISE image the network searched. Green: people confirmed brain coral. Orange: the classifier flagged it. Grey: nothing found. Scroll to zoom, drag to pan.",
    },
    {
      title: "Open an image",
      body: "Click a dot (or type an id like ESP_016287_2205 in Find) to see its thumbnail with the classifier mask on top. Each green square is a 128 m tile.",
    },
    {
      title: "Run it yourself",
      body: "In the image card, press “Run the classifier on it”. You'll download the image from HiRISE and process it here, in your browser.",
    },
  ],
  classify: [
    {
      title: "1. Download the image",
      body: "Type a HiRISE id and click “RED .JP2” and “.LBL” to download them from HiRISE (about 1 GB). HiRISE doesn't let other sites fetch the file for you.",
    },
    {
      title: "2. Open it here",
      body: "Drop both files on the page or press “Open .JP2 (+ .LBL)”. Nothing is uploaded: the page reads only the 1 m/px part of the file, on your computer.",
    },
    {
      title: "3. Read the result",
      body: "Brain coral tiles turn green as they're classified (about half a minute). Scroll to zoom; the scale bar shows 100 m. Download the mask as a PNG when it's done.",
    },
  ],
};

const KEY = (page: string) => `guide-seen:${page}`;

function seen(page: string): boolean {
  try {
    return localStorage.getItem(KEY(page)) === "1";
  } catch {
    return false;
  }
}

function markSeen(page: string): void {
  try {
    localStorage.setItem(KEY(page), "1");
  } catch {
    // private mode: show it again next time
  }
}

/** ``reopen``: bump it to show the guide again (the "?" button). */
export function Guide({ page, reopen = 0 }: { page: keyof typeof GUIDES; reopen?: number }) {
  const steps = GUIDES[page];
  const [visible, setVisible] = useState(() => !seen(page));
  const [i, setI] = useState(0);

  useEffect(() => {
    if (reopen) {
      setI(0);
      setVisible(true);
    }
  }, [reopen]);

  if (!visible) return null;
  const close = () => {
    markSeen(page);
    setVisible(false);
  };
  const step = steps[i];
  return (
    <div className="guide" role="dialog" aria-live="polite" aria-label="Getting started">
      <div className="guide-head">
        <span className="guide-count">
          {i + 1} / {steps.length}
        </span>
        <button className="guide-x" onClick={close} aria-label="Close guide">×</button>
      </div>
      <h3>{step.title}</h3>
      <p>{step.body}</p>
      <div className="guide-dots" aria-hidden="true">
        {steps.map((_, k) => (
          <span key={k} className={k === i ? "on" : ""} />
        ))}
      </div>
      <div className="guide-actions">
        <button className="ghost" onClick={close}>Skip</button>
        {i > 0 && <button className="ghost" onClick={() => setI(i - 1)}>Back</button>}
        {i < steps.length - 1 ? (
          <button onClick={() => setI(i + 1)}>Next</button>
        ) : (
          <button onClick={close}>Got it</button>
        )}
      </div>
    </div>
  );
}
