import { useEffect, useState } from "react";
import { Guide } from "./components/Guide";
import { AboutPage } from "./pages/AboutPage";
import { ClassifyPage } from "./pages/ClassifyPage";
import { MapPage } from "./pages/MapPage";
import { HeavePage } from "./pages/HeavePage";
import { StoryPage } from "./pages/StoryPage";
import { useRoute } from "./router";

const REPO = "https://github.com/pearsonkyle/Mars-Brain-Coral-Network";
const GLOBE = `${import.meta.env.BASE_URL}globe/`;

/** The ice-stability globe is a separate app, built into /globe/ when present. */
function useGlobeAvailable(): boolean {
  const [ok, setOk] = useState(false);
  useEffect(() => {
    fetch(`${GLOBE}index.html`, { method: "HEAD" })
      .then((r) => setOk(r.ok && (r.headers.get("content-type") ?? "").includes("html")))
      .catch(() => setOk(false));
  }, []);
  return ok;
}

export function App() {
  const route = useRoute();
  const globe = useGlobeAvailable();
  const [help, setHelp] = useState(0);
  const id = route.params.get("id") ?? undefined;
  const tab = (page: string, label: string) => (
    <a href={`#/${page}`} className={route.page === page ? "on" : ""} aria-current={route.page === page ? "page" : undefined}>
      {label}
    </a>
  );
  return (
    <div className="shell">
      <nav className="topbar">
        <a className="brand" href="#/map">
          <span className="planet" aria-hidden="true" />
          Mars Brain Coral
        </a>
        <div className="tabs">
          {tab("map", "Map")}
          {tab("story", "The story")}
          {tab("classify", "Classify an image")}
          {tab("heave", "Frost heave")}
          {globe && <a href={GLOBE}>Ice globe</a>}
          {tab("about", "About")}
        </div>
        {(route.page === "map" || route.page === "classify") && (
          <button className="help" onClick={() => setHelp((n) => n + 1)} aria-label="Show the guide" title="Show the guide">?</button>
        )}
        <a className="gh" href={REPO} target="_blank" rel="noreferrer">GitHub ↗</a>
      </nav>
      <div className="content">
        {route.page === "map" && <MapPage key={id ?? "map"} initialId={id} />}
        {route.page === "classify" && <ClassifyPage key={id ?? "classify"} initialId={id} />}
        {route.page === "about" && <AboutPage />}
        {route.page === "story" && <StoryPage />}
        {route.page === "heave" && <HeavePage />}
        {(route.page === "map" || route.page === "classify") && <Guide key={`guide-${route.page}`} page={route.page} reopen={help} />}
      </div>
    </div>
  );
}
