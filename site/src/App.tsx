import { lazy, Suspense, useState } from "react";
import { Guide } from "./components/Guide";
import { MapPage } from "./pages/MapPage";
import { CLIMATE_SITE, REPO } from "./story/content";
import { type AnalyzeTab, hrefFor, type MethodTab, type Page, useRoute } from "./router";

const StoryPage = lazy(() => import("./pages/StoryPage").then((m) => ({ default: m.StoryPage })));
const ClassifyPage = lazy(() => import("./pages/ClassifyPage").then((m) => ({ default: m.ClassifyPage })));
const HeavePage = lazy(() => import("./pages/HeavePage").then((m) => ({ default: m.HeavePage })));
const EstimatePage = lazy(() => import("./pages/EstimatePage").then((m) => ({ default: m.EstimatePage })));
const LabelPage = lazy(() => import("./pages/LabelPage").then((m) => ({ default: m.LabelPage })));
const AssistantPanel = lazy(() => import("./assistant/AssistantPanel").then((m) => ({ default: m.AssistantPanel })));
const RebuildPage = lazy(() => import("./pages/RebuildPage").then((m) => ({ default: m.RebuildPage })));
const DataPage = lazy(() => import("./pages/DataPage").then((m) => ({ default: m.DataPage })));
const ApartPage = lazy(() => import("./pages/ApartPage").then((m) => ({ default: m.ApartPage })));
const TimePage = lazy(() => import("./pages/TimePage").then((m) => ({ default: m.TimePage })));
const CellsPage = lazy(() => import("./pages/CellsPage").then((m) => ({ default: m.CellsPage })));
const MethodsPage = lazy(() => import("./pages/MethodsPage").then((m) => ({ default: m.MethodsPage })));

const ANALYZE_LABEL: Record<AnalyzeTab, string> = {
  rebuild: "Rebuild it",
  process: "Process the data",
  apart: "What sets it apart",
  classify: "Classify an image",
  estimate: "Your own estimate",
  label: "Label images",
  time: "Through time",
  heave: "Frost heave model",
  cells: "Cell size",
};
const METHOD_LABEL: Record<MethodTab, string> = {
  methods: "Methods",
  training: "Training",
  data: "Data sources",
  validation: "Validation",
  reproduce: "Reproduce",
  references: "References",
  cite: "How to cite",
};

function SubNav<T extends string>({ page, tabs, labels, on }: { page: Page; tabs: readonly T[]; labels: Record<T, string>; on: string }) {
  return (
    <nav className="subnav" aria-label={`${page} sections`}>
      {tabs.map((t) => (
        <a key={t} href={hrefFor(page, t as AnalyzeTab | MethodTab)} className={on === t ? "on" : ""} aria-current={on === t ? "page" : undefined}>
          {labels[t]}
        </a>
      ))}
    </nav>
  );
}

export function App() {
  const route = useRoute();
  const [help, setHelp] = useState(0);
  const [asking, setAsking] = useState(false);
  const id = route.params.get("id") ?? undefined;
  const guide = route.page === "explore" ? "map" : route.page === "analyze" && route.tab === "classify" ? "classify" : null;
  const tab = (page: Page, label: string) => (
    <a href={hrefFor(page)} className={route.page === page ? "on" : ""} aria-current={route.page === page ? "page" : undefined}>
      {label}
    </a>
  );
  return (
    <div className="shell">
      <nav className="topbar" aria-label="Site">
        <a className="brand" href={hrefFor("explore")}>
          <span className="planet" aria-hidden="true" />
          Mars Brain Coral
        </a>
        <div className="tabs">
          {tab("explore", "Explore")}
          {tab("story", "Story")}
          {tab("analyze", "Analyze")}
          {tab("methods", "Methods")}
        </div>
        {guide && (
          <button className="help" onClick={() => setHelp((n) => n + 1)} aria-label="Show the guide" title="Show the guide">?</button>
        )}
        <button className="ask-open" onClick={() => setAsking(!asking)} aria-expanded={asking}>Ask</button>
        <a className="gh climate-link" href={CLIMATE_SITE} target="_blank" rel="noreferrer">Ice and climate ↗</a>
        <a className="gh" href={REPO} target="_blank" rel="noreferrer">Code ↗</a>
      </nav>
      <div className={route.page === "analyze" || route.page === "methods" ? "content with-sub" : "content"}>
        {route.page === "analyze" && <SubNav page="analyze" tabs={Object.keys(ANALYZE_LABEL) as AnalyzeTab[]} labels={ANALYZE_LABEL} on={route.tab} />}
        {route.page === "methods" && <SubNav page="methods" tabs={Object.keys(METHOD_LABEL) as MethodTab[]} labels={METHOD_LABEL} on={route.tab} />}
        <Suspense fallback={<p className="message">Loading…</p>}>
          <div className="page">
            {route.page === "explore" && <MapPage key={id ?? "map"} initialId={id} />}
            {route.page === "story" && <StoryPage />}
            {route.page === "analyze" && route.tab === "classify" && <ClassifyPage key={id ?? "classify"} initialId={id} />}
            {route.page === "analyze" && route.tab === "estimate" && <EstimatePage />}
            {route.page === "analyze" && route.tab === "label" && <LabelPage key={route.params.get("set") ?? "sample"} set={route.params.get("set") ?? undefined} />}
            {route.page === "analyze" && route.tab === "heave" && <HeavePage />}
            {route.page === "analyze" && route.tab === "rebuild" && <RebuildPage />}
            {route.page === "analyze" && route.tab === "process" && <DataPage />}
            {route.page === "analyze" && route.tab === "time" && <TimePage />}
            {route.page === "analyze" && route.tab === "apart" && <ApartPage />}
            {route.page === "analyze" && route.tab === "cells" && <CellsPage />}
            {route.page === "methods" && <MethodsPage tab={route.tab as MethodTab} />}
          </div>
        </Suspense>
        {guide && <Guide key={`guide-${guide}`} page={guide} reopen={help} />}
        {asking && (
          <Suspense fallback={null}>
            <AssistantPanel onClose={() => setAsking(false)} />
          </Suspense>
        )}
      </div>
    </div>
  );
}
