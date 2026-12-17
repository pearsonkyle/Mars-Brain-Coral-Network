import { useEffect, useState } from "react";

export type Page = "explore" | "story" | "analyze" | "methods";
export const ANALYZE_TABS = ["rebuild", "process", "apart", "classify", "estimate", "label", "time", "heave", "cells"] as const;
export type AnalyzeTab = (typeof ANALYZE_TABS)[number];
export const METHOD_TABS = ["methods", "training", "data", "validation", "reproduce", "references", "cite"] as const;
export type MethodTab = (typeof METHOD_TABS)[number];

export interface Route {
  page: Page;
  /** Analyze or Methods tab; empty on Explore and Story. */
  tab: AnalyzeTab | MethodTab | "";
  params: URLSearchParams;
}

/** Older links (#/map, #/classify, #/heave, #/about) keep working. */
const ALIASES: Record<string, [Page, Route["tab"]]> = {
  "": ["explore", ""],
  map: ["explore", ""],
  explore: ["explore", ""],
  story: ["story", ""],
  classify: ["analyze", "classify"],
  heave: ["analyze", "heave"],
  about: ["methods", "methods"],
};

/** Hash routes (#/explore, #/analyze/classify?id=...) so the static site works from any folder. */
export function parseHash(hash: string): Route {
  const [path, query = ""] = hash.replace(/^#\/?/, "").split("?");
  const [head = "", sub = ""] = path.split("/").filter(Boolean);
  const params = new URLSearchParams(query);
  if (head === "analyze") {
    const tab = (ANALYZE_TABS as readonly string[]).includes(sub) ? (sub as AnalyzeTab) : "rebuild";
    return { page: "analyze", tab, params };
  }
  if (head === "methods") {
    const tab = (METHOD_TABS as readonly string[]).includes(sub) ? (sub as MethodTab) : "methods";
    return { page: "methods", tab, params };
  }
  const [page, tab] = ALIASES[head] ?? ["explore", ""];
  return { page, tab, params };
}

export function hrefFor(page: Page, tab?: Route["tab"], query?: string): string {
  const base = page === "analyze" || page === "methods" ? `#/${page}/${tab || (page === "analyze" ? "classify" : "methods")}` : `#/${page}`;
  return query ? `${base}?${query}` : base;
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parseHash(location.hash));
  useEffect(() => {
    const on = () => setRoute(parseHash(location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return route;
}
