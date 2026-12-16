import { useEffect, useState } from "react";

export interface Route {
  page: "map" | "story" | "classify" | "heave" | "about";
  params: URLSearchParams;
}

/** Hash routes (#/map, #/classify?id=...) so the static site works from any folder. */
export function parseHash(hash: string): Route {
  const [path, query = ""] = hash.replace(/^#\/?/, "").split("?");
  const page = path === "classify" || path === "about" || path === "story" || path === "heave" ? path : "map";
  return { page, params: new URLSearchParams(query) };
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
