/** A model's answer as HTML: a little Markdown (paragraphs, lists, bold, code, links), sanitized by DOMPurify. */
import DOMPurify from "dompurify";

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

function inline(s: string): string {
  return esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_m, text: string, url: string) =>
      /^(https?:\/\/|#\/)/i.test(url) ? `<a href="${url}"${url.startsWith("#") ? "" : ' target="_blank" rel="noreferrer"'}>${text}</a>` : text,
    );
}

export function toSafeHtml(md: string): string {
  const blocks = md.replace(/\r/g, "").split(/\n{2,}/);
  const html = blocks
    .map((b) => {
      const lines = b.split("\n");
      if (lines.every((l) => /^\s*[-*] /.test(l))) return `<ul>${lines.map((l) => `<li>${inline(l.replace(/^\s*[-*] /, ""))}</li>`).join("")}</ul>`;
      return `<p>${lines.map(inline).join("<br>")}</p>`;
    })
    .join("");
  return DOMPurify.sanitize(html, {
    ALLOWED_TAGS: ["p", "br", "ul", "li", "strong", "code", "a"],
    ALLOWED_ATTR: ["href", "target", "rel"],
    ALLOWED_URI_REGEXP: /^(https?:|#\/)/i,
  });
}
