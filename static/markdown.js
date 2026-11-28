// Minimal, safe Markdown renderer for model answers: everything is HTML-escaped first,
// then a small set of constructs (headings, lists, tables, code, emphasis) is restored.
(function () {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  function inline(text) {
    const codes = [];
    let s = esc(text).replace(/`([^`]+)`/g, (_, c) => `\u0000${codes.push(c) - 1}\u0000`);
    s = s
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?!\w)/g, "$1<em>$2</em>")
      .replace(/\(pages?\s+([\d,\s–-]+?)\)/gi, (_, pages) =>
        pages.split(/[,\s]+/).filter(Boolean).map((p) =>
          /^\d+$/.test(p) ? `<button type="button" class="cite" data-page="${p}">p. ${p}</button>` : p).join(" "));
    return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[i]}</code>`);
  }

  const cells = (line) => line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  const isSeparator = (line) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line);
  const listItem = /^(\s*)([-*•]|\d+[.)])\s+(.*)$/;

  window.renderMarkdown = function (src) {
    const lines = (src || "").replace(/\r/g, "").split("\n");
    const out = [];
    let para = [];
    const flush = () => { if (para.length) { out.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; } };

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (/^\s*```/.test(line)) {
        flush();
        const body = [];
        while (++i < lines.length && !/^\s*```/.test(lines[i])) body.push(lines[i]);
        out.push(`<pre><code>${esc(body.join("\n"))}</code></pre>`);
      } else if (/^\s*$/.test(line)) {
        flush();
      } else if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) {
        flush(); out.push("<hr>");
      } else if (/^#{1,6}\s/.test(line)) {
        flush();
        const level = Math.min(line.match(/^#+/)[0].length + 2, 6);
        out.push(`<h${level}>${inline(line.replace(/^#+\s*/, ""))}</h${level}>`);
      } else if (line.includes("|") && i + 1 < lines.length && isSeparator(lines[i + 1])) {
        flush();
        const head = cells(line);
        i++;
        const rows = [];
        while (i + 1 < lines.length && lines[i + 1].includes("|") && lines[i + 1].trim()) rows.push(cells(lines[++i]));
        out.push(`<div class="table-wrap"><table><thead><tr>${head.map((c) => `<th>${inline(c)}</th>`).join("")}</tr></thead><tbody>` +
          rows.map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("") + "</tbody></table></div>");
      } else if (listItem.test(line)) {
        flush();
        const ordered = /\d/.test(line.match(listItem)[2]);
        const items = [];
        i--;
        while (i + 1 < lines.length && (listItem.test(lines[i + 1]) || (/^\s{2,}\S/.test(lines[i + 1]) && items.length))) {
          const next = lines[++i];
          const m = next.match(listItem);
          if (m && !m[1].length && /\d/.test(m[2]) !== ordered) { i--; break; }  // list type changed
          if (m) items.push({ indent: m[1].length > 1, text: m[3] });
          else items[items.length - 1].text += " " + next.trim();
        }
        const tag = ordered ? "ol" : "ul";
        out.push(`<${tag}>${items.map((it) => `<li${it.indent ? ' class="nested"' : ""}>${inline(it.text)}</li>`).join("")}</${tag}>`);
      } else {
        para.push(line.trim());
      }
    }
    flush();
    return out.join("");
  };
})();
