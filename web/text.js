// Transforme le texte du modèle (Markdown) en HTML sûr : tout est échappé d'abord.
const Text = (() => {
  const esc = s => s.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const inline = s => esc(s).split(/(`[^`]+`)/).map(p => p[0] === '`' && p.length > 2 ? `<code>${p.slice(1, -1)}</code>`
    : p.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/(^|[\s(])\*([^*\s][^*]*)\*/g, '$1<em>$2</em>')
      .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')).join('');

  // découpe en morceaux : { text } ou { lang, code, open } (open = bloc pas encore fermé)
  function parts(md) {
    const out = [], re = /^ *```([^\n`]*)\n([\s\S]*?)(?:^ *```[ \t]*$|(?![\s\S]))/gm;
    let at = 0, m;
    while ((m = re.exec(md))) {
      if (m.index > at) out.push({ text: md.slice(at, m.index) });
      out.push({ lang: m[1].trim().toLowerCase().split(' ')[0], code: m[2].replace(/\n$/, ''), open: !/```[ \t]*$/.test(m[0].slice(3)) });
      at = re.lastIndex;
      if (!m[0]) break;
    }
    if (at < md.length) out.push({ text: md.slice(at) });
    return out;
  }

  function html(text) {
    const out = []; let list = '', para = [], table = [];
    const flush = () => {
      if (para.length) out.push('<p>' + para.map(inline).join('<br>') + '</p>');
      if (table.length) out.push('<table>' + table.filter(r => !/^[\s|:-]+$/.test(r)).map((r, i) => '<tr>' + r.replace(/^\s*\||\|\s*$/g, '').split('|')
        .map(c => i ? `<td>${inline(c.trim())}</td>` : `<th>${inline(c.trim())}</th>`).join('') + '</tr>').join('') + '</table>');
      para = []; table = [];
    };
    const close = () => { if (list) out.push(`</${list}>`); list = ''; };
    for (const line of text.split('\n')) {
      const li = line.match(/^\s*(?:([-*+])|\d+[.)])\s+(.*)/), h = line.match(/^#{1,6}\s+(.*)/);
      if (li) {
        flush(); const kind = li[1] ? 'ul' : 'ol';
        if (list !== kind) { close(); out.push(`<${kind}>`); list = kind; }
        out.push(`<li>${inline(li[2])}</li>`);
      } else if (h) { flush(); close(); out.push(`<h3>${inline(h[1])}</h3>`); }
      else if (/^\s*\|.*\|/.test(line)) { if (!table.length) flush(); close(); table.push(line); }
      else if (!line.trim() || /^-{3,}$/.test(line)) flush();
      else { if (table.length) flush(); if (list && !/^\s/.test(line)) close(); para.push(line); }
    }
    flush(); close();
    return out.join('');
  }

  const WORDS = 'and as assert async await break case class const continue def del do elif else except export extends finally for from function if import in is lambda let new nonlocal not of or pass raise return switch throw try var while with yield None True False null true false self this'.split(' ');
  const TOKEN = /("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`)|(#[^\n]*|\/\/[^\n]*|\/\*[\s\S]*?\*\/)|\b(\d[\w.]*)\b|\b([A-Za-z_]\w*)\b/g;
  function color(code, lang) {
    if (!/^(py|python|js|javascript|ts|typescript|java|c|cpp|c\+\+)$/.test(lang)) return esc(code);
    const py = lang.startsWith('py'); let out = '', at = 0;
    for (const m of code.matchAll(TOKEN)) {
      if (m[2] && (py ? m[2][0] !== '#' : m[2][0] === '#')) continue;
      const k = m[1] ? 's' : m[2] ? 'c' : m[3] ? 'n' : WORDS.includes(m[4]) ? 'k' : '';
      out += esc(code.slice(at, m.index)) + (k ? `<span class="${k}">${esc(m[0])}</span>` : esc(m[0]));
      at = m.index + m[0].length;
    }
    return out + esc(code.slice(at));
  }

  // le résultat annoncé par le modèle : dernier bloc, sinon tout le texte
  const clean = s => s.trim().split('\n').map(l => l.trimEnd()).join('\n');
  const answer = md => { const b = parts(md).filter(p => p.code !== undefined); return clean(b.length ? b.at(-1).code : md); };
  return { esc, parts, html, color, clean, answer };
})();
if (typeof module !== 'undefined') module.exports = Text;
