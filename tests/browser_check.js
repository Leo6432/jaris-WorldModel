// Petit outil pour tests/test_browser.py : fait tourner versions/jaris.js dans Node et renvoie ses résultats en JSON.
const fs = require('fs'), J = require('../versions/jaris.js');
const job = JSON.parse(fs.readFileSync(0, 'utf8')), out = {};
const safe = f => { try { return f(); } catch (e) { if (e instanceof J.Unknown) return { unknown: e.message }; throw e; } };
if (job.programs) out.programs = job.programs.map(code => safe(() => { const c = J.canon(code); return { canon: c, ...J.trace(c) }; }));
if (job.find) out.find = job.find.map(t => J.findCode(t));
if (job.encode) out.encode = job.encode.map(([q, code]) => J.dialog(q, code));
if (job.weights) {
  const b = fs.readFileSync(job.weights), net = new J.Net(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), job.config);
  if (job.prompts) out.written = job.prompts.map(ids => { const o = []; for (const e of net.write(ids)) if (e.token !== undefined) o.push(e.token); return o; });
  if (job.messages) out.replies = job.messages.map(m => [...J.reply(net, m)].filter(e => e[0] !== 'lit'));
}
console.log(JSON.stringify(out, (k, v) => typeof v === 'bigint' ? Number(v) : v));
