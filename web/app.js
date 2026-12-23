{
const $ = id => document.getElementById(id);
const store = { get(k, d) { try { return JSON.parse(localStorage[k]) ?? d; } catch { return d; } }, set(k, v) { try { localStorage[k] = JSON.stringify(v); } catch {} } };
const IDEAS = [
  { label: 'Écris un programme qui affiche la table de 7' },
  { label: 'Que va afficher ce programme ?', text: 'Que va afficher ce programme ?\nx = 3\nfor i in range(4):\n    x = x * 2 - i\nprint(x)' },
  { label: 'Écris le mot robot à l’envers' },
  { label: 'Qui es-tu ?' },
];
const VERDICT = { imagine: 'Jaris imagine ce que le programme va faire…', juste: 'Bien imaginé : le vrai Python affiche la même chose', surprise: 'Surprise : le vrai Python affiche autre chose', erreur: 'Le programme a planté' };

let chats = store.get('jaris0-chats', []), chat = null, busy = null, score = store.get('jaris0-score', { n: 0, ok: 0 });
const save = () => { chats = chats.filter(c => c.msgs.length).slice(-60); store.set('jaris0-chats', chats); };

async function ask(text) {
  if (busy || !text.trim()) return;
  if (!chat) { chat = { id: Date.now(), title: text.trim().split('\n')[0].slice(0, 60), msgs: [] }; chats.push(chat); $('chat').innerHTML = ''; }
  const mine = { role: 'user', text: text.trim() }, m = { role: 'jaris', text: '' };
  chat.msgs.push(mine, m); add(mine); add(m);
  busy = new AbortController(); buttons(); showList(); follow = true; scroll();
  try {
    const messages = chat.msgs.slice(0, -1).map(x => ({ role: x.role === 'user' ? 'toi' : 'jaris', text: x.text || '…' }));
    const r = await fetch('/api/chat', { method: 'POST', body: JSON.stringify({ messages }), signal: busy.signal });
    const read = r.body.pipeThrough(new TextDecoderStream()).getReader(); let rest = '';
    for (;;) {
      const { done, value } = await read.read(); if (done) break;
      const lines = (rest + value).split('\n'); rest = lines.pop();
      for (const l of lines) {
        const [kind, x] = JSON.parse(l);
        if (kind === 'texte') m.text += x;
        else if (kind === 'note') m.note = x;
        else if (kind === 'monde') m.world = { code: x, steps: '', state: 'imagine' };
        else if (kind === 'trace') m.world.steps += x;
        else if (kind === 'verdict') {
          Object.assign(m.world, x, { state: x.verdict });
          score.n++; if (x.verdict === 'juste') score.ok++; store.set('jaris0-score', score); showScore();
        }
        paint(m, true);
      }
    }
  } catch (e) {
    if (e.name !== 'AbortError') m.note = 'Connexion à Jaris perdue. Vérifie que chat.py tourne toujours.';
    if (m.world?.state === 'imagine') m.world.state = 'coupe';
  } finally { m.done = true; paint(m); busy = null; buttons(); save(); }
}

// --- affichage ---
const nodes = new WeakMap(), queued = new Set();
function add(m) { const d = document.createElement('div'); d.className = 'msg' + (m.role === 'user' ? ' me' : ''); nodes.set(m, d); $('chat').append(d); paint(m); }
function paint(m, soon) {                        // pendant l'écriture, au plus un dessin par image
  if (soon) { if (!queued.has(m)) { queued.add(m); requestAnimationFrame(() => { if (queued.delete(m)) draw(m); }); } return; }
  queued.delete(m); draw(m);
}
function steps(w) {                              // ce que Jaris a imaginé ligne par ligne ; la première erreur est marquée
  const mine = w.steps.split('\nSortie :\n')[0].split('\n'), truth = w.vraie_trace;
  const wrong = truth ? mine.findIndex((l, i) => l !== truth[i]) : -1;
  return mine.map((l, i) => i === wrong ? `<mark>${Text.esc(l)}</mark>${truth[i] !== undefined ? `\n<i>en vrai : ${Text.esc(truth[i])}</i>` : ''}` : Text.esc(l)).join('\n');
}
function draw(m) {
  const d = nodes.get(m); if (!d) return;
  if (m.role === 'user') { d.textContent = m.text; return scroll(); }
  const w = m.world, open = d.querySelector('details')?.open;
  d.innerHTML = Text.parts(m.text).map((p, i) => p.code === undefined ? Text.html(p.text)
      : `<div class="code"><div><span>Python</span><button data-copy="${i}">Copier</button></div><pre><code>${Text.color(p.code, 'python')}</code></pre></div>`).join('')
    + (!m.text && !w && !m.note && !m.done ? '<p class="dim">Jaris réfléchit…</p>' : '')
    + (m.note ? `<p class="note">${Text.esc(m.note)}</p>` : '')
    + (w ? `<div class="world ${w.state}"><b>${VERDICT[w.state] ?? 'Arrêté'}</b>`
      + `<details${open ?? w.state === 'imagine' ? ' open' : ''}><summary>Ce qu’il imagine, ligne par ligne</summary><pre>${steps(w)}</pre></details>`
      + (w.verdict ? `<div><section><h4>Imaginé</h4><pre>${Text.esc(w.imagine || '(rien)')}</pre></section><section><h4>En vrai</h4><pre>${Text.esc((w.reel + (w.erreur ? '\n' + w.erreur : '')).trim() || '(rien)')}</pre></section></div>` : '')
      + '</div>' : '');
  scroll();
}
$('chat').addEventListener('click', async e => {
  const b = e.target.closest('[data-copy]'); if (!b) return;
  const m = chat.msgs.find(x => nodes.get(x)?.contains(b));
  try { await navigator.clipboard.writeText(Text.parts(m.text)[b.dataset.copy].code); b.textContent = 'Copié'; } catch { b.textContent = 'Copie impossible'; }
  setTimeout(() => b.textContent = 'Copier', 1200);
});
let follow = true;
$('chat').addEventListener('scroll', () => { const c = $('chat'); follow = c.scrollHeight - c.scrollTop - c.clientHeight < 60; });
function scroll() { if (follow) $('chat').scrollTop = $('chat').scrollHeight; }
function buttons() { $('send').textContent = busy ? 'Stop' : 'Envoyer'; }
function showScore() {
  if (!score.n) return;
  $('score').textContent = Math.round(100 * score.ok / score.n) + ' %';
  $('scoretext').textContent = `de programmes bien imaginés (${score.ok} sur ${score.n})`;
}
function showList() {
  $('list').innerHTML = [...chats].reverse().map(c => `<div class="${c === chat ? 'here' : ''}"><button data-id="${c.id}">${Text.esc(c.title)}</button><button data-del="${c.id}" aria-label="Supprimer">×</button></div>`).join('');
}
function openChat(c) {
  if (busy) busy.abort();
  chat = c; $('side').classList.remove('open'); $('menu').setAttribute('aria-expanded', false); $('chat').innerHTML = ''; showList(); follow = true;
  if (c) { c.msgs.forEach(m => { m.done = true; add(m); }); return; }
  $('chat').innerHTML = `<div class="hello"><h2>Salut, moi c’est Jaris.</h2><p>Je suis un tout petit world model, créé de zéro. J’écris des petits programmes Python et j’imagine, ligne par ligne, ce qu’ils vont afficher. Le vrai Python vérifie ensuite si j’avais raison.</p><div class="ideas">${IDEAS.map((x, i) => `<button data-i="${i}">${x.label}</button>`).join('')}</div></div>`;
  $('chat').querySelectorAll('.ideas button').forEach(b => b.onclick = () => ask(IDEAS[b.dataset.i].text ?? IDEAS[b.dataset.i].label));
}
$('list').onclick = e => {
  const { id, del } = e.target.dataset;
  if (del) { const c = chats.find(x => x.id == del); chats = chats.filter(x => x !== c); store.set('jaris0-chats', chats); c === chat ? openChat(null) : showList(); }
  else if (id) openChat(chats.find(x => x.id == id));
};
$('new').onclick = () => { openChat(null); $('box').focus(); };
$('menu').onclick = () => $('menu').setAttribute('aria-expanded', $('side').classList.toggle('open'));
document.addEventListener('pointerdown', e => { if (!e.target.closest('#side,#menu')) $('side').classList.remove('open'); });
const box = $('box'), grow = () => { box.style.height = 'auto'; box.style.height = box.scrollHeight + 4 + 'px'; };
box.oninput = grow;
box.onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('form').requestSubmit(); } };
$('form').onsubmit = e => { e.preventDefault(); if (busy) return busy.abort(); const t = box.value; box.value = ''; grow(); ask(t); };

(async function state() {
  try {
    const s = await (await fetch('/api/etat')).json();
    const seen = s.jetons ? `${(s.jetons / 1e6).toLocaleString('fr-FR', { maximumFractionDigits: 0 })} millions de jetons lus` : `${s.exemples.toLocaleString('fr-FR')} exemples`;
    $('state').textContent = `Jaris ${s.version}, créé de zéro : ${(s.parametres / 1e6).toFixed(1).replace('.', ',')} millions de paramètres, ${String(s.minutes).replace('.', ',')} min d’entraînement, ${seen}.`;
    $('memory').hidden = !!s.memoire;
  } catch { $('state').textContent = 'Jaris ne tourne plus : relance chat.py'; }
  setTimeout(state, 15000);
})();
showScore(); openChat(null); buttons();
}
