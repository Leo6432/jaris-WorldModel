{
const $ = id => document.getElementById(id);
const store = { get(k, d) { try { return JSON.parse(localStorage[k]) ?? d; } catch { return d; } }, set(k, v) { try { localStorage[k] = JSON.stringify(v); } catch {} } };

const SYSTEM = `Tu es Jaris, un assistant qui discute et qui code. Tu tournes sur l'ordinateur de l'utilisateur.
Réponds dans la langue de l'utilisateur, avec des explications brèves et claires.
Si on te demande du code, donne un seul bloc complet qui marche tel quel. En Python, donne aux variables des valeurs d'exemple au lieu d'utiliser input(), et montre le résultat avec print(). Le programme sera lancé juste après ta réponse : c'est cette exécution qui donnera le résultat. Pour une page ou un jeu, écris un seul fichier HTML avec son CSS et son JavaScript.`;
const IMAGINE = `Sans exécuter ce programme Python, suis-le pas à pas : note brièvement la valeur des variables à chaque étape. Termine par exactement ce qu'il affiche, dans un bloc \`\`\`text.`;
const IDEAS = ['Écris un programme qui trouve les nombres premiers jusqu’à 50', 'Explique-moi la récursivité avec un exemple', 'Fais un mini-jeu de Snake en HTML'];
const LANGS = { py: 'Python', python: 'Python', js: 'JavaScript', javascript: 'JavaScript', html: 'HTML', css: 'CSS', bash: 'Terminal', sh: 'Terminal', text: 'Texte' };
const UNTESTABLE = /\binput\s*\(|^\s*(?:import|from)\s+(tkinter|pygame|turtle|requests|flask|django|cv2|selenium|socket|subprocess|threading|multiprocessing)\b/m;

let chats = store.get('jaris-chats', []), chat = null, busy = null, score = store.get('jaris-score', { n: 0, ok: 0 });
const save = () => { chats = chats.filter(c => c.msgs.length).slice(-60); store.set('jaris-chats', chats); };

// --- parler au modèle ---
async function talk(messages, opt, on) {
  const r = await fetch('/api/chat', { method: 'POST', body: JSON.stringify({ messages, ...opt }), signal: busy.signal });
  const read = r.body.pipeThrough(new TextDecoderStream()).getReader(); let rest = '';
  for (;;) {
    const { done, value } = await read.read(); if (done) break;
    const lines = (rest + value).split('\n'); rest = lines.pop();
    for (const l of lines) on(...JSON.parse(l));
  }
}
function history(upto) {                         // la conversation, avec les vrais résultats des programmes
  const out = []; let real = '';
  for (const m of chat.msgs.slice(0, upto)) {
    if (m.role === 'user') { out.push({ role: 'user', content: real + m.text }); real = ''; }
    else if (m.text) {
      out.push({ role: 'assistant', content: m.text });
      real = m.world?.real !== undefined && !m.world.err ? `[Le programme a vraiment affiché :\n${m.world.real.slice(0, 1500)}]\n\n` : '';
    }
  }
  let size = 0, k = out.length;
  while (k > 0 && (size += out[k - 1].content.length) < 30000) k--;
  while (k < out.length - 1 && out[k].role !== 'user') k++;
  return [{ role: 'system', content: SYSTEM }, ...out.slice(Math.min(k, out.length - 1))];
}

// --- exécuter le code dans le bac à sable ---
let worker, boot;
function python() {
  if (worker) return boot;
  worker = new Worker('python-worker.js', { type: 'module' });
  return boot = new Promise((ok, ko) => { worker.onmessage = e => e.data.ready ? ok() : ko(new Error(`Python ne se charge pas : ${e.data.broken}. Vérifie ta connexion internet.`)); worker.onerror = () => ko(new Error('Python ne démarre pas.')); });
}
async function run(code) {
  try { await python(); } catch (e) { worker = null; return { impossible: e.message }; }
  return new Promise(done => {
    const stop = setTimeout(() => { worker.terminate(); worker = null; done({ out: '', err: 'Arrêté : le programme tourne depuis plus de 15 secondes.' }); }, 15000);
    worker.onmessage = e => { clearTimeout(stop); done(e.data); };
    worker.postMessage(code);
  });
}

// --- le world model : imaginer, vérifier, comparer ---
async function check(m, code) {
  const w = m.world = { state: 'imagine', steps: '', imagined: '' };
  if (UNTESTABLE.test(code)) { w.state = 'impossible'; w.why = 'Ce programme a besoin du clavier, d’une fenêtre ou du réseau : lance-le sur ton ordinateur.'; return paint(m); }
  python().catch(() => {}); paint(m);
  await talk([{ role: 'user', content: `${IMAGINE}\n\n\`\`\`python\n${code}\n\`\`\`` }], { temperature: 0, limite: 1500 }, (k, t) => { if (k === 'texte') { w.steps += t; paint(m); } });
  w.imagined = Text.answer(w.steps); w.state = 'lance'; paint(m);
  const r = await run(code);
  if (r.impossible || /ModuleNotFoundError/.test(r.err)) { w.state = 'impossible'; w.why = r.impossible || 'Il manque une bibliothèque dans le bac à sable : lance-le sur ton ordinateur.'; return paint(m); }
  w.real = Text.clean(r.out); w.err = r.err;
  w.state = r.err ? 'erreur' : w.real === w.imagined ? 'juste' : 'surprise';
  score.n++; if (w.state === 'juste') score.ok++; store.set('jaris-score', score); showScore(); paint(m);
  fetch('/api/experience', { method: 'POST', body: JSON.stringify({ code, imagine: w.imagined, reel: w.real + (r.err ? '\n' + r.err : ''), verdict: w.state }) }).catch(() => {});
}
const pythonIn = m => Text.parts(m.text).filter(p => /^(py|python|python3)$/.test(p.lang ?? '') && !p.open).at(-1)?.code;

async function answer() {
  const m = { role: 'assistant', text: '', thought: '' }; chat.msgs.push(m); add(m);
  await talk(history(chat.msgs.length - 1), { temperature: .6, reflechir: $('think').checked, limite: 6000 }, (k, t) => {
    if (k === 'texte') m.text += t; else if (k === 'pensée') m.thought += t; else if (k === 'coupé') m.cut = true; else m.error = t;
    paint(m, true);
  });
  m.done = true; paint(m);
  return m;
}
async function ask(text) {
  if (busy || !text.trim()) return;
  if (!chat) { chat = { id: Date.now(), title: text.trim().slice(0, 60), msgs: [] }; chats.push(chat); $('chat').innerHTML = ''; }
  const mine = { role: 'user', text: text.trim() }; chat.msgs.push(mine); add(mine);
  busy = new AbortController(); buttons(); showList(); follow = true; scroll();
  try {
    for (let essai = 0; ; essai++) {
      const m = await answer(), code = pythonIn(m);
      if (m.error || !code || !$('verify').checked) break;
      await check(m, code);
      if (m.world.state !== 'erreur' || essai === 2) break;
      const fix = { role: 'user', auto: true, text: `Ton programme a planté :\n${m.world.err.slice(-1200)}\nExplique l'erreur en une phrase, puis donne le programme complet corrigé.` };
      chat.msgs.push(fix); add(fix);
    }
  } catch (e) {
    const m = chat.msgs.at(-1);
    if (m.role === 'assistant') { m.done = true; if (e.name !== 'AbortError') m.error = 'Connexion à Jaris perdue. Vérifie que jaris.py tourne toujours.'; if (/^(imagine|lance)$/.test(m.world?.state)) delete m.world; paint(m); }
  } finally { busy = null; buttons(); save(); }
}

// --- affichage ---
const VERDICT = { imagine: 'Jaris imagine ce que son code va afficher…', lance: 'Vérification…', juste: 'Bien deviné : le résultat est celui qu’il avait imaginé', surprise: 'Surprise : le vrai résultat est différent', erreur: 'Le programme a planté', impossible: 'Pas testé ici' };
const nodes = new WeakMap();
function add(m) { const d = document.createElement('div'); d.className = 'msg' + (m.role === 'user' && !m.auto ? ' me' : ''); nodes.set(m, d); $('chat').append(d); paint(m); }
let queued = new Set();
function paint(m, soon) {                        // pendant l'écriture, au plus un dessin par image
  if (soon) { if (!queued.has(m)) { queued.add(m); requestAnimationFrame(() => { if (queued.delete(m)) draw(m); }); } return; }
  queued.delete(m); draw(m);
}
function draw(m) {
  const d = nodes.get(m); if (!d) return;
  if (m.role === 'user') { if (m.auto) d.innerHTML = '<p class="err">Le programme a planté : Jaris cherche l’erreur et corrige.</p>'; else d.textContent = m.text; return scroll(); }
  const w = m.world, open = [...d.querySelectorAll('details')].map(x => x.open);
  d.innerHTML = (m.thought ? `<details><summary>Réflexion</summary>${Text.esc(m.thought.trim())}</details>` : '')
    + Text.parts(m.text).map((p, i) => p.code === undefined ? Text.html(p.text)
      : `<div class="code"><div><span>${Text.esc(LANGS[p.lang] ?? p.lang)}</span>${p.open && !m.done ? '' : `<button data-do="copy" data-i="${i}">Copier</button>${/^(py|python|python3)$/.test(p.lang) ? `<button data-do="run" data-i="${i}">Lancer</button>` : p.lang === 'html' ? `<button data-do="view" data-i="${i}">Voir</button>` : ''}`}</div><pre><code>${Text.color(p.code, p.lang)}</code></pre></div>`).join('')
    + (!m.text && !m.done ? '<p class="err" style="color:var(--dim)">Jaris réfléchit…</p>' : '')
    + (m.cut ? '<p class="err">Réponse trop longue, coupée ici. Demande « continue ».</p>' : '')
    + (m.error ? `<p class="err">Problème : ${Text.esc(m.error)}</p>` : '')
    + (w ? `<div class="world ${w.state}"><b>${VERDICT[w.state]}</b>${w.state === 'impossible' ? `<section>${Text.esc(w.why)}</section>` : `<div><section><h4>Imaginé</h4><pre>${Text.esc(w.state === 'imagine' ? w.steps.slice(-400) || '…' : w.imagined || '(rien)')}</pre></section><section><h4>En vrai</h4><pre>${w.real === undefined ? '…' : Text.esc((w.real + (w.err ? '\n' + w.err : '')).trim() || '(rien)')}</pre></section></div>`}</div>` : '');
  d.querySelectorAll('details').forEach((x, i) => x.open = open[i] ?? false);
  scroll();
}
$('chat').addEventListener('click', async e => {
  const b = e.target.closest('[data-do]'); if (!b) return;
  const m = chat.msgs.find(x => nodes.get(x)?.contains(b)), p = Text.parts(m.text)[b.dataset.i];
  if (b.dataset.do === 'copy') { await navigator.clipboard.writeText(p.code); b.textContent = 'Copié'; setTimeout(() => b.textContent = 'Copier', 1200); }
  if (b.dataset.do === 'view') {
    const box = b.closest('.code'), old = box.querySelector('iframe'); b.textContent = old ? 'Voir' : 'Fermer';
    if (old) return old.remove();
    const f = document.createElement('iframe'); f.sandbox = 'allow-scripts'; f.title = 'Aperçu'; f.srcdoc = p.code; box.append(f); f.focus();
  }
  if (b.dataset.do === 'run' && !busy) { busy = new AbortController(); buttons(); try { await check(m, p.code); } catch { delete m.world; paint(m); } finally { busy = null; buttons(); save(); } }
});
let follow = true;
$('chat').addEventListener('scroll', () => { const c = $('chat'); follow = c.scrollHeight - c.scrollTop - c.clientHeight < 60; });
function scroll() { if (follow) $('chat').scrollTop = $('chat').scrollHeight; }
function buttons() { $('send').textContent = busy ? 'Stop' : 'Envoyer'; }
function showScore() {
  if (!score.n) return;
  $('score').textContent = Math.round(100 * score.ok / score.n) + ' %';
  $('scoretext').textContent = `de prédictions justes (${score.ok} sur ${score.n})`;
}
function showList() {
  $('list').innerHTML = [...chats].reverse().map(c => `<div class="${c === chat ? 'here' : ''}"><button data-id="${c.id}">${Text.esc(c.title)}</button><button data-del="${c.id}" aria-label="Supprimer">×</button></div>`).join('');
}
function openChat(c) {
  if (busy) busy.abort();
  chat = c; $('side').classList.remove('open'); $('menu').setAttribute('aria-expanded', false); $('chat').innerHTML = ''; showList(); follow = true;
  if (c) { c.msgs.forEach(m => { m.done = true; add(m); }); return; }
  $('chat').innerHTML = `<div class="hello"><h2>Salut, moi c’est Jaris.</h2><p>Je discute et je code. Avant de lancer un programme, j’imagine ce qu’il va afficher, puis je vérifie si j’avais raison.</p><div class="ideas">${IDEAS.map(i => `<button>${i}</button>`).join('')}</div></div>`;
  $('chat').querySelectorAll('.ideas button').forEach(b => b.onclick = () => ask(b.textContent));
}
$('list').onclick = e => {
  const { id, del } = e.target.dataset;
  if (del) { const c = chats.find(x => x.id == del); chats = chats.filter(x => x !== c); store.set('jaris-chats', chats); c === chat ? openChat(null) : showList(); }
  else if (id) openChat(chats.find(x => x.id == id));
};
$('new').onclick = () => { openChat(null); $('box').focus(); };
$('menu').onclick = () => $('menu').setAttribute('aria-expanded', $('side').classList.toggle('open'));
document.addEventListener('pointerdown', e => { if (!e.target.closest('#side,#menu')) $('side').classList.remove('open'); });
const box = $('box'), grow = () => { box.style.height = 'auto'; box.style.height = box.scrollHeight + 4 + 'px'; };
box.oninput = grow;
box.onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('form').requestSubmit(); } };
$('form').onsubmit = e => { e.preventDefault(); if (busy) return busy.abort(); const t = box.value; box.value = ''; grow(); ask(t); };
for (const k of ['verify', 'think']) { $(k).checked = store.get('jaris-' + k, k === 'verify'); $(k).onchange = () => store.set('jaris-' + k, $(k).checked); }

(async function state() {
  let s; try { s = await (await fetch('/api/etat')).json(); } catch { s = { etat: 'coupé' }; }
  $('state').textContent = { 'prêt': `Modèle prêt : ${s.modele}`, charge: 'Le modèle se charge (ou se télécharge la première fois)…', 'arrêté': 'Le moteur s’est arrêté : regarde data/moteur.log', 'coupé': 'Jaris ne tourne plus : relance jaris.py' }[s.etat];
  setTimeout(state, s.etat === 'prêt' ? 15000 : 2000);
})();
showScore(); openChat(null); buttons();
}
