// Jaris dans le navigateur.
// Le même réseau que jaris/model.py et le même mini-Python que jaris/world.py, réécrits en JavaScript
// pour que la page des versions fasse tourner Jaris sans serveur.
// tests/test_browser.py vérifie que les deux écrivent exactement la même chose.
(function (root) {
'use strict';

// ---------- les jetons (jaris/tokenizer.py) ----------
const CHARS = '\n' + Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i)).join('') + 'àâäçéèêëîïôöùûüÿœæÀÂÇÉÈÊËÎÏÔÙÛŒ«»…–—€°→';
const YOU = 1, ME = 2, END = 3, CODE = 4, CODE_END = 5, UNK = 6, TAB = 7;
const IDS = new Map([...CHARS].map((c, i) => [c, i + 8]));
const SHOWN = ['', '', '', '', '\n```python\n', '\n```\n', '?', '    '];
const FIX = { '’': "'", '‘': "'", '“': '"', '”': '"', '\t': '    ', '\r': '', '\u00a0': ' ', '\u202f': ' ' };
const NL = IDS.get('\n'), SPACE = IDS.get(' ');

function encode(text) {
  const out = [];
  text.replace(/[’‘“”\t\r\u00a0\u202f]/g, c => FIX[c]).split('\n').forEach((line, k) => {
    const rest = line.replace(/^ +/, ''), pad = line.length - rest.length;
    if (k) out.push(NL);
    for (let i = 0; i < Math.floor(pad / 4); i++) out.push(TAB);
    for (let i = 0; i < pad % 4; i++) out.push(SPACE);
    for (const c of rest) out.push(IDS.get(c) ?? UNK);
  });
  return out;
}
function encodeCode(code, numbered) {
  const out = [];
  code.split('\n').forEach((line, k) => { if (k) out.push(NL); if (numbered) out.push(...encode(`${k + 1} `)); out.push(...encode(line)); });
  return out;
}
const piece = i => i < 8 ? SHOWN[i] : CHARS[i - 8];
const dialog = (question, code) => [YOU, ...encode(question), ...(code ? [CODE, ...encodeCode(code, true), CODE_END] : []), ME];

// ---------- le réseau (jaris/model.py) ----------
function erfc(x) {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806
    + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}
function matvec(w, x, rows, cols, out) {
  for (let i = 0, o = 0; i < rows; i++, o += cols) { let s = 0; for (let j = 0; j < cols; j++) s += w[o + j] * x[j]; out[i] = s; }
}
function rms(x, weight, out) {
  let s = 0; for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  const k = 1 / Math.sqrt(s / x.length + 1.1920929e-7);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * k * weight[i];
}

class Net {
  // buffer : les poids à la suite, dans l'ordre écrit par jaris/versions.py
  constructor(buffer, config) {
    const w = new Float32Array(buffer), D = config.dim; let o = 0;
    const take = n => { const a = w.subarray(o, o + n); o += n; return a; };
    this.config = config;
    this.embed = take(config.vocab * D);
    this.blocks = Array.from({ length: config.layers }, () => ({ n1: take(D), n2: take(D), qkv: take(3 * D * D), mix: take(D * D), up: take(4 * D * D), down: take(4 * D * D) }));
    this.norm = take(D);
    if (o !== w.length) throw new Error('fichier de poids inattendu');
    const half = D / config.heads / 2;
    this.cos = new Float32Array(config.context * half); this.sin = new Float32Array(config.context * half);
    for (let p = 0; p < config.context; p++) for (let j = 0; j < half; j++) {
      const a = p / Math.pow(10000, j / half); this.cos[p * half + j] = Math.cos(a); this.sin[p * half + j] = Math.sin(a);
    }
    this.K = this.blocks.map(() => new Float32Array(config.context * D)); this.V = this.blocks.map(() => new Float32Array(config.context * D));
    this.x = new Float32Array(D); this.a = new Float32Array(D); this.y = new Float32Array(D); this.t = new Float32Array(D);
    this.q3 = new Float32Array(3 * D); this.h4 = new Float32Array(4 * D); this.sc = new Float64Array(config.context);
    this.logits = new Float32Array(config.vocab); this.n = 0;
  }

  // Lit un jeton de plus et renvoie les scores du jeton suivant.
  step(token) {
    const { dim: D, heads: H, vocab } = this.config, hd = D / H, half = hd / 2, pos = this.n;
    const { x, a, y, t, q3, h4, sc } = this;
    x.set(this.embed.subarray(token * D, token * D + D));
    this.blocks.forEach((b, li) => {
      const K = this.K[li], V = this.V[li];
      rms(x, b.n1, a); matvec(b.qkv, a, 3 * D, D, q3);                   // q3 = question | clé | valeur
      for (let h = 0; h < H; h++) for (let j = 0; j < half; j++) {        // la position : on tourne q et k
        const c = this.cos[pos * half + j], s = this.sin[pos * half + j];
        for (let off = 0; off <= D; off += D) { const i = off + h * hd + 2 * j, u = q3[i], v = q3[i + 1]; q3[i] = u * c - v * s; q3[i + 1] = u * s + v * c; }
      }
      K.set(q3.subarray(D, 2 * D), pos * D); V.set(q3.subarray(2 * D), pos * D);
      const scale = 1 / Math.sqrt(hd);
      for (let h = 0; h < H; h++) {                                       // attention : regarder tous les jetons précédents
        const o = h * hd; let top = -Infinity, sum = 0;
        for (let p = 0; p <= pos; p++) { let s = 0; const kb = p * D + o; for (let j = 0; j < hd; j++) s += q3[o + j] * K[kb + j]; sc[p] = s * scale; if (sc[p] > top) top = sc[p]; }
        for (let p = 0; p <= pos; p++) sum += sc[p] = Math.exp(sc[p] - top);
        for (let j = 0; j < hd; j++) y[o + j] = 0;
        for (let p = 0; p <= pos; p++) { const g = sc[p] / sum, vb = p * D + o; for (let j = 0; j < hd; j++) y[o + j] += g * V[vb + j]; }
      }
      matvec(b.mix, y, D, D, t); for (let i = 0; i < D; i++) x[i] += t[i];
      rms(x, b.n2, a); matvec(b.up, a, 4 * D, D, h4);
      for (let i = 0; i < 4 * D; i++) h4[i] = 0.5 * h4[i] * erfc(-h4[i] / Math.SQRT2);
      matvec(b.down, h4, D, 4 * D, t); for (let i = 0; i < D; i++) x[i] += t[i];
    });
    rms(x, this.norm, a); matvec(this.embed, a, vocab, D, this.logits);
    this.n++;
    return this.logits;
  }

  // Écrit la suite de `ids`. Donne { read: n } pendant la lecture, puis { token } pour chaque jeton écrit.
  *write(ids, stop = END) {
    this.n = 0; let logits;
    for (let i = 0; i < ids.length; i++) { logits = this.step(ids[i]); if (i % 12 === 11) yield { read: i + 1 }; }
    for (let room = this.config.context - ids.length; room > 0; room--) {
      let best = 0; for (let v = 1; v < logits.length; v++) if (logits[v] > logits[best]) best = v;
      if (best === stop) return;
      yield { token: best };
      if (room > 1) logits = this.step(best);
    }
  }
}

// ---------- le mini-Python (jaris/world.py) ----------
class Unknown extends Error {}
const MAX_LINES = 80, BIG_NUMBER = 10n ** 15n, BIG_TEXT = 2000;
const OPS = ['//=', '**', '==', '!=', '<=', '>=', '+=', '-=', '*=', '%=', '//', '+', '-', '*', '%', '<', '>', '=', '(', ')', '[', ']', ',', ':', '.'];
const PRIO = { '+': 2, '-': 2, '*': 3, '//': 3, '%': 3 };
const CMP = ['<', '>', '<=', '>=', '==', '!=', 'in'];
const bad = what => new Unknown(what ? `je ne connais pas encore : ${what}` : "ce n'est pas du mini-Python valide");

function lex(line) {
  const out = []; let i = 0;
  while (i < line.length) {
    const c = line[i];
    if (c === ' ') { i++; continue; }
    if (c === '#') break;
    let m;
    if ((m = /^\d+/.exec(line.slice(i)))) {
      i += m[0].length;
      if (/[\p{L}_.]/u.test(line[i] ?? '') || /^0+[1-9]/.test(m[0])) throw bad();
      out.push({ k: 'num', v: BigInt(m[0]) });
    } else if ((m = /^[\p{L}_][\p{L}\p{N}_]*/u.exec(line.slice(i)))) { i += m[0].length; out.push({ k: 'name', v: m[0] }); }
    else if (c === "'" || c === '"') {
      if (line.startsWith(c + c + c, i)) throw bad();
      let s = ''; i++;
      for (;;) {
        if (i >= line.length) throw bad();
        if (line[i] === c) { i++; break; }
        if (line[i] === '\\') { const e = { n: '\n', t: '\t', '\\': '\\', "'": "'", '"': '"' }[line[i + 1]]; if (e === undefined) throw bad(); s += e; i += 2; } else s += line[i++];
      }
      if (out.at(-1)?.k === 'str') throw bad('deux textes collés sans +');
      out.push({ k: 'str', v: s });
    } else {
      const op = OPS.find(o => line.startsWith(o, i));
      if (!op) throw bad();
      i += op.length; out.push({ k: 'op', v: op });
    }
  }
  return out;
}

// Du texte vers un arbre. Chaque instruction garde son numéro de ligne.
function parse(code) {
  const lines = [];
  code.replace(/\r/g, '').replace(/\t/g, '    ').split('\n').forEach(raw => {
    const tokens = lex(raw);
    if (tokens.length) lines.push({ indent: raw.length - raw.replace(/^ +/, '').length, tokens });
  });
  lines.forEach((l, i) => { l.no = i + 1; });
  let at = 0, tk, ti;
  const peek = (v, k = 'op') => tk[ti] && tk[ti].k === k && (v === undefined || tk[ti].v === v);
  const eat = (v, k = 'op') => { if (!peek(v, k)) throw bad(); return tk[ti++].v; };

  function atom() {
    if (peek(undefined, 'num')) return { t: 'num', v: tk[ti++].v };
    if (peek(undefined, 'str')) return { t: 'str', v: tk[ti++].v };
    if (peek('-')) { ti++; if (!peek(undefined, 'num')) throw bad('le signe moins devant autre chose qu’un nombre'); return { t: 'num', v: -tk[ti++].v }; }
    if (peek('(')) { ti++; const e = expr(); eat(')'); return e; }
    if (peek('[')) {
      ti++; const elts = [];
      while (!peek(']')) { elts.push(expr()); if (!peek(']')) eat(','); }
      ti++; return { t: 'list', elts };
    }
    if (peek(undefined, 'name')) {
      const id = tk[ti++].v;
      if (CMP.includes(id) || ['for', 'while', 'if', 'elif', 'else', 'and', 'or', 'not', 'True', 'False', 'None', 'def', 'return', 'import', 'lambda'].includes(id)) throw bad(id);
      if (peek('(')) {
        if (id !== 'len') throw bad(`${id}(…)`);
        ti++; const arg = expr(); eat(')'); return { t: 'len', arg };
      }
      return { t: 'name', id };
    }
    throw bad();
  }
  function postfix() {
    let e = atom();
    while (peek('[')) { ti++; const i = expr(); eat(']'); e = { t: 'idx', base: e, i }; }
    if (peek('.') || peek('(') || peek('**')) throw bad();
    return e;
  }
  function binary(level) {
    if (level > 3) return postfix();
    let e = binary(level + 1);
    while (tk[ti] && tk[ti].k === 'op' && PRIO[tk[ti].v] === level) { const op = tk[ti++].v; e = { t: 'bin', op, l: e, r: binary(level + 1) }; }
    return e;
  }
  function expr() {
    const l = binary(2);
    const op = tk[ti] && ((tk[ti].k === 'op' && CMP.includes(tk[ti].v)) || (tk[ti].k === 'name' && tk[ti].v === 'in')) ? tk[ti++].v : null;
    if (!op) return l;
    const e = { t: 'cmp', op, l, r: binary(2) };
    if (tk[ti] && ((tk[ti].k === 'op' && CMP.includes(tk[ti].v)) || (tk[ti].k === 'name' && ['in', 'and', 'or', 'not', 'is'].includes(tk[ti].v)))) throw bad('plusieurs comparaisons à la suite');
    return e;
  }
  function simple(no) {
    if (peek(undefined, 'name') && tk[ti + 1]?.k === 'op') {
      const name = tk[ti].v, op = tk[ti + 1].v;
      if (name === 'print' && op === '(') {
        ti += 2; const args = [];
        while (!peek(')')) { args.push(expr()); if (peek('=')) throw bad('print avec une option'); if (!peek(')')) eat(','); }
        ti++; return { t: 'print', args, no };
      }
      if (op === '.' && tk[ti + 2]?.v === 'append' && tk[ti + 3]?.v === '(') { ti += 4; const arg = expr(); eat(')'); return { t: 'append', name, arg, no }; }
      if (op === '=') { ti += 2; const value = expr(); if (peek('=') || peek(',')) throw bad('plusieurs variables remplies en une ligne'); return { t: 'assign', name, value, no }; }
      if (/^(\+|-|\*|\/\/|%)=$/.test(op)) { ti += 2; return { t: 'aug', name, op: op.slice(0, -1), value: expr(), no }; }
    }
    throw bad(tk.map(t => t.k === 'str' ? repr(t.v) : String(t.v)).join(' '));
  }
  function body(indent) {                          // après « : » : la suite de la ligne, ou un bloc plus à droite
    eat(':');
    if (ti < tk.length) { const s = simple(lines[at - 1].no); if (ti < tk.length) throw bad(); return [s]; }
    if (at >= lines.length || lines[at].indent <= indent) throw bad();
    return block(lines[at].indent);
  }
  function statement(indent) {
    const line = lines[at++]; tk = line.tokens; ti = 0;
    const word = tk[0].k === 'name' ? tk[0].v : '';
    if (word === 'for') {
      ti = 1; const name = eat(undefined, 'name'); eat('in', 'name');
      let iter;
      if (peek('range', 'name') && tk[ti + 1]?.v === '(') {
        ti += 2; const args = [];
        while (!peek(')')) { args.push(expr()); if (!peek(')')) eat(','); }
        ti++; if (args.length < 1 || args.length > 3) throw bad('range avec ' + args.length + ' nombres');
        iter = { t: 'range', args };
      } else iter = expr();
      return { t: 'for', name, iter, body: body(indent), no: line.no };
    }
    if (word === 'while') { ti = 1; const test = expr(); return { t: 'while', test, body: body(indent), no: line.no }; }
    if (word === 'if' || word === 'elif') {
      ti = 1; const node = { t: 'if', test: expr(), no: line.no }; node.body = body(indent); node.orelse = [];
      if (at < lines.length && lines[at].indent === indent && lines[at].tokens[0].k === 'name') {
        const next = lines[at].tokens[0].v;
        if (next === 'elif') node.orelse = [statement(indent)];
        else if (next === 'else') { tk = lines[at++].tokens; ti = 1; node.orelse = body(indent); }
      }
      return node;
    }
    if (word === 'else') throw bad();
    const s = simple(line.no);
    if (ti < tk.length) throw bad();
    return s;
  }
  function block(indent) {
    const out = [];
    while (at < lines.length && lines[at].indent === indent) {
      if (lines[at].tokens[0].v === 'elif' && lines[at].tokens[0].k === 'name') throw bad();
      out.push(statement(indent));
    }
    if (at < lines.length && lines[at].indent > indent) throw bad();
    return out;
  }
  if (!lines.length) throw bad();
  const tree = block(lines[0].indent);
  if (at < lines.length || lines[0].indent) throw bad();
  return tree;
}

// Comme repr() de Python.
function repr(v) {
  if (typeof v === 'bigint') return String(v);
  if (typeof v === 'boolean') return v ? 'True' : 'False';
  if (Array.isArray(v)) return '[' + v.map(repr).join(', ') + ']';
  const q = v.includes("'") && !v.includes('"') ? '"' : "'";
  return q + v.replace(/\\/g, '\\\\').replace(/\n/g, '\\n').replace(/\t/g, '\\t').split(q).join('\\' + q) + q;
}
const str = v => typeof v === 'string' ? v : repr(v);

// De l'arbre vers le texte, dans la forme unique que le modèle a toujours vue (comme ast.unparse de Python).
function unparseExpr(e, need = 0) {
  switch (e.t) {
    case 'num': return e.v < 0n && need > 4 ? `(${e.v})` : String(e.v);
    case 'str': return repr(e.v);
    case 'name': return e.id;
    case 'list': return '[' + e.elts.map(x => unparseExpr(x)).join(', ') + ']';
    case 'idx': return `${unparseExpr(e.base, 6)}[${unparseExpr(e.i)}]`;
    case 'len': return `len(${unparseExpr(e.arg)})`;
    case 'cmp': { const s = `${unparseExpr(e.l, 2)} ${e.op} ${unparseExpr(e.r, 2)}`; return need > 1 ? `(${s})` : s; }
    default: { const p = PRIO[e.op], s = `${unparseExpr(e.l, p)} ${e.op} ${unparseExpr(e.r, p + 1)}`; return p < need ? `(${s})` : s; }
  }
}
function unparse(stmts, pad = '') {
  const out = [];
  for (const s of stmts) {
    if (s.t === 'assign') out.push(`${pad}${s.name} = ${unparseExpr(s.value)}`);
    else if (s.t === 'aug') out.push(`${pad}${s.name} ${s.op}= ${unparseExpr(s.value)}`);
    else if (s.t === 'print') out.push(`${pad}print(${s.args.map(x => unparseExpr(x)).join(', ')})`);
    else if (s.t === 'append') out.push(`${pad}${s.name}.append(${unparseExpr(s.arg)})`);
    else if (s.t === 'for') out.push(`${pad}for ${s.name} in ${s.iter.t === 'range' ? `range(${s.iter.args.map(x => unparseExpr(x)).join(', ')})` : unparseExpr(s.iter)}:`, ...unparse(s.body, pad + '    '));
    else if (s.t === 'while') out.push(`${pad}while ${unparseExpr(s.test)}:`, ...unparse(s.body, pad + '    '));
    else {
      let node = s, word = 'if';
      for (;;) {
        out.push(`${pad}${word} ${unparseExpr(node.test)}:`, ...unparse(node.body, pad + '    '));
        if (node.orelse.length === 1 && node.orelse[0].t === 'if') { node = node.orelse[0]; word = 'elif'; } else break;
      }
      if (node.orelse.length) out.push(`${pad}else:`, ...unparse(node.orelse, pad + '    '));
    }
  }
  return out;
}
const canon = code => unparse(parse(code)).join('\n');

// --- exécuter pas à pas : un petit arbre où les variables sont déjà remplacées par leur valeur ---
//   ['val', v]   ['ref', nom, liste]   ['op', signe, priorité, gauche, droite]   ['idx', base, i]   ['len', x]
function build(e, env) {
  switch (e.t) {
    case 'num': case 'str': return ['val', e.v];
    case 'name': {
      if (!env.has(e.id)) throw new Unknown(`la variable ${e.id} n'existe pas`);
      const v = env.get(e.id); return Array.isArray(v) ? ['ref', e.id, v] : ['val', v];
    }
    case 'list': {
      const items = e.elts.map(x => build(x, env));
      if (!items.every(i => i[0] === 'val' && (typeof i[1] === 'bigint' || typeof i[1] === 'string'))) throw bad(unparseExpr(e));
      return ['val', items.map(i => i[1])];
    }
    case 'bin': return ['op', e.op, PRIO[e.op], build(e.l, env), build(e.r, env)];
    case 'cmp': return ['op', e.op === 'in' ? ' in ' : e.op, 1, build(e.l, env), build(e.r, env)];
    case 'idx': return ['idx', build(e.base, env), build(e.i, env)];
    default: return ['len', build(e.arg, env)];
  }
}
const leaf = t => t[0] === 'val' || t[0] === 'ref';
const val = t => t[t.length - 1];
const kind = v => typeof v === 'bigint' ? 'int' : typeof v === 'string' ? 'str' : Array.isArray(v) ? 'list' : 'bool';
function show(t, outer = 0, right = false) {
  if (t[0] === 'val') { const s = repr(t[1]); return outer && typeof t[1] === 'bigint' && t[1] < 0n ? `(${s})` : s; }
  if (t[0] === 'ref') return t[1];
  if (t[0] === 'idx') return `${show(t[1], 9)}[${show(t[2])}]`;
  if (t[0] === 'len') return `len(${show(t[1])})`;
  const [, sign, prio, a, b] = t, s = show(a, prio) + sign + show(b, prio, true);
  return prio < outer || (prio === outer && right) ? `(${s})` : s;
}
const floordiv = (a, b) => { const q = a / b; return a % b !== 0n && (a < 0n) !== (b < 0n) ? q - 1n : q; };
function step(t) {
  if (t[0] === 'len') {
    if (!leaf(t[1])) return ['len', step(t[1])];
    const v = val(t[1]);
    if (kind(v) !== 'str' && kind(v) !== 'list') throw new Unknown('len sur un nombre');
    return ['val', BigInt(typeof v === 'string' ? [...v].length : v.length)];
  }
  if (t[0] === 'idx') {
    if (!leaf(t[2])) return ['idx', t[1], step(t[2])];
    if (!leaf(t[1])) return ['idx', step(t[1]), t[2]];
    const base = typeof val(t[1]) === 'string' ? [...val(t[1])] : val(t[1]), i = val(t[2]);
    if (!Array.isArray(base) || typeof i !== 'bigint' || i < -BigInt(base.length) || i >= BigInt(base.length)) throw new Unknown("case qui n'existe pas");
    return ['val', base[Number(i < 0n ? i + BigInt(base.length) : i)]];
  }
  const [, sign, prio, a, b] = t;
  if (!leaf(a)) return ['op', sign, prio, step(a), b];
  if (!leaf(b)) return ['op', sign, prio, a, step(b)];
  const x = val(a), y = val(b), kinds = kind(x) + ',' + kind(y);
  if (!((kinds === 'int,int' && sign !== ' in ') || (kinds === 'str,str' && ['+', '==', '!=', ' in '].includes(sign))
    || (kinds === 'str,int' && sign === '*') || (kind(y) === 'list' && sign === ' in '))) throw bad(show(t));
  if ((sign === '//' || sign === '%') && y === 0n) throw new Unknown('division par zéro');
  if (kinds === 'str,int' && BigInt([...x].length) * y > BigInt(BIG_TEXT)) throw new Unknown('ce texte est trop long pour moi');
  let v;
  if (sign === ' in ') v = typeof y === 'string' ? y.includes(x) : y.some(e => e === x);
  else if (sign === '+') v = x + y;
  else if (sign === '-') v = x - y;
  else if (sign === '*') v = typeof x === 'string' ? x.repeat(Number(y < 0n ? 0n : y)) : x * y;
  else if (sign === '//') v = floordiv(x, y);
  else if (sign === '%') v = x - floordiv(x, y) * y;
  else v = { '<': x < y, '>': x > y, '<=': x <= y, '>=': x >= y, '==': x === y, '!=': x !== y }[sign];
  if ((typeof v === 'bigint' && (v > BIG_NUMBER || v < -BIG_NUMBER)) || (typeof v === 'string' && [...v].length > BIG_TEXT)) throw new Unknown("c'est trop grand pour moi");
  return ['val', v];
}
// Écrit tous les calculs d'une expression : « 8*2-0 → 16-0 → 16 ». Renvoie [texte, valeur].
function chain(t, final = repr) {
  if (t[0] === 'ref') t = ['val', t[2]];
  const parts = [];
  while (t[0] !== 'val') { parts.push(show(t)); t = step(t); }
  return [[...parts, final(t[1])].join(' → '), t[1]];
}

// Exécute `code` (déjà passé par canon). Renvoie { lines: la trace, out: ce qui est affiché }.
function trace(code) {
  const env = new Map(), lines = [], out = [];
  const note = (s, text) => { lines.push(`${s.no} ${text}`); if (lines.length > MAX_LINES) throw new Unknown('le programme est trop long pour moi'); };
  const test = s => { const [text, v] = chain(build(s.test, env)); if (typeof v !== 'boolean') throw new Unknown('une condition doit être une comparaison'); note(s, text); return v; };
  const block = body => body.forEach(run);
  function run(s) {
    if (s.t === 'assign') {
      const [text, v] = chain(build(s.value, env));
      if (typeof v === 'boolean') throw new Unknown('je ne range pas encore True ou False dans une variable');
      env.set(s.name, v); note(s, `${s.name} = ${text}`);
    } else if (s.t === 'aug') {
      const old = env.get(s.name);
      if (typeof old !== 'bigint' && typeof old !== 'string') throw bad(unparse([s])[0]);
      const [text, v] = chain(['op', s.op, PRIO[s.op], ['val', old], build(s.value, env)]);
      env.set(s.name, v); note(s, `${s.name} = ${text}`);
    } else if (s.t === 'print') {
      let text, line;
      if (s.args.length === 1) { const [c, v] = chain(build(s.args[0], env), str); text = c; line = str(v); }
      else {
        const args = s.args.map(a => build(a, env));
        if (!args.every(leaf)) throw new Unknown('print avec plusieurs calculs');
        text = line = args.map(a => str(val(a))).join(' ');
      }
      out.push(line); note(s, text ? '> ' + text : '>');
    } else if (s.t === 'append') {
      const target = env.get(s.name), arg = build(s.arg, env);
      if (!Array.isArray(target) || arg[0] !== 'val' || (typeof arg[1] !== 'bigint' && typeof arg[1] !== 'string')) throw bad(unparse([s])[0]);
      target.push(arg[1]); note(s, `${s.name} = ${repr(target)}`);
    } else if (s.t === 'for') {
      const each = v => { env.set(s.name, v); note(s, `${s.name} = ${repr(v)}`); block(s.body); };
      if (s.iter.t === 'range') {
        const args = s.iter.args.map(a => chain(build(a, env))[1]);
        if (!args.every(a => typeof a === 'bigint') || (args.length === 3 && args[2] === 0n)) throw new Unknown('range avec autre chose que des nombres');
        const [from, to, by] = args.length === 1 ? [0n, args[0], 1n] : [args[0], args[1], args[2] ?? 1n];
        for (let v = from; by > 0n ? v < to : v > to; v += by) each(v);
      } else {
        const t = build(s.iter, env);
        if (!leaf(t) || (kind(val(t)) !== 'str' && kind(val(t)) !== 'list')) throw bad('for … in ' + unparseExpr(s.iter));
        const values = typeof val(t) === 'string' ? [...val(t)] : val(t);
        for (let i = 0; i < values.length; i++) each(values[i]);          // une liste qui grandit pendant la boucle est suivie, comme en Python
      }
      note(s, 'fin');
    } else if (s.t === 'while') { while (test(s)) block(s.body); }
    else block(test(s) ? s.body : s.orelse);
  }
  block(parse(code));
  return { lines, out: out.join('\n') };
}

// ---------- la discussion (chat.py) ----------
// Cherche un programme dans un message. Renvoie [question, code] ; code vaut null s'il n'y en a pas.
function findCode(text) {
  if (text.includes('```')) {
    const [head, rest] = [text.slice(0, text.indexOf('```')), text.slice(text.indexOf('```') + 3)];
    const body = rest.split('```')[0], nl = body.indexOf('\n'), first = nl < 0 ? body : body.slice(0, nl);
    return [head.trim(), (/^\s*[A-Za-z]*\s*$/.test(first) && nl >= 0 ? body.slice(nl + 1) : body).replace(/^\n+|\n+$/g, '')];
  }
  const lines = text.replace(/^\n+|\n+$/g, '').split('\n');
  for (let i = 0; i < lines.length; i++) {
    const code = lines.slice(i).join('\n');
    try { canon(code); return [lines.slice(0, i).join('\n').trim(), code]; } catch (e) { if (!(e instanceof Unknown)) throw e; }
  }
  return [text.trim(), null];
}

// Répond à un message. Donne des événements [sorte, contenu] : lit, texte, note, monde, trace, verdict.
function* reply(net, text) {
  let [question, code] = findCode(text);
  if (code === null) {
    const ids = dialog(question);
    if (ids.length > net.config.context - 40) { yield ['note', 'Ton message est trop long pour moi.']; return; }
    const out = [];
    for (const e of net.write(ids)) {
      if (e.read) { yield ['lit', e.read / ids.length]; continue; }
      out.push(e.token); yield ['texte', piece(e.token)];
    }
    if (!out.includes(CODE)) return;
    const body = out.slice(out.indexOf(CODE) + 1);
    code = (body.includes(CODE_END) ? body.slice(0, body.indexOf(CODE_END)) : body).map(piece).join('');
    question = '';
  }
  yield* imagine(net, code, question);
}
// Le world model : imagine l'exécution, puis la compare à la vraie.
function* imagine(net, code, question = '') {
  let real;
  try { code = canon(code); real = trace(code); } catch (e) {
    if (!(e instanceof Unknown)) throw e;
    yield ['note', `Je ne peux pas imaginer ce programme : ${e.message}.`]; return;
  }
  const ids = dialog(question || 'Que va afficher ce programme ?', code);
  if (ids.length > net.config.context - 60) { yield ['note', 'Ce programme est trop long pour moi.']; return; }
  yield ['monde', code];
  let thought = '';
  for (const e of net.write(ids)) {
    if (e.read) { yield ['lit', e.read / ids.length]; continue; }
    thought += piece(e.token); yield ['trace', piece(e.token)];
  }
  const cut = thought.indexOf('\nSortie :\n'), steps = cut < 0 ? thought : thought.slice(0, cut), guess = cut < 0 ? '' : thought.slice(cut + 10);
  yield ['verdict', { verdict: guess === real.out ? 'juste' : 'surprise', imagine: guess, reel: real.out, vraie_trace: real.lines, etapes: steps.split('\n') }];
}

const api = { Net, Unknown, encode, encodeCode, dialog, piece, canon, trace, findCode, reply, imagine, END };
if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Jaris = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
