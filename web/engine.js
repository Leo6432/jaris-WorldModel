// Charge le world model et l'exécute. Marche dans une page et dans Node (tests).
(function (root) {
  const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));

  // nombres sur 16 bits -> 32 bits
  function half(raw) {
    const h = new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2), o = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const s = h[i] & 0x8000 ? -1 : 1, e = (h[i] >> 10) & 31, f = h[i] & 1023;
      o[i] = s * (e ? 2 ** (e - 15) * (1 + f / 1024) : 2 ** -14 * (f / 1024));
    }
    return o;
  }

  async function load(J) {
    const { instance } = await WebAssembly.instantiate(bytes(J.engine), {});
    const w = instance.exports, c = J.config, weights = half(bytes(J.weights));
    const need = w.init(c.dim, c.hidden, c.before, c.after);
    if (need !== weights.length) throw new Error('poids : ' + weights.length + ' au lieu de ' + need);
    const mem = w.memory.buffer;
    new Float32Array(mem, w.weights_ptr(), need).set(weights);
    const past = new Uint8Array(mem, w.past_ptr(), 3 * 4096), out = new Uint8Array(mem, w.out_ptr(), 4096);
    const prob = new Float32Array(mem, w.prob_ptr(), 256);

    return {
      past, prob, frame: past.subarray(2 * 4096),        // `frame` = l'image actuelle
      // repart d'une image fixe
      start(img) { for (let k = 0; k < 3; k++) past.set(img, k * 4096); },
      // imagine l'image suivante ; `die` force la case du dé
      step(action, die) {
        w.think(action);
        let sum = 0;
        for (let i = 0; i < 256; i++) sum += prob[i] = Math.exp(prob[i]);
        for (let i = 0; i < 256; i++) prob[i] /= sum;
        if (die === undefined) {
          let r = Math.random();
          for (die = 0; die < 255 && (r -= prob[die]) > 0; die++);
        }
        w.paint(die);
        return out;
      },
    };
  }
  root.JarisEngine = { load, bytes };
})(typeof window === 'undefined' ? globalThis : window);
