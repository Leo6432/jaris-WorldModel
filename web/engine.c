// Le world model en WebAssembly (même calcul que jaris/model.py).
// Compiler : voir web/build.sh
#include <wasm_simd128.h>
#define CELLS 256
#define GRID 16
#define PATCH 16
#define COLORS 8
#define HIST 3
#define MAXD 128
#define MAXH 512
typedef float f32;
typedef unsigned char u8;

static int D, H, NB, NA;
static f32 *look, *act, *place, *guess, *guess_b, *dice, *draw, *draw_b, *keep;
typedef struct { f32 *near, *near_b, *scale, *up, *up_b, *all, *down, *down_b; } Block;
static Block blocks[16];

static f32 x[CELLS * MAXD], y[CELLS * MAXD], h[CELLS * MAXH], pool[MAXD], extra[MAXH], logits[CELLS];
u8 past[HIST * 4096];           // les 3 dernières images, la plus récente à la fin
u8 out[4096];
f32 prob[CELLS];                // le dé deviné, une probabilité par case
f32 weights[1 << 20];

__attribute__((export_name("weights_ptr"))) f32 *weights_ptr(void) { return weights; }
__attribute__((export_name("past_ptr"))) u8 *past_ptr(void) { return past; }
__attribute__((export_name("out_ptr"))) u8 *out_ptr(void) { return out; }
__attribute__((export_name("prob_ptr"))) f32 *prob_ptr(void) { return prob; }

// Range les poids dans l'ordre écrit par jaris/export.py ; renvoie leur nombre.
__attribute__((export_name("init"))) int init(int d, int hid, int before, int after) {
  D = d; H = hid; NB = before; NA = after;
  f32 *p = weights;
#define TAKE(n, k) n = p; p += (k)
  TAKE(look, HIST * PATCH * COLORS * D); TAKE(act, 6 * D); TAKE(place, CELLS * D);
  for (int i = 0; i < NB + NA; i++) {
    Block *b = &blocks[i];
    TAKE(b->near, 25 * D); TAKE(b->near_b, D); TAKE(b->scale, D);
    TAKE(b->up, D * H); TAKE(b->up_b, H); TAKE(b->all, D * H); TAKE(b->down, H * D); TAKE(b->down_b, D);
  }
  TAKE(guess, D); TAKE(guess_b, 1); TAKE(dice, D);
  TAKE(draw, D * PATCH * COLORS); TAKE(draw_b, PATCH * COLORS); TAKE(keep, 1);
  return p - weights;
}

static inline void axpy(f32 *restrict o, const f32 *restrict v, f32 s, int n) {
  v128_t k = wasm_f32x4_splat(s);
  for (int i = 0; i < n; i += 4)
    wasm_v128_store(o + i, wasm_f32x4_add(wasm_v128_load(o + i), wasm_f32x4_mul(k, wasm_v128_load(v + i))));
}
static inline void add(f32 *restrict o, const f32 *restrict v, int n) {
  for (int i = 0; i < n; i += 4) wasm_v128_store(o + i, wasm_f32x4_add(wasm_v128_load(o + i), wasm_v128_load(v + i)));
}

// o[n_out] += v[n_in] * m[n_in][n_out], 4 entrées à la fois
static void mul(f32 *restrict o, const f32 *restrict v, const f32 *restrict m, int n_in, int n_out) {
  for (int i = 0; i < n_in; i += 4) {
    f32 a = v[i], b = v[i + 1], c = v[i + 2], d = v[i + 3];
    if (a == 0 && b == 0 && c == 0 && d == 0) continue;
    const f32 *p = m + i * n_out, *q = p + n_out, *r = q + n_out, *s = r + n_out;
    v128_t A = wasm_f32x4_splat(a), B = wasm_f32x4_splat(b), C = wasm_f32x4_splat(c), E = wasm_f32x4_splat(d);
    for (int j = 0; j < n_out; j += 4) {
      v128_t t = wasm_v128_load(o + j);
      t = wasm_f32x4_add(t, wasm_f32x4_mul(A, wasm_v128_load(p + j)));
      t = wasm_f32x4_add(t, wasm_f32x4_mul(B, wasm_v128_load(q + j)));
      t = wasm_f32x4_add(t, wasm_f32x4_mul(C, wasm_v128_load(r + j)));
      t = wasm_f32x4_add(t, wasm_f32x4_mul(E, wasm_v128_load(s + j)));
      wasm_v128_store(o + j, t);
    }
  }
}

static void run(const Block *b) {
  for (int d = 0; d < D; d++) pool[d] = -1e30f;
  for (int r = 0; r < GRID; r++)
    for (int c = 0; c < GRID; c++) {
      f32 *o = y + (r * GRID + c) * D;
      for (int d = 0; d < D; d++) o[d] = b->near_b[d];
      for (int i = 0; i < 5; i++) {
        int rr = r + i - 2;
        if (rr < 0 || rr >= GRID) continue;
        for (int j = 0; j < 5; j++) {
          int cc = c + j - 2;
          if (cc < 0 || cc >= GRID) continue;
          const f32 *k = b->near + (i * 5 + j) * D, *v = x + (rr * GRID + cc) * D;
          for (int d = 0; d < D; d += 4)
            wasm_v128_store(o + d, wasm_f32x4_add(wasm_v128_load(o + d), wasm_f32x4_mul(wasm_v128_load(k + d), wasm_v128_load(v + d))));
        }
      }
      f32 s = 0;
      for (int d = 0; d < D; d++) s += o[d] * o[d];
      s = 1.f / __builtin_sqrtf(s / D + 1e-6f);
      for (int d = 0; d < D; d++) {
        o[d] *= s * b->scale[d];
        if (o[d] > pool[d]) pool[d] = o[d];
      }
    }
  for (int j = 0; j < H; j++) extra[j] = b->up_b[j];
  mul(extra, pool, b->all, D, H);
  for (int n = 0; n < CELLS; n++) {
    f32 *t = h + n * H;
    for (int j = 0; j < H; j++) t[j] = extra[j];
    mul(t, y + n * D, b->up, D, H);
    for (int j = 0; j < H; j += 4) wasm_v128_store(t + j, wasm_f32x4_max(wasm_v128_load(t + j), wasm_f32x4_splat(0)));
    add(x + n * D, b->down_b, D);
    mul(x + n * D, t, b->down, H, D);
  }
}

static inline int pixel(int n, int q) {          // place du pixel q de la case n dans l'image
  return ((n >> 4) * 4 + (q >> 2)) * 64 + (n & 15) * 4 + (q & 3);
}

// Première moitié : lit le passé + la touche, remplit prob[] (le dé).
__attribute__((export_name("think"))) void think(int action) {
  for (int n = 0; n < CELLS; n++) {
    f32 *o = x + n * D;
    for (int d = 0; d < D; d++) o[d] = place[n * D + d] + act[action * D + d];
    for (int k = 0; k < HIST; k++)
      for (int q = 0; q < PATCH; q++)
        add(o, look + ((k * PATCH + q) * COLORS + past[k * 4096 + pixel(n, q)]) * D, D);
  }
  for (int i = 0; i < NB; i++) run(&blocks[i]);
  f32 top = -1e30f;
  for (int n = 0; n < CELLS; n++) {
    f32 s = guess_b[0];
    for (int d = 0; d < D; d++) s += x[n * D + d] * guess[d];
    logits[n] = s;
    if (s > top) top = s;
  }
  for (int n = 0; n < CELLS; n++) prob[n] = logits[n] - top;   // l'exponentielle est faite en JS
}

// Deuxième moitié : le dé est tombé sur `die` ; dessine out[] et l'ajoute au passé.
__attribute__((export_name("paint"))) void paint(int die) {
  add(x + die * D, dice, D);
  for (int i = NB; i < NB + NA; i++) run(&blocks[i]);
  static f32 t[PATCH * COLORS];
  const u8 *last = past + (HIST - 1) * 4096;
  for (int n = 0; n < CELLS; n++) {
    for (int j = 0; j < PATCH * COLORS; j++) t[j] = draw_b[j];
    mul(t, x + n * D, draw, D, PATCH * COLORS);
    for (int q = 0; q < PATCH; q++) {
      int p = pixel(n, q), best = 0;
      t[q * COLORS + last[p]] += keep[0];
      for (int c = 1; c < COLORS; c++) if (t[q * COLORS + c] > t[q * COLORS + best]) best = c;
      out[p] = best;
    }
  }
  for (int i = 0; i < (HIST - 1) * 4096; i++) past[i] = past[i + 4096];
  for (int i = 0; i < 4096; i++) past[(HIST - 1) * 4096 + i] = out[i];
}
