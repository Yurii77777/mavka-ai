// cm.c - a byte-level language model that learns from a blank sheet on one CPU core.
// No matrix multiplications over the vocabulary, no GPU, no framework.
// Idea: memory lookups instead of dense algebra. Many hashed contexts each remember
// "after this context the next bit was 1 with probability p"; a tiny online-learned
// mixer (a few hundred weights per choice) combines their votes; a match model
// follows the longest earlier occurrence of the current context (an unbounded n-gram).
// Learning is online: one pass, every byte is predicted first and learned after.
//
// build: cc -O3 -march=native -o cm cm.c -lm
// run:   ./cm train.txt test.txt [passes=1] [gen_bytes=300] [temperature=0.8] [prompt...]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "tok.h"

#define NORD 6
static const int ORD[NORD] = {1, 2, 3, 4, 6, 8};                   // context lengths in bytes (spelling)
#define NW 12                                                        // word, class and topic contexts
#define NC (NORD + NW)
#define NIN (NC + 2)                                                 // + match model + bias
#define NMIX 5
#define MINL 6
#define MMBITS 22

typedef struct { uint32_t s[16]; } Line;                             // one cache line: tag + 15 bit-slots

static int LB = 21;                                                  // log2(lines per context table)
static Line *T[NC];
static uint8_t *buf; static size_t pos, cap, match_limit;
static uint32_t *MM;                                                 // hash of last MINL bytes -> position
static int32_t SM[NC][8 * 64];                                       // slot state -> calibrated probability
static int32_t MC[32];                                               // match length -> P(predicted bit is right)
static float W[NMIX][256 * 2][NIN];                                  // layer-1 mixers (selected by a small context)
static float W2[256][NMIX];                                          // layer-2 mixer
static float STR[4096];                                              // stretch(p) = ln(p/(1-p))
static uint8_t CB[1024];                                             // count -> bucket 0..7

static uint32_t ctxh[NC];
static Tok tk;                                                       // the word being written
static uint32_t wh[4];                                               // lowercased hashes of the previous words
static uint32_t fc[4], cc[4], tp[2];                                 // their fine and coarse classes; the topic
static int prevc1 = 0;
typedef struct { uint32_t key, count; uint16_t c1, c2; } Cls;
static Cls *CL; static int CLB = 21; static uint32_t content_max = 1600; static int use_classes = 1;
static const Cls *cls_find(uint32_t key) { uint32_t i = (key * 0x9E3779B1u) >> (32 - CLB); while (CL[i].key && CL[i].key != key) i = (i + 1) & ((1u << CLB) - 1); return CL[i].key ? &CL[i] : NULL; }
#define HH(a, b) ((((uint32_t)(a)) * 0x2545F491u + (uint32_t)(b) + 0x9E3779B9u) * 0x6F4F2A35u)
static Line *ln[NC];
static int c0 = 1, c1 = 0, bitpos = 0, hits = 0;
static size_t mptr; static int mlen = 0, mmiss = 0;
static float st[NIN], o[NMIX], pk[NMIX], fin, P;
static int smidx[NC], sel[NMIX], mexp = -1, mb = 0;
static float LR1 = 0.0025f, LR2 = 0.0015f;

static inline float squash(float x) { if (x > 20) x = 20; if (x < -20) x = -20; return 1.0f / (1.0f + expf(-x)); }
static inline float stretch16(int p) { int q = p >> 4; if (q < 1) q = 1; if (q > 4095) q = 4095; return STR[q]; }

static inline Line *get_line(int i, uint32_t h, uint32_t stage, int learn) {
  uint64_t x = ((uint64_t)h + 1) * 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(stage + 1) * 0xC2B2AE3D27D4EB4FULL);
  x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 32;
  Line *L = &T[i][x >> (64 - LB)];
  uint32_t tag = ((uint32_t)x & 0xFFFFFF00u) | 0x100u, t = L->s[0];
  if ((t & 0xFFFFFF00u) == tag) { if (learn && (t & 255) < 255) L->s[0] = t + 1; return L; }
  if (!learn) return NULL;
  if ((t & 0xFFFFFF00u) != 0 && (t & 255) > 0) { L->s[0] = t - 1; return NULL; }   // a used line ages before it is replaced
  for (int k = 1; k < 16; k++) L->s[k] = 0x80000000u;
  L->s[0] = tag | 1;
  return L;
}


static void open_lines(uint32_t stage, int learn) {
  hits = 0;
  for (int i = 0; i < NC; i++) { ln[i] = get_line(i, ctxh[i], stage, learn); hits += ln[i] != NULL; }
}

static void byte_done(int c, int learn) {                             // the context after a whole byte
  buf[pos++] = (uint8_t)c; c1 = c;
  int had = tk.len, endlen = tk.len; uint32_t endwl = tk.wl;
  if (!tok_feed(&tk, c) && had) {                                      // a word has just ended: remember it and its classes
    uint32_t f, k; const Cls *e = use_classes ? cls_find(endwl ? endwl : 1) : NULL;
    if (e && e->c1 != 0xFFFF) { k = e->c1 + 1; f = e->c2 + 1; }
    else {                                                             // unknown or rare: a class by its ending
      uint32_t h = 0; for (int j = 2; j <= 5 && (size_t)j <= pos && j <= endlen + 1; j++) h = (h + buf[pos - j] + 1) * 0x3D4D51CBu;
      k = 70 + (h >> 27); f = 3000 + (h >> 22);
    }
    if (!use_classes) { k = 0; f = 0; }
    wh[3] = wh[2]; wh[2] = wh[1]; wh[1] = wh[0]; wh[0] = endwl;
    fc[3] = fc[2]; fc[2] = fc[1]; fc[1] = fc[0]; fc[0] = f;
    cc[3] = cc[2]; cc[2] = cc[1]; cc[1] = cc[0]; cc[0] = k; prevc1 = (int)(k & 127);
    if (e && e->c1 != 0xFFFF && e->count < content_max && endlen >= 8 && f != tp[0]) { tp[1] = tp[0]; tp[0] = f; }
    tok_reset(&tk);
  }
  if (c == '\n') { memset(wh, 0, sizeof wh); memset(fc, 0, sizeof fc); memset(cc, 0, sizeof cc); tp[0] = tp[1] = 0; prevc1 = 0; }
  for (int i = 0; i < NORD; i++) {
    uint32_t h = 0; int n = ORD[i];
    for (int j = 1; j <= n && (size_t)j <= pos; j++) h = (h + buf[pos - j] + 1) * 0x3D4D51CBu;
    ctxh[i] = h + (uint32_t)i * 0x9E3779B1u;
  }
  uint32_t A = HH(tk.w, tk.len ? 0 : (uint32_t)c1); int b = NORD;
  ctxh[b + 0] = HH(A, 0xA1);
  ctxh[b + 1] = HH(HH(A, wh[0]), 0xA2);
  ctxh[b + 2] = HH(HH(HH(A, wh[0]), wh[1]), 0xA3);
  ctxh[b + 3] = HH(HH(HH(HH(A, wh[0]), wh[1]), wh[2]), 0xA4);
  ctxh[b + 4] = HH(HH(A, wh[1]), 0xA5);                                // skip one word
  ctxh[b + 5] = HH(HH(A, fc[0]), 0xB1);                                // a word LIKE the previous one
  ctxh[b + 6] = HH(HH(HH(A, fc[0]), fc[1]), 0xB2);
  ctxh[b + 7] = HH(HH(HH(HH(A, fc[0]), fc[1]), fc[2]), 0xB3);
  ctxh[b + 8] = HH(HH(HH(HH(HH(A, cc[0]), cc[1]), cc[2]), cc[3]), 0xB4);   // the coarse shape of the last four words
  ctxh[b + 9] = HH(HH(HH(HH(A, wh[0]), fc[1]), fc[2]), 0xB5);
  ctxh[b + 10] = HH(HH(A, tp[0]), 0xC1);                               // the topic of the sentence so far
  ctxh[b + 11] = HH(HH(HH(HH(A, fc[0]), tp[0]), tp[1]), 0xC2);
  // match model: follow the earlier occurrence, or look one up
  if (mlen > 0 && !mmiss && mptr < match_limit && buf[mptr] == c) { if (mlen < 65535) mlen++; mptr++; } else mlen = 0;
  mmiss = 0;
  if (pos >= MINL) {
    uint32_t hm = 0; for (int j = 1; j <= MINL; j++) hm = (hm + buf[pos - j] + 1) * 0x3D4D51CBu;
    hm >>= (32 - MMBITS);
    if (mlen == 0) {
      size_t cand = MM[hm];
      if (cand > 0 && cand < match_limit) {
        int l = 0; while (l < 32 && cand > (size_t)l && buf[cand - 1 - l] == buf[pos - 1 - l]) l++;
        if (l >= MINL) { mlen = l; mptr = cand; }
      }
    }
    if (learn) MM[hm] = (uint32_t)pos;
  }
  if (mlen > 0 && mptr >= match_limit) mlen = 0;
  c0 = 1; bitpos = 0;
  open_lines(0, learn);
}

static float predict(void) {
  int sl = bitpos < 4 ? c0 : ((c0 & ((1 << (bitpos - 4)) - 1)) | (1 << (bitpos - 4)));
  for (int i = 0; i < NC; i++) {
    st[i] = 0; smidx[i] = -1;
    if (ln[i]) {
      uint32_t v = ln[i]->s[sl]; int n = v & 0xFFFF;
      if (n) { int q = (CB[n > 1023 ? 1023 : n] << 6) | (v >> 26); smidx[i] = q; st[i] = stretch16(SM[i][q]); }
    }
  }
  mexp = -1; mb = 0; st[NC] = 0;
  if (mlen > 0 && !mmiss) {
    int eb = buf[mptr];
    if (((eb | 256) >> (8 - bitpos)) == c0) {
      mexp = (eb >> (7 - bitpos)) & 1; mb = mlen > 31 ? 31 : mlen;
      float s = stretch16(MC[mb]); st[NC] = mexp ? s : -s;
    }
  }
  st[NC + 1] = 0.3f;
  sel[0] = c0; sel[1] = (mexp < 0 ? 0 : (mb > 15 ? 15 : mb)) * 8 + bitpos + 256;
  sel[2] = hits * 8 + bitpos; sel[3] = c1 + 256; sel[4] = prevc1 + (tk.len ? 128 : 0);
  fin = 0;
  for (int k = 0; k < NMIX; k++) {
    float *w = W[k][sel[k]], x = 0;
    for (int i = 0; i < NIN; i++) x += w[i] * st[i];
    if (x > 12) x = 12; if (x < -12) x = -12;
    o[k] = x; pk[k] = squash(x); fin += W2[c0][k] * x;
  }
  P = squash(fin);
  return P;
}

static void update(int bit, int learn) {
  if (learn) {
    float err = (float)bit - P;
    for (int k = 0; k < NMIX; k++) {
      float e = ((float)bit - pk[k]) * LR1, *w = W[k][sel[k]];
      for (int i = 0; i < NIN; i++) w[i] += e * st[i];
      W2[c0][k] += err * LR2 * o[k];
    }
    int sl = bitpos < 4 ? c0 : ((c0 & ((1 << (bitpos - 4)) - 1)) | (1 << (bitpos - 4)));
    int target = bit ? 65535 : 0;
    for (int i = 0; i < NC; i++) if (ln[i]) {
      uint32_t v = ln[i]->s[sl]; int n = v & 0xFFFF, p = v >> 16;
      float rate = 1.0f / ((n < 255 ? n : 255) + 1.5f);
      p += (int)((target - p) * rate); if (p < 0) p = 0; if (p > 65535) p = 65535;
      if (n < 1023) n++;
      ln[i]->s[sl] = ((uint32_t)p << 16) | (uint32_t)n;
      if (smidx[i] >= 0) SM[i][smidx[i]] += (target - SM[i][smidx[i]]) >> 6;
    }
    if (mexp >= 0) MC[mb] += (((mexp == bit) ? 65535 : 0) - MC[mb]) >> 6;
  }
  if (mexp >= 0 && mexp != bit) mmiss = 1;
  c0 = c0 * 2 + bit; bitpos++;
  if (bitpos == 4) open_lines(c0, learn);
  if (bitpos == 8) byte_done(c0 & 255, learn);
}

static double code_byte(int c, int learn) {                           // returns bits spent on this byte
  double bits = 0;
  for (int b = 7; b >= 0; b--) {
    int bit = (c >> b) & 1; float p = predict();
    float q = bit ? p : 1 - p; if (q < 1e-6f) q = 1e-6f;
    bits -= log2f(q); update(bit, learn);
  }
  return bits;
}

static uint64_t rng = 0x2545F4914F6CDD1DULL;
static double rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (rng >> 11) / 9007199254740992.0; }

static uint8_t *slurp(const char *path, size_t *n) {
  FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
  fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
  uint8_t *d = malloc(*n + 1); if (fread(d, 1, *n, f) != *n) { perror("read"); exit(1); } fclose(f); return d;
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: cm2 train.txt test.txt [passes] [gen_bytes] [temperature] [prompt...]   (CM_CLASSES=classes.bin)\n"); return 2; }
  int passes = argc > 3 ? atoi(argv[3]) : 1, gen = argc > 4 ? atoi(argv[4]) : 300;
  float temp = argc > 5 ? (float)atof(argv[5]) : 0.8f;
  if (getenv("CM_LB")) LB = atoi(getenv("CM_LB"));
  if (getenv("CM_LR1")) LR1 = (float)atof(getenv("CM_LR1"));
  if (getenv("CM_LR2")) LR2 = (float)atof(getenv("CM_LR2"));
  size_t ntr, nte; uint8_t *tr = slurp(argv[1], &ntr), *te = slurp(argv[2], &nte);
  if (getenv("CM_MAXTRAIN")) { size_t m = (size_t)atol(getenv("CM_MAXTRAIN")); if (m < ntr) ntr = m; }

  for (int i = 1; i < 4096; i++) STR[i] = logf(i / (4096.0f - i));
  for (int n = 0; n < 1024; n++) CB[n] = n < 4 ? n : n < 6 ? 4 : n < 10 ? 5 : n < 21 ? 6 : 7;
  for (int i = 0; i < NC; i++) {
    if (posix_memalign((void **)&T[i], 64, sizeof(Line) << LB)) { perror("alloc"); return 1; }
    memset(T[i], 0, sizeof(Line) << LB);
    for (int q = 0; q < 8 * 64; q++) SM[i][q] = (q & 63) * 1024 + 512;
  }
  for (int i = 0; i < 32; i++) MC[i] = 32768 + i * 900;
  for (int k = 0; k < NMIX; k++) for (int s = 0; s < 512; s++) for (int i = 0; i < NIN; i++) W[k][s][i] = 0.25f;
  for (int s = 0; s < 256; s++) for (int k = 0; k < NMIX; k++) W2[s][k] = 1.0f / NMIX;
  MM = calloc((size_t)1 << MMBITS, sizeof(uint32_t));
  CL = calloc((size_t)1 << CLB, sizeof(Cls)); use_classes = 0;
  if (getenv("CM_CLASSES")) {
    FILE *cf = fopen(getenv("CM_CLASSES"), "rb"); if (!cf) { perror("classes"); return 1; }
    uint32_t hdr[2]; if (fread(hdr, 4, 2, cf) != 2) return 1; content_max = hdr[1] / 5000;
    for (uint32_t i = 0; i < hdr[0]; i++) {
      Cls e; if (fread(&e.key, 4, 1, cf) != 1 || fread(&e.count, 4, 1, cf) != 1 || fread(&e.c1, 2, 1, cf) != 1 || fread(&e.c2, 2, 1, cf) != 1) break;
      uint32_t j = (e.key * 0x9E3779B1u) >> (32 - CLB); while (CL[j].key) j = (j + 1) & ((1u << CLB) - 1); CL[j] = e;
    }
    fclose(cf); use_classes = 1; printf("classes: %u words loaded\n", hdr[0]);
  }
  cap = ntr * (size_t)passes + nte + 65536 + (size_t)gen * 64; buf = malloc(cap);
  double mem = ((double)(sizeof(Line) << LB) * NC + ((size_t)4 << MMBITS) + sizeof(W) + cap) / 1048576.0;
  printf("model: %d contexts x 2^%d lines, %.0f MB of tables; train %.1f MB, test %.1f MB\n", NC, LB, mem, ntr / 1048576.0, nte / 1048576.0);

  match_limit = (size_t)-1;
  open_lines(0, 1);
  double t0 = now(), chunk_bits = 0; size_t chunk = 4u << 20, done = 0;
  for (int p = 0; p < passes; p++) {
    for (size_t i = 0; i < ntr; i++) {
      chunk_bits += code_byte(tr[i], 1); done++;
      if (done % chunk == 0 || (p == passes - 1 && i == ntr - 1)) {
        size_t nb = done % chunk ? done % chunk : chunk;
        printf("  pass %d, %5.1f MB read: %.3f bits/byte on text it had not seen yet\n", p + 1, done / 1048576.0, chunk_bits / nb);
        fflush(stdout); chunk_bits = 0;
      }
    }
  }
  double ttrain = now() - t0;
  printf("train: %.1f s, %.2f MB/s on one core\n", ttrain, done / 1048576.0 / ttrain);

  // frozen test: nothing is learned from the test text
  match_limit = pos;
  double bits = 0; size_t chars = 0; t0 = now();
  byte_done('\n', 0);
  for (size_t i = 0; i < nte; i++) { bits += code_byte(te[i], 0); chars += (te[i] & 0xC0) != 0x80; }
  double ttest = now() - t0;
  printf("test (frozen): %.3f bits/byte, %.3f bits/char, perplexity per char %.2f; %.2f MB/s\n",
         bits / nte, bits / chars, pow(2, bits / chars), nte / 1048576.0 / ttest);

  // generation
  int np = argc > 6 ? argc - 6 : 1;
  for (int g = 0; g < np; g++) {
    const char *prompt = argc > 6 ? argv[6 + g] : "";
    byte_done('\n', 0);
    for (const char *q = prompt; *q; q++) for (int b = 7; b >= 0; b--) { predict(); update((*q >> b) & 1, 0); }
    printf("\n> %s", prompt); t0 = now(); int made = 0;
    for (int n = 0; n < gen; n++) {
      int c = 0;
      for (int b = 0; b < 8; b++) { predict(); float pt = squash(fin / temp); int bit = rnd() < pt; c = c * 2 + bit; update(bit, 0); }
      made++;
      if (c == '\n') break;
      putchar(c);
    }
    printf("\n  [%d bytes, %.0f bytes/s]\n", made, made / (now() - t0 + 1e-9));
  }
  return 0;
}
