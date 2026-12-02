// prep.c - meaning from a blank sheet, on the CPU: word vectors (skip-gram with negative sampling,
// trained here from the raw text) and two levels of word classes (k-means over those vectors).
// The classes let the lookup model count over "a word LIKE this" instead of "exactly this word".
//
// build: cc -O3 -march=native -o prep prep.c -lm -lpthread
// run:   ./prep train.txt classes.bin clusters.txt
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <time.h>
#include "tok.h"

#define VB 21
#define D 64
#define MINC 3
#define K1 64
#define K2 32
#define NTHREADS 4
#define EPOCHS 4
#define WINDOW 5
#define NEG 5

typedef struct { uint32_t key, count; int id; uint32_t str; } Ent;
static Ent *V; static char *pool; static size_t pool_n, pool_cap;
static int *seq; static size_t nseq;
static int nv; static int *id2slot; static float *syn0, *syn1; static int *unigram; static const int UT = 1 << 24;
static float *keep; static size_t ntok;

static Ent *find(uint32_t key) { uint32_t i = (key * 0x9E3779B1u) >> (32 - VB); while (V[i].key && V[i].key != key) i = (i + 1) & ((1u << VB) - 1); return &V[i]; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static float alpha0 = 0.03f; static size_t done_words;
static void *train_thread(void *arg) {
  long tid = (long)arg; uint64_t r = 0x9E3779B97F4A7C15ULL * (uint64_t)(tid + 1);
  size_t a = nseq * (size_t)tid / NTHREADS, b = nseq * (size_t)(tid + 1) / NTHREADS;
  float grad[D]; int sent[1024];
  for (int ep = 0; ep < EPOCHS; ep++) {
    size_t i = a;
    while (i < b) {
      int n = 0;
      while (i < b && seq[i] != -2) {                                   // one sentence, with subsampling of frequent words
        int w = seq[i++];
        if (w < 0) continue;
        r = r * 6364136223846793005ULL + 1442695040888963407ULL;
        if (keep[w] < ((r >> 40) & 0xFFFF) / 65536.0f) continue;
        if (n < 1024) sent[n++] = w;
      }
      i++;
      __sync_fetch_and_add(&done_words, (size_t)n);
      float alpha = alpha0 * (1.0f - (float)done_words / ((float)ntok * EPOCHS * 0.6f + 1)); if (alpha < alpha0 * 0.02f) alpha = alpha0 * 0.02f;
      for (int p = 0; p < n; p++) {
        r = r * 6364136223846793005ULL + 1442695040888963407ULL; int win = 1 + (int)((r >> 33) % WINDOW);
        for (int q = p - win; q <= p + win; q++) {
          if (q < 0 || q >= n || q == p) continue;
          float *v = syn0 + (size_t)sent[q] * D; memset(grad, 0, sizeof grad);
          for (int k = 0; k <= NEG; k++) {
            int target, label;
            if (k == 0) { target = sent[p]; label = 1; }
            else { r = r * 6364136223846793005ULL + 1442695040888963407ULL; target = unigram[(r >> 33) % UT]; if (target == sent[p]) continue; label = 0; }
            float *u = syn1 + (size_t)target * D, dot = 0;
            for (int d = 0; d < D; d++) dot += v[d] * u[d];
            float g = (label - (dot > 8 ? 1.0f : dot < -8 ? 0.0f : 1.0f / (1.0f + expf(-dot)))) * alpha;
            for (int d = 0; d < D; d++) { grad[d] += g * u[d]; u[d] += g * v[d]; }
          }
          for (int d = 0; d < D; d++) v[d] += grad[d];
        }
      }
    }
  }
  return NULL;
}

// spherical k-means over the rows listed in idx; writes the cluster of each into out
static void kmeans(const float *X, const int *idx, int n, int k, int iters, int *out, uint64_t seed) {
  if (k > n) k = n; if (k < 1) k = 1;
  float *C = calloc((size_t)k * D, sizeof(float)); int *cnt = calloc((size_t)k, sizeof(int));
  for (int c = 0; c < k; c++) memcpy(C + (size_t)c * D, X + (size_t)idx[(size_t)c * n / k] * D, D * sizeof(float));
  (void)seed;
  for (int it = 0; it < iters; it++) {
    for (int i = 0; i < n; i++) {
      const float *x = X + (size_t)idx[i] * D; int best = 0; float bs = -1e9f;
      for (int c = 0; c < k; c++) { const float *m = C + (size_t)c * D; float s = 0; for (int d = 0; d < D; d++) s += x[d] * m[d]; if (s > bs) { bs = s; best = c; } }
      out[i] = best;
    }
    memset(C, 0, (size_t)k * D * sizeof(float)); memset(cnt, 0, (size_t)k * sizeof(int));
    for (int i = 0; i < n; i++) { const float *x = X + (size_t)idx[i] * D; float *m = C + (size_t)out[i] * D; for (int d = 0; d < D; d++) m[d] += x[d]; cnt[out[i]]++; }
    for (int c = 0; c < k; c++) {
      float *m = C + (size_t)c * D, s = 0;
      if (!cnt[c]) { memcpy(m, X + (size_t)idx[((size_t)c * 7919 + it * 104729) % n] * D, D * sizeof(float)); continue; }
      for (int d = 0; d < D; d++) s += m[d] * m[d]; s = 1.0f / sqrtf(s + 1e-9f); for (int d = 0; d < D; d++) m[d] *= s;
    }
  }
  free(C); free(cnt);
}

int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: prep train.txt classes.bin clusters.txt\n"); return 2; }
  FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 1; }
  fseek(f, 0, SEEK_END); size_t n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
  unsigned char *txt = malloc(n + 1); if (fread(txt, 1, n, f) != n) return 1; fclose(f); txt[n] = '\n';
  double t0 = now();
  V = calloc((size_t)1 << VB, sizeof(Ent)); pool_cap = 64u << 20; pool = malloc(pool_cap);
  seq = malloc((n / 2 + 16) * sizeof(int)); uint32_t *keys = malloc((n / 2 + 16) * sizeof(uint32_t));
  Tok t = {0}; size_t wstart = 0; size_t types = 0;
  for (size_t i = 0; i <= n; i++) {
    int c = txt[i]; int had = t.len;
    if (tok_feed(&t, c)) { if (!had) wstart = i; continue; }
    if (had) {
      Ent *e = find(t.wl ? t.wl : 1);
      if (!e->key) { e->key = t.wl ? t.wl : 1; e->id = -1; e->str = (uint32_t)pool_n; size_t l = i - wstart; if (l > 60) l = 60;
        if (pool_n + l + 1 < pool_cap) { memcpy(pool + pool_n, txt + wstart, l); pool[pool_n + l] = 0; pool_n += l + 1; } types++; }
      e->count++; keys[nseq] = e->key; seq[nseq++] = 0; ntok++;
      tok_reset(&t);
    }
    if (c == '\n') { keys[nseq] = 0; seq[nseq++] = -2; }
  }
  for (uint32_t i = 0; i < (1u << VB); i++) if (V[i].key && V[i].count >= MINC) V[i].id = nv++;
  id2slot = malloc((size_t)nv * sizeof(int));
  for (uint32_t i = 0; i < (1u << VB); i++) if (V[i].key && V[i].id >= 0) id2slot[V[i].id] = (int)i;
  for (size_t i = 0; i < nseq; i++) if (seq[i] != -2) seq[i] = find(keys[i])->id;
  free(keys);
  printf("text: %.1f MB, %zu word tokens, %zu word types, %d kept (seen %d+ times); %.1f s\n", n / 1048576.0, ntok, types, nv, MINC, now() - t0);

  // skip-gram with negative sampling
  syn0 = malloc((size_t)nv * D * sizeof(float)); syn1 = calloc((size_t)nv * D, sizeof(float));
  uint64_t r = 88172645463325252ULL;
  for (size_t i = 0; i < (size_t)nv * D; i++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; syn0[i] = ((r >> 40) / 16777216.0f - 0.5f) / D; }
  keep = malloc((size_t)nv * sizeof(float)); unigram = malloc((size_t)UT * sizeof(int));
  double z = 0; for (int i = 0; i < nv; i++) z += pow(V[id2slot[i]].count, 0.75);
  { int w = 0; double acc = pow(V[id2slot[0]].count, 0.75) / z; for (int i = 0; i < UT; i++) { unigram[i] = w; if ((double)i / UT > acc && w < nv - 1) { w++; acc += pow(V[id2slot[w]].count, 0.75) / z; } } }
  for (int i = 0; i < nv; i++) { double fr = (double)V[id2slot[i]].count / ntok; keep[i] = (float)(fr > 1e-4 ? sqrt(1e-4 / fr) + 1e-4 / fr : 1.0); }
  t0 = now(); pthread_t th[NTHREADS];
  for (long i = 0; i < NTHREADS; i++) pthread_create(&th[i], NULL, train_thread, (void *)i);
  for (int i = 0; i < NTHREADS; i++) pthread_join(th[i], NULL);
  printf("word vectors: %d words x %d numbers, %d epochs, %.1f s on %d threads\n", nv, D, EPOCHS, now() - t0, NTHREADS);

  // two levels of classes over the normalized vectors of words seen 5+ times
  t0 = now();
  for (int i = 0; i < nv; i++) { float *v = syn0 + (size_t)i * D, s = 0; for (int d = 0; d < D; d++) s += v[d] * v[d]; s = 1.0f / sqrtf(s + 1e-9f); for (int d = 0; d < D; d++) v[d] *= s; }
  int *order = malloc((size_t)nv * sizeof(int)), m = 0;
  for (int i = 0; i < nv; i++) if (V[id2slot[i]].count >= 5) order[m++] = i;
  // sort by count, descending, so the initial centres are spread over frequency
  for (int gap = m / 2; gap > 0; gap /= 2) for (int i = gap; i < m; i++) { int x = order[i], j = i; while (j >= gap && V[id2slot[order[j - gap]]].count < V[id2slot[x]].count) { order[j] = order[j - gap]; j -= gap; } order[j] = x; }
  int *c1 = malloc((size_t)m * sizeof(int)); kmeans(syn0, order, m, K1, 15, c1, 1);
  uint16_t *cl1 = malloc((size_t)nv * sizeof(uint16_t)), *cl2 = malloc((size_t)nv * sizeof(uint16_t));
  for (int i = 0; i < nv; i++) cl1[i] = cl2[i] = 0xFFFF;
  int *sub = malloc((size_t)m * sizeof(int)), *subc = malloc((size_t)m * sizeof(int));
  for (int c = 0; c < K1; c++) {
    int k = 0; for (int i = 0; i < m; i++) if (c1[i] == c) sub[k++] = order[i];
    if (!k) continue;
    kmeans(syn0, sub, k, k / 12 < K2 ? (k / 12 > 0 ? k / 12 : 1) : K2, 10, subc, 2);
    for (int i = 0; i < k; i++) { cl1[sub[i]] = (uint16_t)c; cl2[sub[i]] = (uint16_t)(c * K2 + subc[i]); }
  }
  printf("classes: %d words into %d coarse and up to %d fine classes, %.1f s\n", m, K1, K1 * K2, now() - t0);

  FILE *o = fopen(argv[2], "wb"); uint32_t hdr[2] = {(uint32_t)nv, (uint32_t)ntok}; fwrite(hdr, 4, 2, o);
  for (int i = 0; i < nv; i++) { Ent *e = &V[id2slot[i]]; fwrite(&e->key, 4, 1, o); fwrite(&e->count, 4, 1, o); fwrite(&cl1[i], 2, 1, o); fwrite(&cl2[i], 2, 1, o); }
  fclose(o);
  FILE *g = fopen(argv[3], "w");
  for (int c = 0; c < K1; c++) {
    fprintf(g, "class %2d:", c); int shown = 0;
    for (int i = 0; i < m && shown < 14; i++) if (c1[i] == c) { fprintf(g, " %s", pool + V[id2slot[order[i]]].str); shown++; }
    fprintf(g, "\n");
  }
  fprintf(g, "\nsome fine classes:\n");
  for (int fc = 0; fc < K1 * K2; fc += 97) {
    int shown = 0; for (int i = 0; i < m && shown < 12; i++) if (cl2[order[i]] == fc) { if (!shown) fprintf(g, "fine %4d:", fc); fprintf(g, " %s", pool + V[id2slot[order[i]]].str); shown++; }
    if (shown) fprintf(g, "\n");
  }
  fclose(g);
  return 0;
}
