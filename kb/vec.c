// vec.c - word vectors learned on the CPU from the store itself. No layers, no attention: one table of numbers.
// A word is the sum of its own row and the rows of its pieces of 3-5 letters ("<шев", "шевч", "енка>" ...), so the forms
// of one word (Шевченко, Шевченка, Шевченком) share most of their rows and a word never seen still gets a vector.
// Learning: a word must tell its neighbours (5 to each side) from 5 random words. Threads write the table without locks.
// in:  words.i32, woff.u64, vocab.tsv (kb/words.py)      out: wv.f32 (a vector per word), ng.f32 (a row per piece)
// usage: build/vec data/kb [dim 100] [epochs 2] [threads 6]
//        build/vec data/kb mend      what a stopped run left beside the two tables is put right, nothing is learned
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#define NG (1 << 20)
#define WIN 5
#define NEG 5
#define TAB (1 << 24)
#define MAXS 1024
static int V, D = 100, EP = 2, TH = 6; static float *IN, *OUT, LR = 0.05f, SIG[1024];
static const int32_t *W; static const uint64_t *OFF; static uint64_t NW, NP; static uint32_t *goff; static int32_t *gl, *neg; static float *keep;
static volatile uint64_t done; static double t0;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static const void *map(const char *d, const char *f, uint64_t *sz) {
  char p[1024]; snprintf(p, sizeof p, "%s/%s", d, f); int fd = open(p, O_RDONLY); if (fd < 0) { perror(p); exit(1); }
  struct stat s; fstat(fd, &s); *sz = s.st_size; return mmap(0, s.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
}
uint32_t piece_hash(const unsigned char *s, int n) { uint32_t h = 2166136261u; for (int i = 0; i < n; i++) { h ^= s[i]; h *= 16777619u; } return h % NG; }
static inline uint64_t rnd(uint64_t *x) { *x ^= *x << 13; *x ^= *x >> 7; *x ^= *x << 17; return *x; }
static void *work(void *arg) {
  long id = (long)arg; uint64_t seed = 88172645463325252ull + id * 7919, a = NP * id / TH, b = NP * (id + 1) / TH, local = 0, total = (uint64_t)EP * NW;
  float *h = malloc(D * sizeof(float)), *e = malloc(D * sizeof(float)); int32_t sen[MAXS];
  for (int ep = 0; ep < EP; ep++) for (uint64_t p = a; p < b; p++) {
    int n = 0;
    for (uint64_t i = OFF[p]; i < OFF[p + 1] && n < MAXS; i++) { int32_t w = W[i]; if (w >= 0 && (rnd(&seed) & 0xFFFFFF) < keep[w] * 0x1000000) sen[n++] = w; }
    local += OFF[p + 1] - OFF[p]; if ((p & 1023) == 0) { done += local; local = 0; }
    float lr = LR * (1 - (float)done / (total + 1)); if (lr < LR * 1e-4f) lr = LR * 1e-4f;
    for (int pos = 0; pos < n; pos++) {
      int32_t c = sen[pos]; const int32_t *g = gl + goff[c]; int ng = goff[c + 1] - goff[c], sh = rnd(&seed) % WIN;
      memset(h, 0, D * sizeof(float)); memset(e, 0, D * sizeof(float));
      for (int k = 0; k < ng; k++) { const float *r = IN + (size_t)g[k] * D; for (int j = 0; j < D; j++) h[j] += r[j]; }
      float inv = 1.0f / ng; for (int j = 0; j < D; j++) h[j] *= inv;
      for (int q = pos - WIN + sh; q <= pos + WIN - sh; q++) {
        if (q < 0 || q >= n || q == pos) continue;
        for (int k = 0; k <= NEG; k++) {
          int32_t t = k ? neg[rnd(&seed) & (TAB - 1)] : sen[q]; if (k && t == sen[q]) continue;
          float *o = OUT + (size_t)t * D, f = 0; for (int j = 0; j < D; j++) f += h[j] * o[j];
          float s = f >= 8 ? 1 : f < -8 ? 0 : SIG[(int)fminf((f + 8) * 64, 1023)], gr = ((k == 0) - s) * lr;
          for (int j = 0; j < D; j++) { e[j] += gr * o[j]; o[j] += gr * h[j]; }
        }
      }
      for (int k = 0; k < ng; k++) { float *r = IN + (size_t)g[k] * D; for (int j = 0; j < D; j++) r[j] += e[j]; }
    }
    if (id == 0 && (p - a) % 200000 == 0) fprintf(stderr, "  epoch %d: %.0f%% of all, %.0f thousand words a second, step %.4f\n", ep + 1, 100.0 * done / total, done / (now() - t0) / 1e3, lr);
  }
  done += local; return 0;
}
// The two tables are put in place as one. While that is done the pair that was there stands beside under second names, wv.f32.old and
// ng.f32.old, and kb/vec.py reads no table while either name is there. The name of the pieces is made first and taken away last, whoever
// takes the names away (a run that ends, mend): so what a stopped run or a stopped mend left is told by the names alone, at every step.
//   both names         a pair was being put in place over the old one, or the old one was going back: the old pair goes back whole.
//                      The new tables that wait go first; then each table in place that is not the old one is made the old one again
//                      (a link under a third name, moved over it), and the two names stay till both are; then the words' name goes, then the pieces'.
//   ng.f32.old alone   no table moved yet, or the new pair is in place and the names were going, or the old pair is back: the pair in place is whole.
//   wv.f32.old alone   never left by this build: the two tables in place may be of two runs, and nothing whole is left to go back to.
//                      Only a new pair ends it: the vectors are learned again.
// The new tables are written whole as wv.f32.new and ng.f32.new before either moves; the words move first. So ng.f32.new with no wv.f32.new
// beside it says: the new words took their place and the new pieces did not. With both names beside, the old pair goes back. With no name and
// no ng.f32 in place it is a first pair stopped after one table (a run with no whole pair to keep takes ng.f32 and a lone wv.f32.old away
// before it moves a table): the new pieces, whole, take their place. With no name and both tables in place it was left by an older build,
// which took the names away before the new pieces: the pair in place cannot be told from a mixed one. It gets the name wv.f32.old, and that
// first, so the doubt outlives the pieces: learn again.
// VEC_DIES=n: the trial of a stop - the run ends, as if killed, before its change number n + 1 of the names.
static char wv[1040], ng[1040], wvo[1040], ngo[1040], wvn[1040], ngn[1040];
static void step(void) { static int n; const char *e = getenv("VEC_DIES"); if (e && n++ >= atoi(e)) _exit(9); }
static int mv(const char *a, const char *b) { step(); return rename(a, b); }
static int ln(const char *a, const char *b) { step(); return link(a, b); }
static void rm(const char *a) { if (access(a, F_OK) == 0) { step(); remove(a); } }
static int has(const char *a) { return access(a, F_OK) == 0; }
static int same(const char *a, const char *b) { struct stat x, y; return stat(a, &x) == 0 && stat(b, &y) == 0 && x.st_dev == y.st_dev && x.st_ino == y.st_ino; }
static int again(const char *old, const char *at) {    // the table in place is made the old one again; the second name stays
  char t[1060]; snprintf(t, sizeof t, "%s.back", at);
  if (same(old, at)) return 0;
  rm(t); return ln(old, t) || mv(t, at);
}
static int back(void) {                                // both names stand: the old pair goes back whole, and the names go only after it, the pieces' last
  rm(ngn); rm(wvn);
  if (again(ngo, ng) || again(wvo, wv)) return 1;
  rm(wvo); rm(ngo); return 0;
}
static int mend(void) {                                // -> 0: the pair in place is whole (or there is none); 1: it may be of two runs; -1: a table could not be moved
  int hw = has(wvo), hn = has(ngo), half = has(ngn) && !has(wvn);
  if (hw && hn) return back() ? -1 : 0;
  if (hn) {                                            // the pair in place is whole; new pieces with no new words beside are of no pair, and go before the name
    if (half) rm(ngn);
    rm(ngo); return 0;
  }
  if (hw) {                                            // nothing whole to go back to
    if (half) rm(ngn);
    return 1;
  }
  if (half && has(wv) && !has(ng)) return mv(ngn, ng) ? -1 : 0;      // a first pair: the new pieces take their place, and the pair is the new one, whole
  if (half && has(wv)) {                               // left by an older build: the doubt gets its name before the pieces go
    if (ln(wv, wvo)) return -1;
    rm(ngn); return 1;
  }
  if (half) rm(ngn);                                   // the new words are gone again (a run that gave up): the pieces alone are of no pair
  return 0;
}
int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: vec dir [dim] [epochs] [threads] | vec dir mend\n"); return 1; }
  const char *d = argv[1]; snprintf(wv, sizeof wv, "%s/wv.f32", d); snprintf(ng, sizeof ng, "%s/ng.f32", d); snprintf(wvo, sizeof wvo, "%s.old", wv); snprintf(ngo, sizeof ngo, "%s.old", ng);
  snprintf(wvn, sizeof wvn, "%s.new", wv); snprintf(ngn, sizeof ngn, "%s.new", ng);
  if (argc == 3 && !strcmp(argv[2], "mend")) {
    int m = mend(); if (m < 0) { perror("vec: a table could not be moved to its place"); return 1; }
    fprintf(stderr, m ? "vec: wv.f32.old stands alone: wv.f32 and ng.f32 may be of two runs and no whole pair is left. Learn the vectors again\n" : "vec: no second name is left beside the tables: the pair in place is whole\n"); return m != 0;
  }
  if (argc > 2) D = atoi(argv[2]); if (argc > 3) EP = atoi(argv[3]); if (argc > 4) TH = atoi(argv[4]);
  if (D < 1 || EP < 1 || TH < 1 || TH > 64) { fprintf(stderr, "vec: dim and epochs are 1 or more, threads 1 to 64: nothing is written\n"); return 1; }
  if (mend() < 0) { perror("vec: what a stopped run left could not be put right, nothing is learned"); return 1; }      // before a new table is written: a new wv.f32.new would hide that the pair in place is half new
  uint64_t sz; W = map(d, "words.i32", &sz); NW = sz / 4; OFF = map(d, "woff.u64", &sz); NP = sz / 8 - 1;
  char p[1024], line[4096]; snprintf(p, sizeof p, "%s/vocab.tsv", d); FILE *f = fopen(p, "r"); if (!f) { perror(p); return 1; } int cap = 1 << 20; char **word = malloc(cap * sizeof(char *)); double *cnt = malloc(cap * sizeof(double)), tot = 0;
  while (fgets(line, sizeof line, f)) {
    char *tab = strchr(line, '\t'); if (!tab) continue; *tab = 0;
    if (V == cap) { cap *= 2; word = realloc(word, cap * sizeof(char *)); cnt = realloc(cnt, cap * sizeof(double)); }
    word[V] = strdup(line); cnt[V] = atof(tab + 1); tot += cnt[V]; V++;
  }
  fclose(f); if (!V) { fprintf(stderr, "vec: %s has no word: nothing to learn, nothing is written\n", p); return 1; }
  goff = malloc((V + 1) * sizeof(uint32_t)); size_t gcap = (size_t)V * 32 + 64, gn = 0; gl = malloc(gcap * sizeof(int32_t));       // a word: its own row, then its pieces
  for (int w = 0; w < V; w++) {
    goff[w] = gn; unsigned char s[512]; int L = snprintf((char *)s, sizeof s, "<%s>", word[w]), cp[512], nc = 0; if (L >= (int)sizeof s) L = sizeof s - 1;      // a word longer than the buffer is cut: snprintf tells the length it wanted
    for (int i = 0; i < L; i++) if ((s[i] & 0xC0) != 0x80) cp[nc++] = i;
    cp[nc] = L; while (gn + 3 * nc + 8 > gcap) { gcap *= 2; gl = realloc(gl, gcap * sizeof(int32_t)); }
    gl[gn++] = w;
    for (int n = 3; n <= 5; n++) for (int i = 0; i + n <= nc; i++) { if (n == nc) continue; gl[gn++] = V + piece_hash(s + cp[i], cp[i + n] - cp[i]); }
  }
  goff[V] = gn;
  keep = malloc(V * sizeof(float)); for (int w = 0; w < V; w++) { double fr = cnt[w] / tot, k = sqrt(1e-4 / fr) + 1e-4 / fr; keep[w] = k > 1 ? 1 : k; }
  neg = malloc((size_t)TAB * sizeof(int32_t)); double z = 0, acc = 0; for (int w = 0; w < V; w++) z += pow(cnt[w], 0.75);
  for (int w = 0, i = 0; w < V; w++) { acc += pow(cnt[w], 0.75) / z; while (i < TAB && (double)i / TAB < acc) neg[i++] = w; }
  for (int i = 0; i < 1024; i++) SIG[i] = 1 / (1 + expf(-((i + 0.5f) / 64 - 8)));
  size_t rows = (size_t)V + NG; IN = malloc(rows * D * sizeof(float)); OUT = calloc((size_t)V * D, sizeof(float)); uint64_t seed = 1234567;
  for (size_t i = 0; i < rows * D; i++) IN[i] = ((rnd(&seed) & 0xFFFFFF) / (float)0x1000000 - 0.5f) / D;
  fprintf(stderr, "vec: %.0fM words, %d in the vocabulary, %.1f pieces a word, table %.2f GB, %d numbers a word, %d passes, %d threads\n",
          NW / 1e6, V, (double)gn / V - 1, (rows + V) * D * 4 / 1e9, D, EP, TH);
  t0 = now(); pthread_t th[64]; for (long i = 0; i < TH; i++) pthread_create(&th[i], 0, work, (void *)i); for (int i = 0; i < TH; i++) pthread_join(th[i], 0);
  double dt = now() - t0; float *v = malloc(D * sizeof(float));
  int bad = 0;                                           // both tables are written whole under a second name, every write is checked, and only then do they take their names
  f = fopen(wvn, "wb"); if (!f) { perror(wvn); return 1; }
  for (int w = 0; w < V; w++) {
    int n = goff[w + 1] - goff[w]; memset(v, 0, D * sizeof(float));
    for (int k = 0; k < n; k++) { const float *r = IN + (size_t)gl[goff[w] + k] * D; for (int j = 0; j < D; j++) v[j] += r[j] / n; }
    bad |= fwrite(v, sizeof(float), D, f) != (size_t)D;
  }
  bad |= fclose(f) != 0; f = fopen(ngn, "wb"); if (!f) { perror(ngn); remove(wvn); return 1; }
  bad |= fwrite(IN + (size_t)V * D, sizeof(float), (size_t)NG * D, f) != (size_t)NG * D; bad |= fclose(f) != 0;
  int m = mend(), was = !m && has(wv) && has(ng);      // what a stopped run left is put right first; was: a whole pair is in place, to go back to
  if (bad || m < 0 || (was && (ln(ng, ngo) || ln(wv, wvo)))) {                     // nothing moved yet: a second name made here goes, the tables that were there stay as they were
    perror("vec: the vectors were not written whole, the tables that were there stay"); if (was) rm(ngo); rm(ngn); rm(wvn); return 1;
  }
  if (!was) { rm(ng); rm(wvo); }                         // no whole pair to keep: a table with no pair, or of a pair in doubt, goes before a new one comes, the pieces first
  int put = mv(wvn, wv) == 0;
  if (!put || mv(ngn, ng)) {
    perror("vec: the new tables were not put in place, the tables that were there go back");
    if (was) { if (back()) perror(wvo); }
    else { rm(ngn); rm(wvn); if (put) rm(wv); }          // a first pair: the new pieces go first, then the new words
    return 1;
  }
  rm(wvo); rm(ngo);
  printf("vec: learned in %.0f s on %d threads, %.0f thousand words a second; wv.f32 %.2f GB, ng.f32 %.2f GB\n", dt, TH, EP * NW / dt / 1e3, (double)V * D * 4 / 1e9, (double)NG * D * 4 / 1e9);
  return 0;
}
