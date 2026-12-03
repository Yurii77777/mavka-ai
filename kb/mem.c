// mem.c - the exact memory: questions to the sorted index of the store (see sa.c). A shared library for Python.
// Both files stay on disk (mmap); a question touches a few dozen pages of them.
// build: cc -O3 -march=native -shared -o build/libmem.dylib kb/mem.c
#include <stdio.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
static const uint16_t *T; static const uint32_t *SA; static uint64_t N;

static const void *map(const char *p, uint64_t *sz) {
  int fd = open(p, O_RDONLY); if (fd < 0) return 0; struct stat s; fstat(fd, &s); *sz = s.st_size;
  void *m = mmap(0, s.st_size, PROT_READ, MAP_PRIVATE, fd, 0); return m == MAP_FAILED ? 0 : m;
}
long mem_open(const char *tok, const char *sa) {
  uint64_t a, b; T = map(tok, &a); SA = map(sa, &b); if (!T || !SA || a / 2 != b / 4) return -1; N = a / 2; return (long)N;
}
static inline int cmpn(uint32_t pos, const uint16_t *p, int m) {       // the suffix at pos against the pattern, first m tokens
  for (int i = 0; i < m; i++) { uint16_t t = pos + i < N ? T[pos + i] : 0; if (t != p[i]) return t < p[i] ? -1 : 1; }
  return 0;
}
static void range(const uint16_t *p, int m, uint64_t lo, uint64_t hi, uint64_t *rl, uint64_t *rh) {   // inside [lo,hi)
  uint64_t a = lo, b = hi;
  while (a < b) { uint64_t c = (a + b) / 2; if (cmpn(SA[c], p, m) < 0) a = c + 1; else b = c; }
  *rl = a; b = hi;
  while (a < b) { uint64_t c = (a + b) / 2; if (cmpn(SA[c], p, m) <= 0) a = c + 1; else b = c; }
  *rh = a;
}
// The longest ending of ctx[0..n) (at most K tokens) that occurs at least `need` times. Returns its length, 0 if none.
int mem_longest(const uint16_t *ctx, int n, int K, uint64_t need, uint64_t *lo, uint64_t *hi) {
  int a = 0, b = n < K ? n : K; uint64_t l = 0, h = N;
  while (a < b) {
    int k = (a + b + 1) / 2; uint64_t x, y; range(ctx + n - k, k, 0, N, &x, &y);
    if (y - x >= need) { a = k; l = x; h = y; } else b = k - 1;
  }
  *lo = l; *hi = h; return a;
}
// For every position i of seq: the longest earlier context seen in the store (k, how often n, how often followed by
// the true token c), and the same for the longest context seen at least `need` times. out = 6 ints per position.
void mem_score(const uint16_t *seq, long n, int K, uint64_t need, const uint8_t *brk, int32_t *out) {
  long s = 0;                                                        // the context never crosses a break (brk[i] = 1)
  for (long i = 0; i < n; i++) {
    if (brk && brk[i]) s = i;
    int have = (int)(i - s); uint16_t pat[64];
    for (int pass = 0; pass < 2; pass++) {
      uint64_t lo, hi, a, b; int k = mem_longest(seq + s, have, K, pass ? need : 1, &lo, &hi);
      for (int j = 0; j < k; j++) pat[j] = seq[i - k + j];
      pat[k] = seq[i]; range(pat, k + 1, lo, hi, &a, &b);
      out[i * 6 + pass * 3] = k; out[i * 6 + pass * 3 + 1] = (int32_t)(hi - lo > 2000000000u ? 2000000000u : hi - lo); out[i * 6 + pass * 3 + 2] = (int32_t)(b - a);
    }
  }
}
// What follows the longest ending of ctx that occurs at least `need` times: distinct next tokens with counts.
int mem_next(const uint16_t *ctx, int n, int K, uint64_t need, uint16_t *toks, uint32_t *cnts, int max, int *kout, uint64_t *first) {
  uint64_t lo, hi; int k = mem_longest(ctx, n, K, need, &lo, &hi), m = 0; *kout = k; *first = lo < N ? SA[lo] : 0;
  uint64_t pos = lo;
  while (pos < hi && m < max) {
    uint32_t p = SA[pos] + k; uint16_t t = p < N ? T[p] : 0; uint64_t a = pos, b = hi;
    while (a < b) { uint64_t c = (a + b) / 2; uint32_t q = SA[c] + k; if ((q < N ? T[q] : 0) <= t) a = c + 1; else b = c; }
    toks[m] = t; cnts[m] = (uint32_t)(a - pos); m++; pos = a;
  }
  return m;
}
// Where the pattern occurs: up to max positions in the store. Returns the number of occurrences.
uint64_t mem_find(const uint16_t *p, int m, uint32_t *out, int max) {
  uint64_t lo, hi; range(p, m, 0, N, &lo, &hi);
  for (uint64_t i = lo; i < hi && (int)(i - lo) < max; i++) out[i - lo] = SA[i];
  return hi - lo;
}
