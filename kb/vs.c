// vs.c - the nearest passages to a question: the question is a vector, a passage is a vector of small whole numbers.
// vs_top reads rows one after another; vs_cells reads only the cells of the index that lie near the question (kb/vec.py).
// build: cc -O3 -march=native -shared -o build/libvs.dylib kb/vs.c
#include <stdint.h>
static inline void put(int k, int32_t *idx, int32_t *sc, int *n, int32_t i, int32_t v) {      // keep the k best, sorted
  if (*n == k && v <= sc[k - 1]) return;
  int j = *n < k ? (*n)++ : k - 1;
  while (j > 0 && sc[j - 1] < v) { sc[j] = sc[j - 1]; idx[j] = idx[j - 1]; j--; }
  sc[j] = v; idx[j] = i;
}
static inline int32_t dot(const int8_t *r, const int16_t *q, int d) { int32_t a = 0; for (int j = 0; j < d; j++) a += r[j] * q[j]; return a; }
int vs_top(const int8_t *M, long n, int d, const int16_t *q, int k, int32_t *idx, int32_t *sc) {
  int m = 0; for (long i = 0; i < n; i++) put(k, idx, sc, &m, (int32_t)i, dot(M + i * d, q, d)); return m;
}
// rows are stored cell after cell: cell c holds rows [start[c], start[c+1]); row[i] is the passage of stored row i
int vs_cells(const int8_t *M, const int64_t *start, const int32_t *row, const int32_t *cells, int nc, int d, const int16_t *q, int k, int32_t *idx, int32_t *sc) {
  int m = 0;
  for (int c = 0; c < nc; c++) for (int64_t i = start[cells[c]]; i < start[cells[c] + 1]; i++) put(k, idx, sc, &m, row[i], dot(M + i * d, q, d));
  return m;
}
