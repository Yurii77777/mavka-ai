// sa.c - the index of the store: every position of the token stream, sorted by the tokens that follow it.
// With it, "where in the encyclopedia does this exact run of tokens occur, and what came next" is a binary search.
// Order: token numbers, left to right, at most DEPTH tokens deep (ties beyond that stay in any order).
// build: cc -O3 -march=native -o build/sa kb/sa.c -lpthread     run: build/sa data/kb/tok.u16 data/kb/sa.u32 [threads=4]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#define DEPTH 32
static uint16_t *T; static uint32_t *SA; static uint64_t N; static uint32_t V;
static uint64_t *start; static uint64_t nb; static atomic_ullong nextb;

static int cmp(const void *pa, const void *pb) {
  const uint16_t *a = T + *(const uint32_t *)pa + 2, *b = T + *(const uint32_t *)pb + 2;
  for (int i = 0; i < DEPTH - 2; i++) if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
  return 0;
}
static void *work(void *arg) {
  (void)arg;
  for (;;) {
    uint64_t b = atomic_fetch_add(&nextb, 4096); if (b >= nb) break;
    uint64_t e = b + 4096 < nb ? b + 4096 : nb;
    for (; b < e; b++) { uint64_t n = start[b + 1] - start[b]; if (n > 1) qsort(SA + start[b], n, 4, cmp); }
  }
  return NULL;
}
int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: sa tok.u16 sa.u32 [threads]\n"); return 1; }
  int nt = argc > 3 ? atoi(argv[3]) : 4; time_t t0 = time(NULL);
  FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 1; }
  fseek(f, 0, SEEK_END); N = ftell(f) / 2; fseek(f, 0, SEEK_SET);
  T = calloc(N + DEPTH + 2, 2); if (fread(T, 2, N, f) != N) { perror("read"); return 1; } fclose(f);
  for (uint64_t i = 0; i < N; i++) if (T[i] >= V) V = T[i] + 1;
  nb = (uint64_t)V * V; start = calloc(nb + 2, 8);
  for (uint64_t i = 0; i < N; i++) start[(uint64_t)T[i] * V + T[i + 1] + 2]++;
  for (uint64_t b = 2; b < nb + 2; b++) start[b] += start[b - 1];
  SA = malloc(N * 4);
  for (uint64_t i = 0; i < N; i++) SA[start[(uint64_t)T[i] * V + T[i + 1] + 1]++] = (uint32_t)i;   // start[b+1] becomes the end of bucket b
  fprintf(stderr, "sa: %.1fM tokens, vocabulary %u, buckets filled in %lds\n", N / 1e6, V, (long)(time(NULL) - t0));
  pthread_t th[64]; for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, work, NULL);
  for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
  f = fopen(argv[2], "wb"); fwrite(SA, 4, N, f); fclose(f);
  fprintf(stderr, "sa: sorted and written in %lds, %.2f GB\n", (long)(time(NULL) - t0), N * 4 / 1e9);
  return 0;
}
