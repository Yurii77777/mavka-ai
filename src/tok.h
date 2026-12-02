// tok.h - the one definition of "a word" shared by prep.c and cm2.c: feed bytes, get two rolling hashes
// of the current word: `w` over the raw bytes (case kept) and `wl` over the lowercased bytes (ASCII and Cyrillic).
#include <stdint.h>
typedef struct { uint32_t w, wl; int len, lead, pend; } Tok;

static inline uint32_t tok_upd(uint32_t h, int c) { return (h + (uint32_t)c + 1) * 0x2F0B3A55u; }

// Returns 1 when c belongs to a word. General punctuation (lead 0xE2: dashes, quotes) and Latin-1
// punctuation (lead 0xC2: « » nbsp) are separators, like every ASCII byte that is not a letter, digit or '.
static inline int tok_feed(Tok *t, int c) {
  int isw;
  if (c < 0x80) { t->lead = 0; isw = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '\''; }
  else { if (c >= 0xC0) t->lead = c; isw = !(t->lead == 0xE2 || t->lead == 0xC2 || t->lead == 0); }
  if (!isw) { t->pend = 0; return 0; }
  t->w = tok_upd(t->w, c); t->len++;
  if (c < 0x80) { t->wl = tok_upd(t->wl, (c >= 'A' && c <= 'Z') ? c + 32 : c); t->pend = 0; }
  else if (c >= 0xC0) { if (c >= 0xE0) t->wl = tok_upd(t->wl, c); else t->pend = c; }      // a 2-byte lead waits for its second byte
  else if (t->pend) {
    int a = t->pend, b = c; t->pend = 0;
    if (a == 0xD0 && b >= 0x90 && b <= 0x9F) b += 0x20;                                   // А..П -> а..п
    else if (a == 0xD0 && b >= 0xA0 && b <= 0xAF) { a = 0xD1; b -= 0x20; }                // Р..Я -> р..я
    else if (a == 0xD0 && (b == 0x81 || b == 0x84 || b == 0x86 || b == 0x87)) { a = 0xD1; b += 0x10; }  // Ё Є І Ї
    else if (a == 0xD2 && b == 0x90) b = 0x91;                                            // Ґ -> ґ
    t->wl = tok_upd(tok_upd(t->wl, a), b);
  } else t->wl = tok_upd(t->wl, c);
  return 1;
}
static inline void tok_reset(Tok *t) { t->w = t->wl = 0; t->len = 0; t->pend = 0; }
