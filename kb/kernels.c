/* Integer and byte operations. The caller owns every array, including scratch.
 * There are no pointers to the store or the current conversation between calls. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Stable radix sort of positions into ids[n]. Return sorted distinct ids and
 * the column of each occurrence. All output arrays have n elements except
 * work[2*n]. Zero means empty input or an unsupported id range. */
size_t mavka_columns_v1(const int32_t *ids, size_t n, int64_t *columns,
                        uint32_t *inverse, uint32_t *work) {
    if (!n || n > INT32_MAX) return 0;
    uint32_t bins[4][256] = {{0}};
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] < 0) return 0;
        for (unsigned pass = 0; pass < 4; ++pass)
            ++bins[pass][((uint32_t)ids[i] >> (8 * pass)) & 255u];
    }

    const uint32_t *src = NULL;
    uint32_t *dst = work;
    for (unsigned pass = 0; pass < 4; ++pass) {
        uint32_t *offset = bins[pass];
        if (offset[0] == n) continue;
        uint32_t start = 0;
        for (size_t b = 0; b < 256; ++b) {
            uint32_t count = offset[b];
            offset[b] = start;
            start += count;
        }
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t j = src ? src[i] : i;
            uint32_t bucket = ((uint32_t)ids[j] >> (8 * pass)) & 255u;
            dst[offset[bucket]++] = j;
        }
        src = dst;
        dst = dst == work ? work + n : work;
    }

    uint32_t used = 0;
    int32_t last = -1;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t j = src ? src[i] : i;
        if (ids[j] != last) {
            last = ids[j];
            columns[used++] = last;
        }
        inverse[j] = used - 1;
    }
    return used;
}

/* Each selected row is a set of distinct, NUL-separated byte strings.
 * The query has a trailing NUL. Count common and remaining elements in
 * out[count][2], in input order. Reject invalid references before reading. */
int mavka_overlaps_v1(const int32_t *rows, size_t count, const uint64_t *off,
                      const uint8_t *present, size_t n, const uint8_t *data,
                      size_t bytes, const uint8_t *query, size_t length,
                      uint32_t *out) {
    if (length && query[length - 1] != 0) return 0;
    for (size_t i = 0; i < count; ++i) {
        if (rows[i] < 0 || (size_t)rows[i] >= n) return 0;
        size_t row = (size_t)rows[i];
        uint64_t begin = off[row], end = off[row + 1];
        if (!present[row] || begin > end || end > bytes || end - begin > UINT32_MAX)
            return 0;
        uint32_t common = 0, other = 0;
        size_t p = (size_t)begin;
        while (p < end) {
            const uint8_t *cut = memchr(data + p, 0, (size_t)end - p);
            size_t size = cut ? (size_t)(cut - (data + p)) : (size_t)end - p;
            if (!size || (cut && p + size + 1 == end)) return 0;
            size_t j = 0;
            while (j < length) {
                const uint8_t *next = memchr(query + j, 0, length - j);
                size_t width = (size_t)(next - (query + j));
                if (width == size && memcmp(data + p, query + j, size) == 0) break;
                j += width + 1;
            }
            if (j < length) ++common;
            else ++other;
            p += size + (cut != NULL);
        }
        out[2 * i] = common;
        out[2 * i + 1] = other;
    }
    return 1;
}
