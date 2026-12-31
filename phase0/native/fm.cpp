#include "libsais/libsais16.h"
#include <algorithm>
#include <cstdint>
#include <new>
#include <omp.h>
#include <vector>

using namespace std;
constexpr int V = 16384;

extern "C" int build(const uint16_t *rows, int nr, int width, const int *mapping, uint64_t *bits,
                     int *rank, int *cumulative, int threads) try {
    int n = nr * (width + 1);
    vector<uint16_t> text(n), bwt(n);
#pragma omp parallel for num_threads(threads)
    for (int i = 0; i < nr; ++i) {
        auto dst = text.data() + (nr - 1 - i) * (width + 1);
        for (int j = 0; j < width; ++j)
            dst[width - 1 - j] = mapping[rows[i * width + j]];
    }

    {
        vector<int> sa(n), freq(65536);
        int rc = libsais16_omp(text.data(), sa.data(), n, 0, freq.data(), threads);
        if (rc)
            return rc;
        for (int i = 0; i < V; ++i)
            cumulative[i + 1] = cumulative[i] + freq[i];
#pragma omp parallel for num_threads(threads)
        for (int i = 0; i < n; ++i)
            bwt[i] = text[sa[i] == 0 ? n - 1 : sa[i] - 1];
    }

    int words = (n - 1) / 64 + 1, blocks = (n - 1) / 512 + 1;
    for (int d = 0; d < 14; ++d, bits += words, rank += blocks + 1) {
        int shift = 13 - d;
#pragma omp parallel for num_threads(threads)
        for (int b = 0; b < blocks; ++b) {
            int count = 0;
            for (int j = b * 8; j < min(words, b * 8 + 8); ++j) {
                uint64_t mask = 0;
                for (int i = 0; i < min(64, n - j * 64); ++i)
                    mask |= uint64_t((bwt[j * 64 + i] >> shift) & 1) << i;
                bits[j] = mask;
                count += __builtin_popcountll(mask);
            }
            rank[b + 1] = count;
        }
        for (int b = 0; b < blocks; ++b)
            rank[b + 1] += rank[b];
        if (d == 13)
            break;
#pragma omp parallel for num_threads(threads)
        for (int b = 0; b < blocks; ++b) {
            int pos[2] = {512 * b - rank[b], n - rank[blocks] + rank[b]};
            for (int i = 0; i < min(512, n - b * 512); ++i) {
                auto token = bwt[b * 512 + i];
                text[pos[(token >> shift) & 1]++] = token;
            }
        }
        swap(bwt, text);
    }
    return 0;
} catch (const bad_alloc &) {
    return -2;
}
