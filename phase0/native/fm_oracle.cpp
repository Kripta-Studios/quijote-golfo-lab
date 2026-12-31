#include <algorithm>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>

// Scan original rows. Group questions by first symbol to share the memory pass.
extern "C" void scan(const uint16_t *data, int rows, int width, const int *mapping,
                     const uint16_t *questions, int nq, const int *length, int stride, int *freq) {
    std::vector<std::vector<int>> by_first(16384);
    for (int q = 0; q < nq; ++q)
        by_first[questions[q * stride]].push_back(q);
#pragma omp parallel num_threads(32)
    {
        std::vector<uint16_t> row(width);
#pragma omp for
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < width; ++i)
                row[i] = mapping[data[r * width + i]];
            for (int i = 0; i < width - 1; ++i) {
                for (int q : by_first[row[i]]) {
                    int next = i + length[q];
                    if (next >= width || row[next] == 0)
                        continue;
                    if (std::memcmp(row.data() + i, questions + q * stride, 2 * length[q]) == 0) {
#pragma omp atomic update
                        ++freq[q * 16384 + row[next]];
                    }
                }
            }
        }
    }
}
