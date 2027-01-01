#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <mutex>
#include <omp.h>
#include <vector>

using namespace std;
constexpr int V = 16384, levels = 14, max_views = 20;
struct Range {
    int l, r;
    int size() const { return r - l; }
};

struct Matrix {
    const uint64_t *bits;
    const int *rank, *cumulative, *offset;
    int n, sign;

    int ones(int depth, int p) const {
        auto row = bits + int64_t(depth) * ((n + 63LL) / 64);
        auto sums = rank + int64_t(depth) * ((n + 511LL) / 512 + 1);
        int result = sums[p / 512];
        for (int i = p / 512 * 8; i < p / 64; ++i)
            result += __builtin_popcountll(row[i]);
        if (p % 64)
            result += __builtin_popcountll(row[p / 64] & ((1ULL << (p % 64)) - 1));
        return result;
    }

    void split(int depth, Range range, Range &left, Range &right) const {
        if (range.l < 0 || range.r > n || range.l >= range.r) {
            left = right = {0, 0};
            return;
        }
        int a = ones(depth, range.l), b = ones(depth, range.r);
        int zeros = n - rank[(depth + 1) * ((n + 511LL) / 512 + 1) - 1];
        left = {range.l - a, range.r - b};
        right = {zeros + a, zeros + b};
    }

    Range extend(Range range, int token) const {
        for (int d = 0; d < levels; ++d) {
            Range a, b;
            split(d, range, a, b);
            range = (token & (8192 >> d)) ? b : a;
            if (!range.size())
                return {0, 0};
        }
        return {range.l + offset[token], range.r + offset[token]};
    }
};

using Ranges = array<Range, max_views>;
using Hit = pair<int, int>; // (frequency, -token) breaks ties by smallest token ID.

struct Search {
    const Matrix *views;
    int count, k;
    vector<Hit> hits;
    int total;

    int extend(Ranges &ranges, int token, bool first) const {
        int n = 0;
        for (int i = 0; i < count; ++i) {
            const auto &m = views[i];
            ranges[i] = first ? Range{m.cumulative[token], m.cumulative[token + 1]}
                              : m.extend(ranges[i], token);
            n += m.sign * ranges[i].size();
        }
        return n;
    }

    void dfs(const Ranges &ranges, int depth, int prefix, int size) {
        if (size <= 0)
            return;
        // Visit the zero path even when pruned, to subtract terminal rows.
        if (prefix && int(hits.size()) == k && Hit{size, -prefix} <= hits.front())
            return;
        if (depth == levels) {
            if (!prefix) {
                total -= size;
                return;
            }
            if (int(hits.size()) == k) {
                pop_heap(hits.begin(), hits.end(), greater<Hit>());
                hits.pop_back();
            }
            hits.emplace_back(size, -prefix);
            push_heap(hits.begin(), hits.end(), greater<Hit>());
            return;
        }
        Ranges left, right;
        int n = 0;
        for (int i = 0; i < count; ++i) {
            views[i].split(depth, ranges[i], left[i], right[i]);
            n += views[i].sign * left[i].size();
        }
        int high = prefix | (8192 >> depth);
        if (n >= size - n) {
            dfs(left, depth + 1, prefix, n);
            dfs(right, depth + 1, high, size - n);
        } else {
            dfs(right, depth + 1, high, size - n);
            dfs(left, depth + 1, prefix, n);
        }
    }

    void frequencies(const Ranges &ranges, int n) {
        hits.clear();
        total = n;
        dfs(ranges, 0, 0, n);
    }
};

extern "C" int counts(const Matrix *views, int count, int k, const uint16_t *ids, int length,
                      int *out) {
    Search query{views, count, k, {}, 0};
    Ranges ranges;
    int n = 0;
    for (int t = 0; t < length; ++t) {
        if (ids[t] < 2)
            n = 0;
        else
            n = query.extend(ranges, ids[t], t == 0 || ids[t - 1] < 2);
    }
    query.frequencies(ranges, n);
    for (auto [freq, neg] : query.hits)
        out[-neg] = freq;
    return query.total;
}

struct Run {
    Ranges ranges;
    int size, last;
};

struct Histogram {
    once_flag ready;
    vector<Hit> hits;
    int total;
};

using Sparse = vector<vector<pair<int, float>>>;

extern "C" Sparse *new_sparse(int rows) { return new Sparse(rows); }
extern "C" void free_sparse(Sparse *rows) { delete rows; }

extern "C" void pack_sparse(const Sparse *rows, int *offsets, int *positions, float *values) {
    int pos = 0;
    *offsets++ = 0;
    for (auto &row : *rows) {
        for (auto [column, weight] : row) {
            positions[pos] = column;
            values[pos++] = weight;
        }
        *offsets++ = pos;
    }
}

// CPU inference writes each dense row exactly once. Only classes with observed
// mass require an inverse lookup. GPU/autograd callers receive additive mass.
struct Output {
    float *scale, *mass;
    const float *base;
    const int *offsets, *members;
    Sparse *sparse;
    void write(int t, float weight, const vector<double> &add, const vector<int> &touched) const {
        int64_t start = int64_t(t) * V;
        if (!base) {
            scale[t] = weight;
            auto &row = (*sparse)[t];
            row.reserve(touched.size());
            for (int i : touched)
                row.emplace_back(int(start) + i, float(add[i]));
            return;
        }
        auto out = mass + start;
#pragma omp simd
        for (int i = 0; i < V; ++i)
            out[i] = base[start + i] * weight;
        for (int i : touched) {
            if (!offsets) {
                out[i] += float(add[i]);
                continue;
            }
            int begin = offsets[i], end = offsets[i + 1];
            double sum = 0;
            for (int j = begin; j < end; ++j)
                sum += base[start + members[j]];
            for (int j = begin; j < end; ++j) {
                int id = members[j];
                out[id] += float(add[i] * (sum > 0 ? base[start + id] / sum : 1.0 / (end - begin)));
            }
        }
    }
};

extern "C" int predict(const Matrix *views, int count, int k, const uint16_t *ids, int batch,
                        int width, int order, int min_order, double discount, double theta, const Output *output) {
    vector<Histogram> cache(V);
    int written = 0;
    const int chunk = 64;
    int chunks = (width + chunk - 1) / chunk;
    int workers = min(32, batch * chunks);
#pragma omp parallel for schedule(dynamic) num_threads(workers) if (workers > 1) reduction(+ : written)
    for (int job = 0; job < batch * chunks; ++job) {
        Search query{views, count, k, {}, 0};
        vector<Run> contexts, next;
        vector<double> add(V);
        vector<int> touched;
        int row = job / chunks * width, start = row + job % chunks * chunk;
        for (int t = max(row, start - order + 1); t < min(start + chunk, row + width); ++t) {
            int token = ids[t];
            next.clear();
            if (token >= 2) {
                Run first{};
                first.size = query.extend(first.ranges, token, true);
                first.last = 1;
                if (first.size)
                    next.push_back(first);
                // Nested suffixes with equal counts match exactly the same positions.
                for (auto &run : contexts) {
                    if (next.empty() || next.back().last == order)
                        break;
                    run.size = query.extend(run.ranges, token, false);
                    if (!run.size)
                        break;
                    run.last = min(order, run.last + 1);
                    if (next.back().size == run.size)
                        next.back().last = run.last;
                    else
                        next.push_back(run);
                }
            }
            contexts.swap(next);
            if (t < start)
                continue;
            double backoff = 1;
            for (int j = int(contexts.size()) - 1; j >= 0; --j) {
                auto &run = contexts[j];
                if (run.last < min_order)
                    break;
                int previous = j ? contexts[j - 1].last : 0;
                int repeats = run.last - std::max(previous, min_order - 1);
                auto &hist = cache[token];
                if (!j && k <= 64) {
                    call_once(hist.ready, [&]() {
                        query.frequencies(run.ranges, run.size);
                        hist.hits = query.hits;
                        hist.total = query.total;
                    });
                } else
                    query.frequencies(run.ranges, run.size);
                auto &hits = (!j && k <= 64) ? hist.hits : query.hits;
                int total = (!j && k <= 64) ? hist.total : query.total;
                if (!total)
                    continue;
                double denominator = total + theta, assigned = 0;
                for (auto hit : hits)
                    assigned += hit.first - discount;
                double multiplier = 0;
                for (int r = 0; r < repeats; ++r) {
                    multiplier += backoff / denominator;
                    backoff *= 1 - assigned / denominator;
                }
                if (!multiplier)
                    break;
                for (auto [freq, neg] : hits) {
                    double increment = multiplier * (freq - discount);
                    if (!increment)
                        continue;
                    if (!add[-neg])
                        touched.push_back(-neg);
                    add[-neg] += increment;
                }
            }
            output->write(t, float(backoff), add, touched);
            if (output->sparse)
                written += int(touched.size());
            for (int i : touched)
                add[i] = 0;
            touched.clear();
        }
    }
    return written;
}
