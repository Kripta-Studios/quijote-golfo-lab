#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include <omp.h>

namespace {
constexpr int V = 16384, width = 12, K = 8, buckets = 1 << 16;
using Byte = uint8_t;
using Token = uint16_t;

struct Alphabet {
    const Byte *bytes;
    const int *offsets;
    const Byte *letters;

    bool letter(unsigned cp) const {
        return cp < 0x110000 && (letters[cp / 8] >> (cp % 8) & 1);
    }
};

struct Decoder {
    unsigned cp = 0;
    int remaining = 0;

    void push(Byte b) {
        if (b < 128) {
            cp = b;
            remaining = 0;
        } else if (remaining && (b & 192) == 128) {
            cp = (cp << 6) | (b & 63);
            --remaining;
        } else if (b >= 194 && b < 245) {
            remaining = 1 + (b >= 224) + (b >= 240);
            cp = b & (63 >> remaining);
        } else {
            *this = {};
        }
    }
};

// Keep a pending codepoint in the key until its last byte resolves its class.
struct Word {
    Byte key[width] = {};
    Decoder dec;

    void advance(Token id, const Alphabet &abc) {
        if (id < 2) {
            *this = {};
            return;
        }
        for (int i = abc.offsets[id]; i < abc.offsets[id + 1]; ++i) {
            Byte b = abc.bytes[i];
            dec.push(b);
            if (!dec.remaining && !abc.letter(dec.cp)) {
                *this = {};
                if (b == ' ') key[0] = b;
            } else {
                std::memmove(key + 1, key, width - 1);
                key[0] = b;
            }
        }
    }

    bool continues(const Token *next, const Token *end, const Alphabet &abc) const {
        Decoder look = dec;
        while (next < end && *next >= 2) {
            Token id = *next++;
            for (int i = abc.offsets[id]; i < abc.offsets[id + 1]; ++i) {
                look.push(abc.bytes[i]);
                if (!look.remaining) return abc.letter(look.cp);
            }
        }
        return false;
    }
};

struct Event {
    Byte rest[width - 2];
    Token token;

    bool operator<(const Event &other) const {
        return std::memcmp(rest, other.rest, sizeof(rest)) < 0;
    }
};

template<typename Emit>
void scan(const Token *ids, int rows, int cols, const Alphabet &abc, Emit emit) {
    for (int row = 0; row < rows; ++row, ids += cols) {
        Word word;
        for (int t = 0; t + 1 < cols; ++t) {
            word.advance(ids[t], abc);
            if (word.key[1] && word.continues(ids + t + 1, ids + cols, abc)) {
                emit(word.key[0] * 256 + word.key[1], word.key + 2, ids[t + 1]);
            }
        }
    }
}

struct Node {
    int total;
    uint16_t types;
    Byte label, degree;
};
struct Choice {
    int count;
    Token id;
};
struct Layer {
    std::vector<Node> nodes;
    std::vector<Choice> choices;
};
using Tree = std::array<Layer, width - 1>;

struct Histogram {
    int count[V] = {};
    Token touched[V];

    void reduce(Tree &tree, int depth, Byte label, Event *begin, Event *end, int threshold) {
        int types = 0;
        for (Event *e = begin; e < end; ++e) {
            if (count[e->token]++ == 0) touched[types++] = e->token;
        }
        auto &layer = tree[depth];
        auto &node = layer.nodes.emplace_back(Node{
            int(end - begin), uint16_t(types), label, 0
        });
        int k = std::min(K, types);
        std::partial_sort(touched, touched + k, touched + types, [&](Token a, Token b) {
            return count[a] == count[b] ? a < b : count[a] > count[b];
        });
        for (int i = 0; i < k; ++i) {
            layer.choices.push_back({count[touched[i]], touched[i]});
        }
        for (int i = 0; i < types; ++i) count[touched[i]] = 0;
        if (depth == width - 2) return;
        while (begin < end) {
            Byte b = begin->rest[depth];
            Event *p = begin + 1;
            while (p < end && p->rest[depth] == b) ++p;
            if (b && p - begin >= threshold) {
                ++node.degree;
                reduce(tree, depth + 1, b, begin, p, threshold);
            }
            begin = p;
        }
    }
};

struct Tables {
    int *roots, *child_offsets, *choice_offsets, *totals;
    Byte *labels;
    uint16_t *types, *tokens;
    int *counts;

    int find(const Byte *key, bool exact = false) const {
        int node = roots[key[0] * 256 + key[1]];
        if (node < 0) return -1;
        for (int i = 2; i < width && key[i]; ++i) {
            int left = child_offsets[node], end = child_offsets[node + 1];
            auto p = std::lower_bound(labels + left, labels + end, key[i]);
            if (p == labels + end || *p != key[i]) return exact ? -1 : node;
            node = int(p - labels);
        }
        return node;
    }
};
} // namespace

// One 12-byte event per boundary. Two counting passes give each worker a disjoint
// slice per bucket, even if the OpenMP runtime changes its number of threads.
extern "C" Tree *morph_build(const Token *ids, int rows, int cols, const Alphabet *abc,
                             int threshold, int *sizes) {
    int workers = std::max(1, std::min(rows, omp_get_max_threads()));
    std::vector<std::array<int, buckets>> cursors(workers);
    auto visit = [&](int worker, auto emit) {
        int first = int(int64_t(rows) * worker / workers);
        int last = int(int64_t(rows) * (worker + 1) / workers);
        scan(ids + int64_t(first) * cols, last - first, cols, *abc, emit);
    };
    #pragma omp parallel for num_threads(workers)
    for (int w = 0; w < workers; ++w) {
        visit(w, [&](int b, const Byte *, Token) { ++cursors[w][b]; });
    }
    std::vector<int> starts(buckets + 1);
    int events = 0;
    for (int b = 0; b < buckets; ++b) {
        starts[b] = events;
        for (auto &cursor : cursors) {
            int n = cursor[b];
            cursor[b] = events;
            events += n;
        }
    }
    starts[buckets] = events;
    std::unique_ptr<Event[]> records(new Event[events]);
    #pragma omp parallel for num_threads(workers)
    for (int w = 0; w < workers; ++w) {
        visit(w, [&](int b, const Byte *rest, Token id) {
            auto &record = records[cursors[w][b]++];
            std::memcpy(record.rest, rest, sizeof(record.rest));
            record.token = id;
        });
    }
    auto trees = std::make_unique<Tree[]>(buckets);
    #pragma omp parallel num_threads(workers)
    {
        Histogram histogram;
        #pragma omp for schedule(dynamic, 1)
        for (int b = 0; b < buckets; ++b) {
            Event *begin = records.get() + starts[b], *end = records.get() + starts[b + 1];
            if (end - begin < threshold) continue;
            std::sort(begin, end);
            histogram.reduce(trees[b], 0, 0, begin, end, threshold);
        }
    }
    for (int b = 0; b < buckets; ++b) {
        for (const auto &layer : trees[b]) {
            sizes[0] += int(layer.nodes.size());
            sizes[1] += int(layer.choices.size());
        }
    }
    return trees.release();
}

// Breadth-first numbering makes each node's children one sorted CSR interval.
extern "C" void morph_pack(const Tree *trees, Tables *out) {
    int child = 0, i = 0, j = 0;
    for (int b = 0; b < buckets; ++b) {
        out->roots[b] = trees[b][0].nodes.empty() ? -1 : child++;
    }
    out->child_offsets[0] = child;
    out->choice_offsets[0] = 0;
    for (int depth = 0; depth < width - 1; ++depth) {
        for (int b = 0; b < buckets; ++b) {
            const auto &layer = trees[b][depth];
            for (auto node : layer.nodes) {
                out->totals[i] = node.total;
                out->types[i] = node.types;
                out->labels[i] = node.label;
                out->child_offsets[i + 1] = out->child_offsets[i] + node.degree;
                out->choice_offsets[i + 1] = out->choice_offsets[i] + std::min<int>(K, node.types);
                ++i;
            }
            for (auto choice : layer.choices) {
                out->tokens[j] = choice.id;
                out->counts[j++] = choice.count;
            }
        }
    }
}

extern "C" void morph_free(Tree *trees) { delete[] trees; }

extern "C" int morph_find(const Tables *tables, const Byte *key) {
    return tables->find(key, true);
}

extern "C" void morph_query(const Token *ids, int rows, int cols, const Alphabet *abc,
                            const Tables *tables, int *tokens, float *mass, float *scale,
                            Byte *pending, float theta) {
    #pragma omp parallel for if(rows >= 4) num_threads(std::max(1, std::min(rows, omp_get_max_threads())))
    for (int row = 0; row < rows; ++row) {
        Word state;
        for (int t = row * cols; t < (row + 1) * cols; ++t) {
            state.advance(ids[t], *abc);
            pending[t] = state.dec.remaining;
            int node = tables->find(state.key);
            if (node < 0) continue;
            float denom = float(tables->totals[node]) + tables->types[node] + theta;
            int begin = tables->choice_offsets[node], kept = 0;
            for (int i = begin; i < tables->choice_offsets[node + 1]; ++i) {
                auto p = int64_t(t) * K + (i - begin);
                tokens[p] = tables->tokens[i];
                mass[p] = tables->counts[i] / denom;
                kept += tables->counts[i];
            }
            scale[t] = (float(tables->totals[node] - kept + tables->types[node]) + theta) / denom;
        }
    }
}
