// Differential test: pcmt::Map against std::map under random operations.

#include "pcmtrie.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            std::abort();                                                \
        }                                                                \
    } while (0)

template <class K>
static void verify(const pcmt::Map<K, std::uint32_t>& m, const std::map<K, std::uint32_t>& ref) {
    CHECK(m.size() == ref.size());
    CHECK(m.empty() == ref.empty());
    auto it = m.begin();
    for (const auto& [k, v] : ref) {
        CHECK(it != m.end());
        CHECK(it->key == k);
        CHECK(it->value == v);
        ++it;
    }
    CHECK(it == m.end());
    const auto st = m.stats();
    if (ref.empty()) CHECK(st.nodes == 0);
    CHECK(st.max_depth <= sizeof(K));
    // Level skipping: every node branches, so n keys need at most n-1 nodes.
    if (ref.size() >= 2) CHECK(st.nodes <= ref.size() - 1);
}

// gen() produces keys from the distribution under test.
template <class K, class Gen>
static void run(const char* name, Gen gen, int ops, unsigned seed) {
    std::mt19937_64 rng(seed);
    pcmt::Map<K, std::uint32_t> m;
    std::map<K, std::uint32_t> ref;
    std::vector<K> seen;

    auto pick = [&]() -> K {
        // Mostly keys we have used before, so erase and find hit often.
        if (!seen.empty() && rng() % 4 != 0) return seen[rng() % seen.size()];
        K k = gen(rng);
        seen.push_back(k);
        return k;
    };

    for (int i = 0; i < ops; ++i) {
        const K k = pick();
        const std::uint32_t v = static_cast<std::uint32_t>(rng());
        switch (rng() % 8) {
        case 0:
        case 1:
        case 2: {
            auto [p, ins] = m.insert(k, v);
            auto [rit, rins] = ref.insert({k, v});
            CHECK(ins == rins);
            CHECK(*p == rit->second);
            break;
        }
        case 3: {
            m.insert_or_assign(k, v);
            ref.insert_or_assign(k, v);
            break;
        }
        case 4:
        case 5: {
            CHECK(m.erase(k) == (ref.erase(k) == 1));
            break;
        }
        case 6: {
            const std::uint32_t* p = std::as_const(m).find(k);
            auto rit = ref.find(k);
            CHECK((p != nullptr) == (rit != ref.end()));
            if (p) CHECK(*p == rit->second);
            CHECK(m.contains(k) == (p != nullptr));
            break;
        }
        case 7: {
            auto it = m.lower_bound(k);
            auto rit = ref.lower_bound(k);
            // Walk a few steps to exercise iterator state built by lower_bound.
            for (int s = 0; s < 4; ++s) {
                CHECK((it == m.end()) == (rit == ref.end()));
                if (rit == ref.end()) break;
                CHECK(it->key == rit->first && it->value == rit->second);
                ++it;
                ++rit;
            }
            break;
        }
        }
        if (i % 4096 == 0) verify(m, ref);
    }
    verify(m, ref);

    // Copy, move, mutate through operator[] and iterator.
    pcmt::Map<K, std::uint32_t> copy = m;
    verify(copy, ref);
    pcmt::Map<K, std::uint32_t> moved = std::move(copy);
    verify(moved, ref);
    CHECK(copy.empty() && copy.begin() == copy.end());
    for (auto it = moved.begin(); it != moved.end(); ++it) it.value() += 1;
    for (auto& [k, v] : ref) CHECK(moved.at(k) == v + 1);
    verify(m, ref);  // the original is untouched by edits to the copy

    // Drain completely: every node must fold away.
    for (const auto& [k, v] : ref) CHECK(m.erase(k));
    CHECK(m.empty() && m.stats().nodes == 0 && m.begin() == m.end());
    m[K{1}] = 5;
    CHECK(m.size() == 1 && m.at(K{1}) == 5);
    m.clear();
    CHECK(m.empty());

    std::printf("ok  %-28s %zu keys at end\n", name, ref.size());
}

int main() {
    using u8 = std::uint8_t;
    using u16 = std::uint16_t;
    using u32 = std::uint32_t;
    using u64 = std::uint64_t;
    const int N = 300000;

    run<u64>("u64 random", [](auto& r) { return r(); }, N, 1);
    run<u64>("u64 small range", [](auto& r) { return r() % 5000; }, N, 2);
    run<u64>("u64 sequential", [n = u64{0}](auto&) mutable { return n++; }, N, 3);
    // Random high bytes, tiny low range: long single-child chains.
    run<u64>("u64 clustered low byte", [](auto& r) { return (r() & ~u64{0xffff}) | (r() % 3); }, N, 4);
    // Keys that differ only in the top bytes.
    run<u64>("u64 high bytes only", [](auto& r) { return r() << 48; }, N, 5);
    run<u64>("u64 extremes", [](auto& r) { return r() % 2 ? ~u64{0} - r() % 300 : r() % 300; }, N, 6);
    // Bottom nodes hover around the compact/bitmap boundary (13/14 slots).
    run<u64>("u64 boundary entries", [](auto& r) { return ((r() % 400) << 8) | (r() % 20); }, N, 11);
    // Every byte takes one of 15 values: inner nodes cross the boundary too.
    run<u64>("u64 fanout 15", [](auto& r) {
        u64 k = 0;
        for (int i = 0; i < 8; ++i) k = (k << 8) | (r() % 15 * 17);
        return k;
    }, N, 12);
    run<u32>("u32 fanout 15", [](auto& r) {
        u32 k = 0;
        for (int i = 0; i < 4; ++i) k = (k << 8) | static_cast<u32>(r() % 15 * 17);
        return k;
    }, N, 13);
    run<u32>("u32 random", [](auto& r) { return static_cast<u32>(r()); }, N, 7);
    run<u32>("u32 dense", [](auto& r) { return static_cast<u32>(r() % 100000); }, N, 8);
    run<u16>("u16 full range", [](auto& r) { return static_cast<u16>(r()); }, N, 9);
    run<u8>("u8 full range", [](auto& r) { return static_cast<u8>(r()); }, 50000, 10);

    std::puts("all tests passed");
}
