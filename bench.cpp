// Benchmark: pcmt::Map against std::unordered_map and std::map.
// Usage: ./bench [entries]   (default 1000000)

#include "pcmtrie.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <malloc.h>
#include <map>
#include <random>
#include <unordered_map>
#include <vector>

using u64 = std::uint64_t;
using Clock = std::chrono::steady_clock;

static double ns_per(Clock::time_point t0, std::size_t n) {
    return std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / static_cast<double>(n);
}

static std::size_t heap_in_use() {
    const auto mi = mallinfo2();
    return mi.uordblks + mi.hblkhd;
}

struct Row {
    double insert, hit, miss, iter, bytes;
};

template <class M, class Find, class Insert>
static Row bench(const std::vector<u64>& keys, const std::vector<u64>& probe,
                 const std::vector<u64>& absent, Find find, Insert insert) {
    Row r{};
    const std::size_t n = keys.size();
    const std::size_t before = heap_in_use();
    M m;

    auto t0 = Clock::now();
    for (u64 k : keys) insert(m, k);
    r.insert = ns_per(t0, n);
    r.bytes = static_cast<double>(heap_in_use() - before) / static_cast<double>(n);

    u64 sum = 0;
    t0 = Clock::now();
    for (u64 k : probe) sum += find(m, k);
    r.hit = ns_per(t0, n);

    t0 = Clock::now();
    for (u64 k : absent) sum += find(m, k);
    r.miss = ns_per(t0, n);

    t0 = Clock::now();
    for (const auto& e : m) sum += static_cast<u64>(reinterpret_cast<const std::uint32_t*>(&e)[0]);
    r.iter = ns_per(t0, n);

    if (sum == 42) std::puts("");  // keep `sum` alive
    return r;
}

static void print(const char* name, const Row& r) {
    std::printf("  %-20s %8.1f %8.1f %8.1f %8.1f %10.1f\n", name, r.insert, r.hit, r.miss, r.iter,
                r.bytes);
}

static void scenario(const char* title, std::vector<u64> keys, std::vector<u64> absent) {
    std::mt19937_64 rng(99);
    std::vector<u64> probe = keys;
    std::shuffle(probe.begin(), probe.end(), rng);

    std::printf("\n%s, %zu entries (u64 -> u32)\n", title, keys.size());
    std::printf("  %-20s %8s %8s %8s %8s %10s\n", "", "insert", "hit", "miss", "iterate", "bytes/key");
    std::printf("  %-20s %8s %8s %8s %8s\n", "", "ns", "ns", "ns", "ns");

    using T = pcmt::Map<u64, std::uint32_t>;
    using H = std::unordered_map<u64, std::uint32_t>;
    using B = std::map<u64, std::uint32_t>;

    print("pcmt::Map", bench<T>(
                           keys, probe, absent,
                           [](const T& m, u64 k) -> u64 {
                               const auto* v = m.find(k);
                               return v ? *v : 0;
                           },
                           [](T& m, u64 k) { m.insert(k, static_cast<std::uint32_t>(k)); }));
    auto std_find = [](const auto& m, u64 k) -> u64 {
        auto it = m.find(k);
        return it == m.end() ? 0 : it->second;
    };
    auto std_insert = [](auto& m, u64 k) { m.emplace(k, static_cast<std::uint32_t>(k)); };
    print("std::unordered_map", bench<H>(keys, probe, absent, std_find, std_insert));
    print("std::map", bench<B>(keys, probe, absent, std_find, std_insert));

    T t;
    for (u64 k : keys) t.insert(k, 0);
    const auto st = t.stats();
    std::printf("  trie: %zu nodes (%.0f%% compact), depth %zu, %.1f bytes/key requested, %.1f keys/node\n",
                st.nodes, 100.0 * static_cast<double>(st.compact_nodes) / static_cast<double>(st.nodes),
                st.max_depth, static_cast<double>(st.bytes) / static_cast<double>(keys.size()),
                static_cast<double>(keys.size()) / static_cast<double>(st.nodes));
}

int main(int argc, char** argv) {
    const std::size_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1000000;
    std::mt19937_64 rng(7);

    {
        std::vector<u64> keys(n), absent(n);
        for (auto& k : keys) k = rng() | 1;      // odd keys present
        for (auto& k : absent) k = rng() & ~u64{1};  // even keys absent
        scenario("random 64-bit keys", keys, absent);
    }
    {
        std::vector<u64> keys(n), absent(n);
        for (std::size_t i = 0; i < n; ++i) keys[i] = i;
        for (auto& k : absent) k = n + rng() % n;
        scenario("sequential keys 0..n", keys, absent);
    }
    {
        std::vector<u64> keys(n), absent(n);
        for (auto& k : keys) k = (rng() & 0xffffffff) | 1;
        for (auto& k : absent) k = (rng() & 0xffffffff) & ~u64{1};
        scenario("random 32-bit range keys", keys, absent);
    }
}
