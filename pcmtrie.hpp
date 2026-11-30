// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, Magnus Röös
//
// pcmtrie.hpp – popcount-compressed multibit trie with a map-like API.
//
//   pcmt::Map<std::uint64_t, std::uint32_t> m;
//   m.insert(42, 7);              // {V*, inserted}
//   m[43] = 8;
//   if (auto* v = m.find(42)) ... // V* or nullptr
//   m.erase(42);
//   for (const auto& [k, v] : m) ...          // ascending key order
//   for (auto it = m.lower_bound(40); it != m.end(); ++it) ...
//
// Design
//   * Stride is 8 bits: every node covers one key byte (most significant
//     first, so iteration is ordered) and has up to 256 slots. A slot holds
//     either a pointer to a child node or a key/value entry stored inline.
//   * Only occupied slots take memory. A node is one allocation: child
//     links grow downwards from the header, entries grow upwards, so a
//     lookup needs no size fields:
//
//       [ child N-1 ... child 1 | child 0 | header | entry 0 | entry 1 ... ]
//                                           ^ node pointer
//
//   * Two header formats, chosen by the number of occupied slots:
//       bitmap  (14..256 slots, 64 bytes) – two 256-bit bitmaps, nmap for
//               children and dmap for entries. A slot's index in its array
//               is the popcount of the bitmap below it (4 masked popcounts,
//               branch-free).
//       compact (1..13 slots, 16 bytes) – the slot bytes themselves, sorted,
//               plus a count and a 13-bit child mask. The slot is found
//               with one 16-byte compare.
//   * Lazy expansion: an entry stays inline in the highest node where its
//     byte is unique. A child node is only created when a second key lands
//     in the same slot, and it is folded back when it drops to one entry.
//   * Level skipping: a node exists only at a byte position where two keys
//     actually differ, so every node has at least two slots and a map of n
//     keys has at most n-1 nodes. Skipped bytes are not checked on the way
//     down; the full key stored in the entry settles it at the end.
//   * A link is a node pointer whose low 4 bits carry the byte position the
//     node tests (3 bits) and its header format (1 bit).
//
// Constraints
//   * K is an unsigned integer type, V is trivially copyable.
//   * Any insert or erase invalidates pointers, references and iterators.
//   * Compile with -mpopcnt (or -march=native), otherwise std::popcount
//     falls back to a slow bit trick.
//   * Define PCMT_NO_SIMD to use the portable compare instead of SSE2/NEON.

#pragma once

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if defined(__SSE2__) && !defined(PCMT_NO_SIMD)
#include <emmintrin.h>
#define PCMT_SSE2 1
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(PCMT_NO_SIMD)
#include <arm_neon.h>
#define PCMT_NEON 1
#endif

namespace pcmt {

struct Stats {
    std::size_t nodes = 0;          // number of trie nodes
    std::size_t compact_nodes = 0;  // of which use the compact header
    std::size_t bytes = 0;          // bytes requested from malloc
    std::size_t max_depth = 0;
};

template <std::unsigned_integral K, class V>
    requires(!std::same_as<K, bool> && std::is_trivially_copyable_v<V> &&
             alignof(V) <= alignof(std::uint64_t))
class Map {
    static_assert(sizeof(K) <= 8);
    static_assert(sizeof(void*) == 8 && alignof(std::max_align_t) >= 16,
                  "links keep 4 tag bits in the low bits of a malloc pointer");

  public:
    struct Entry {
        K key;
        V value;
    };

  private:
    static constexpr unsigned kMaxCompact = 13;

    struct BHdr {
        std::uint64_t nmap[4];
        std::uint64_t dmap[4];
    };
    struct CHdr {
        std::uint16_t cmask;  // bit i set: slot i is a child
        std::uint8_t n;       // occupied slots
        std::uint8_t keys[kMaxCompact];  // slot bytes, ascending
    };
    static_assert(sizeof(CHdr) == 16);

    using Link = std::uintptr_t;
    static constexpr std::size_t P = sizeof(Link);
    static constexpr std::size_t S = sizeof(Entry);

    // Shared header for the empty map, never written to.
    alignas(16) static inline BHdr empty_{};
    static char* sentinel() { return reinterpret_cast<char*>(&empty_); }

    Link root_ = mk(sentinel(), 0, false);
    std::size_t size_ = 0;

    // ---- links -----------------------------------------------------------

    static char* ptr(Link l) { return reinterpret_cast<char*>(l & ~Link{15}); }
    static unsigned shift_of(Link l) { return static_cast<unsigned>(l & 7) * 8; }
    static bool is_compact(Link l) { return (l & 8) != 0; }
    static Link mk(char* p, unsigned shift, bool compact) {
        return reinterpret_cast<Link>(p) | (shift >> 3) | (Link{compact} << 3);
    }

    static BHdr* B(char* p) { return reinterpret_cast<BHdr*>(p); }
    static CHdr* C(char* p) { return reinterpret_cast<CHdr*>(p); }
    static std::size_t hsize(bool compact) { return compact ? sizeof(CHdr) : sizeof(BHdr); }
    static Link& kid(char* p, unsigned i) {
        return reinterpret_cast<Link*>(p)[-1 - static_cast<std::ptrdiff_t>(i)];
    }
    static Entry* ents(char* p, bool compact) {
        return reinterpret_cast<Entry*>(p + hsize(compact));
    }

    // ---- bit helpers -----------------------------------------------------

    static unsigned byte_at(K k, unsigned shift) {
        return static_cast<unsigned>(static_cast<std::uint64_t>(k) >> shift) & 0xff;
    }
    // Shift of the most significant byte in which a and b differ (a != b).
    static unsigned diff_shift(K a, K b) {
        return static_cast<unsigned>(std::bit_width(static_cast<std::uint64_t>(a ^ b)) - 1) & ~7u;
    }
    static bool test(const std::uint64_t* m, unsigned b) { return (m[b >> 6] >> (b & 63)) & 1; }
    static void set(std::uint64_t* m, unsigned b) { m[b >> 6] |= std::uint64_t{1} << (b & 63); }
    static void clr(std::uint64_t* m, unsigned b) { m[b >> 6] &= ~(std::uint64_t{1} << (b & 63)); }

    static unsigned count(const std::uint64_t* m) {
        return std::popcount(m[0]) + std::popcount(m[1]) + std::popcount(m[2]) +
               std::popcount(m[3]);
    }

    // Number of set bits strictly below bit b. Four popcounts, no branches.
    static unsigned rank(const std::uint64_t* m, unsigned b) {
        const unsigned w = b >> 6;
        const std::uint64_t below = (std::uint64_t{1} << (b & 63)) - 1;
        return std::popcount(m[w] & below) +
               std::popcount(m[0] & -static_cast<std::uint64_t>(w > 0)) +
               std::popcount(m[1] & -static_cast<std::uint64_t>(w > 1)) +
               std::popcount(m[2] & -static_cast<std::uint64_t>(w > 2));
    }

    // First occupied slot >= from in a bitmap node, or -1.
    static int next_slot(const BHdr* h, unsigned from) {
        for (unsigned w = from >> 6; w < 4; ++w) {
            std::uint64_t x = h->nmap[w] | h->dmap[w];
            if (w == from >> 6) x &= ~std::uint64_t{0} << (from & 63);
            if (x) return static_cast<int>(w * 64 + std::countr_zero(x));
        }
        return -1;
    }

    // Non-zero if a slot of a compact node holds byte b; that slot's index
    // is countr_zero(result) >> kLaneShift.
#ifdef PCMT_NEON
    static constexpr unsigned kLaneShift = 2;
#else
    static constexpr unsigned kLaneShift = 0;
#endif
    static std::uint64_t cmatch(const CHdr* h, unsigned b) {
#if defined(PCMT_NEON)
        // NEON has no movemask. Narrowing each 16-bit pair by 4 leaves one
        // nibble per byte in a 64-bit word, which works the same way.
        const uint8x16_t v = vld1q_u8(reinterpret_cast<const std::uint8_t*>(h));
        const uint8x16_t eq = vceqq_u8(v, vdupq_n_u8(static_cast<std::uint8_t>(b)));
        const std::uint64_t nib =
            vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0);
        return (nib >> 12) & ((std::uint64_t{1} << (4 * h->n)) - 1);
#elif defined(PCMT_SSE2)
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h));
        const __m128i eq = _mm_cmpeq_epi8(v, _mm_set1_epi8(static_cast<char>(b)));
        const unsigned m = static_cast<unsigned>(_mm_movemask_epi8(eq)) >> 3;
#else
        static_assert(std::endian::native == std::endian::little);
        const auto zero_bytes = [](std::uint64_t x) {
            const std::uint64_t lo7 = 0x7f7f7f7f7f7f7f7fULL;
            const std::uint64_t t = ~(((x & lo7) + lo7) | x | lo7);  // 0x80 per zero byte
            return static_cast<unsigned>(((t >> 7) * 0x0102040810204080ULL) >> 56);
        };
        std::uint64_t w[2];
        std::memcpy(w, h, 16);
        const std::uint64_t rep = b * 0x0101010101010101ULL;
        const unsigned m = (zero_bytes(w[0] ^ rep) >> 3) | (zero_bytes(w[1] ^ rep) << 5);
#endif
#ifndef PCMT_NEON
        return m & ((1u << h->n) - 1);
#endif
    }

    // ---- node shape ------------------------------------------------------

    // Capacity is a pure function of the element count, so it never has to
    // be stored: exact up to 8, then four steps per doubling (<= 25% slack).
    static constexpr unsigned cap(unsigned c) {
        if (c <= 8) return c;
        const unsigned step = std::bit_floor(c - 1) >> 2;
        return (c + step - 1) & ~(step - 1);
    }
    static constexpr unsigned capd(unsigned nd) { return cap(nd); }
    // Even, so the header stays 16-byte aligned behind the child links.
    static constexpr unsigned capc(unsigned nc) { return (cap(nc) + 1) & ~1u; }
    static constexpr bool compact_for(unsigned slots) { return slots - 1 < kMaxCompact; }

    static void counts(char* p, bool compact, unsigned& nc, unsigned& nd) {
        if (compact) {
            nc = static_cast<unsigned>(std::popcount(C(p)->cmask));
            nd = C(p)->n - nc;
        } else {
            nc = count(B(p)->nmap);
            nd = count(B(p)->dmap);
        }
    }

    enum : unsigned { kEmpty = 0, kEntry = 1, kChild = 2 };
    struct Probe {
        unsigned kind;  // what slot b holds
        unsigned i, j;  // entries / children in slots below b
    };
    static Probe probe(char* p, bool compact, unsigned b) {
        if (compact) {
            const CHdr* h = C(p);
            const std::uint64_t m = cmatch(h, b);
            unsigned lane = 0;
            if (m) {
                lane = static_cast<unsigned>(std::countr_zero(m)) >> kLaneShift;
            } else {
                while (lane < h->n && h->keys[lane] < b) ++lane;
            }
            const unsigned j = static_cast<unsigned>(std::popcount(h->cmask & ((1u << lane) - 1)));
            return {m ? kEntry + ((h->cmask >> lane) & 1u) : kEmpty, lane - j, j};
        }
        const BHdr* h = B(p);
        return {test(h->nmap, b) ? kChild : test(h->dmap, b) ? kEntry : kEmpty, rank(h->dmap, b),
                rank(h->nmap, b)};
    }

    // ---- node storage ----------------------------------------------------

    static char* alloc(unsigned cc, unsigned cd, bool compact) {
        if ((cc | cd) == 0) return sentinel();
        void* p = std::malloc(cc * P + hsize(compact) + cd * S);
        if (!p) throw std::bad_alloc();
        return static_cast<char*>(p) + cc * P;
    }
    static void dealloc(char* p, unsigned cc) {
        if (p != sentinel()) std::free(p - cc * P);
    }

    static void destroy(Link l) {
        char* p = ptr(l);
        unsigned nc, nd;
        counts(p, is_compact(l), nc, nd);
        for (unsigned i = 0; i < nc; ++i) destroy(kid(p, i));
        dealloc(p, capc(nc));
    }

    static Link clone(Link l) {
        char* p = ptr(l);
        const bool ck = is_compact(l);
        unsigned nc, nd;
        counts(p, ck, nc, nd);
        char* m = alloc(capc(nc), capd(nd), ck);
        if (m == sentinel()) return l;
        std::memcpy(m, p, hsize(ck) + nd * S);
        unsigned i = 0;
        try {
            for (; i < nc; ++i) kid(m, i) = clone(kid(p, i));
        } catch (...) {
            while (i--) destroy(kid(m, i));
            dealloc(m, capc(nc));
            throw;
        }
        return mk(m, shift_of(l), ck);
    }

    static void collect(Link l, std::size_t depth, Stats& s) {
        char* p = ptr(l);
        const bool ck = is_compact(l);
        unsigned nc, nd;
        counts(p, ck, nc, nd);
        ++s.nodes;
        s.compact_nodes += ck;
        s.bytes += capc(nc) * P + hsize(ck) + capd(nd) * S;
        if (depth > s.max_depth) s.max_depth = depth;
        for (unsigned i = 0; i < nc; ++i) collect(kid(p, i), depth + 1, s);
    }

    // ---- header updates --------------------------------------------------
    // `lane` is the number of occupied slots below byte b.

    static void hdr_add_entry(char* p, bool compact, unsigned b, unsigned lane) {
        if (!compact) return set(B(p)->dmap, b);
        CHdr* h = C(p);
        std::memmove(h->keys + lane + 1, h->keys + lane, h->n - lane);
        h->keys[lane] = static_cast<std::uint8_t>(b);
        const unsigned lo = h->cmask & ((1u << lane) - 1), hi = h->cmask >> lane;
        h->cmask = static_cast<std::uint16_t>(lo | (hi << (lane + 1)));
        ++h->n;
    }
    static void hdr_del(char* p, bool compact, unsigned b, unsigned lane) {
        if (!compact) {
            clr(B(p)->dmap, b);
            clr(B(p)->nmap, b);
            return;
        }
        CHdr* h = C(p);
        std::memmove(h->keys + lane, h->keys + lane + 1, h->n - lane - 1);
        const unsigned lo = h->cmask & ((1u << lane) - 1), hi = h->cmask >> (lane + 1);
        h->cmask = static_cast<std::uint16_t>(lo | (hi << lane));
        --h->n;
    }
    static void hdr_flip(char* p, bool compact, unsigned b, unsigned lane, bool to_child) {
        if (compact) {
            C(p)->cmask ^= static_cast<std::uint16_t>(1u << lane);
        } else if (to_child) {
            clr(B(p)->dmap, b);
            set(B(p)->nmap, b);
        } else {
            clr(B(p)->nmap, b);
            set(B(p)->dmap, b);
        }
    }
    // Write the header of `src` into `dst` in the other format.
    static void hdr_convert(char* dst, bool dst_compact, char* src) {
        if (dst_compact) {
            const BHdr* s = B(src);
            CHdr c{};
            for (int b = next_slot(s, 0); b >= 0; b = next_slot(s, static_cast<unsigned>(b) + 1)) {
                if (test(s->nmap, static_cast<unsigned>(b)))
                    c.cmask |= static_cast<std::uint16_t>(1u << c.n);
                c.keys[c.n++] = static_cast<std::uint8_t>(b);
            }
            *C(dst) = c;
        } else {
            const CHdr* s = C(src);
            BHdr h{};
            for (unsigned i = 0; i < s->n; ++i)
                set((s->cmask >> i) & 1 ? h.nmap : h.dmap, s->keys[i]);
            *B(dst) = h;
        }
    }

    // ---- node mutation ---------------------------------------------------

    struct Gap {
        Entry* e;  // where an added entry goes
        Link* c;   // where an added child goes
    };

    // The one place that changes a node's contents. Adds (+1) or removes
    // (-1) the entry and/or child in slot b:
    //   (+1, 0) new entry       (-1, +1) entry becomes child
    //   (-1, 0) entry removed   (+1, -1) child becomes entry
    // Reallocates when a capacity or the header format changes, and updates
    // *link. Keeps "capacity == cap(count)" and "format == compact_for(slots)".
    // Nothing is modified if the allocation throws.
    static Gap edit(Link* link, unsigned b, int de, int dc) {
        char* n = ptr(*link);
        const bool ck = is_compact(*link);
        unsigned nc, nd;
        counts(n, ck, nc, nd);
        const Probe pr = probe(n, ck, b);
        const unsigned i = pr.i, j = pr.j, lane = i + j;
        const unsigned nc2 = nc + static_cast<unsigned>(dc), nd2 = nd + static_cast<unsigned>(de);
        const bool ck2 = compact_for(nc2 + nd2);
        const unsigned cc = capc(nc), cc2 = capc(nc2);

        char* m = n;
        if (ck2 != ck || cc2 != cc || capd(nd2) != capd(nd)) m = alloc(cc2, capd(nd2), ck2);

        const int ds = de + dc;
        if (ds < 0) hdr_del(n, ck, b, lane);
        if (m == sentinel()) {
            dealloc(n, cc);
            *link = mk(m, 0, false);
            return {};
        }

        Link* k = reinterpret_cast<Link*>(n);
        Link* k2 = reinterpret_cast<Link*>(m);
        Entry* e = ents(n, ck);
        Entry* e2 = ents(m, ck2);
        if (m != n) {
            if (ck2 == ck) {
                std::memcpy(m, n, hsize(ck));
            } else {
                hdr_convert(m, ck2, n);
            }
            std::memcpy(k2 - j, k - j, j * P);
            std::memcpy(e2, e, i * S);
        }
        // Children with rank >= j sit at k[-nc .. -1-j].
        if (dc > 0) {
            std::memmove(k2 - nc - 1, k - nc, (nc - j) * P);
        } else if (dc < 0) {
            std::memmove(k2 - nc + 1, k - nc, (nc - 1 - j) * P);
        } else if (m != n) {
            std::memcpy(k2 - nc, k - nc, (nc - j) * P);
        }
        if (de > 0) {
            std::memmove(e2 + i + 1, e + i, (nd - i) * S);
        } else if (de < 0) {
            std::memmove(e2 + i, e + i + 1, (nd - 1 - i) * S);
        } else if (m != n) {
            std::memcpy(e2 + i, e + i, (nd - i) * S);
        }

        if (ds > 0) {
            hdr_add_entry(m, ck2, b, lane);
        } else if (ds == 0) {
            hdr_flip(m, ck2, b, lane, dc > 0);
        }
        if (m != n) {
            dealloc(n, cc);
            *link = mk(m, shift_of(*link), ck2);
        }
        return {e2 + i, k2 - 1 - static_cast<std::ptrdiff_t>(j)};
    }

    // New node at level `shift` holding two entries whose keys differ there.
    static Link make_pair(const Entry& old, const Entry& fresh, unsigned shift, V** out) {
        char* n = alloc(0, 2, true);
        const unsigned bo = byte_at(old.key, shift), bf = byte_at(fresh.key, shift);
        const unsigned pos = bf > bo;
        CHdr h{};
        h.n = 2;
        h.keys[pos] = static_cast<std::uint8_t>(bf);
        h.keys[1 - pos] = static_cast<std::uint8_t>(bo);
        *C(n) = h;
        ents(n, true)[pos] = fresh;
        ents(n, true)[1 - pos] = old;
        *out = &ents(n, true)[pos].value;
        return mk(n, shift, true);
    }

    // New node at level `shift` holding an existing subtree in slot
    // `child_byte` and one fresh entry.
    static Link make_branch(Link child, unsigned child_byte, const Entry& fresh, unsigned shift,
                            V** out) {
        char* n = alloc(capc(1), 1, true);
        const unsigned bf = byte_at(fresh.key, shift);
        const unsigned pos = child_byte > bf;  // lane of the child
        CHdr h{};
        h.n = 2;
        h.cmask = static_cast<std::uint16_t>(1u << pos);
        h.keys[pos] = static_cast<std::uint8_t>(child_byte);
        h.keys[1 - pos] = static_cast<std::uint8_t>(bf);
        *C(n) = h;
        kid(n, 0) = child;
        ents(n, true)[0] = fresh;
        *out = &ents(n, true)[0].value;
        return mk(n, shift, true);
    }

    // The entry reached by following `key` down the trie; where the key's
    // slot is empty, any entry below that node. Every key in the map that
    // shares a longer prefix with `key` shares it with this entry too.
    // Requires a non-empty map.
    Entry* closest(K key) const {
        Link l = root_;
        for (;;) {
            char* p = ptr(l);
            const Probe pr = probe(p, is_compact(l), byte_at(key, shift_of(l)));
            if (pr.kind == kChild) {
                l = kid(p, pr.j);
                continue;
            }
            if (pr.kind == kEntry) return &ents(p, is_compact(l))[pr.i];
            for (;;) {
                unsigned nc, nd;
                counts(p, is_compact(l), nc, nd);
                if (nd) return ents(p, is_compact(l));
                l = kid(p, 0);
                p = ptr(l);
            }
        }
    }

    // ---- iteration -------------------------------------------------------

    struct Frame {
        Link l;
        std::uint16_t next;    // bitmap nodes: next slot byte to look at
        std::uint16_t di, ci;  // entries / children already passed
    };

    template <bool Const>
    class Iter {
        friend class Map;
        template <bool> friend class Iter;
        Frame st_[sizeof(K)];
        unsigned depth_ = 0;
        Entry* cur_ = nullptr;

        void push(Link l, unsigned next, unsigned di, unsigned ci) {
            st_[depth_++] = Frame{l, static_cast<std::uint16_t>(next),
                                  static_cast<std::uint16_t>(di), static_cast<std::uint16_t>(ci)};
        }
        void advance() {
            while (depth_ > 0) {
                Frame& f = st_[depth_ - 1];
                char* p = ptr(f.l);
                const bool ck = is_compact(f.l);
                bool child;
                if (ck) {
                    const unsigned lane = static_cast<unsigned>(f.di) + f.ci;
                    if (lane >= C(p)->n) {
                        --depth_;
                        continue;
                    }
                    child = (C(p)->cmask >> lane) & 1;
                } else {
                    const int b = next_slot(B(p), f.next);
                    if (b < 0) {
                        --depth_;
                        continue;
                    }
                    f.next = static_cast<std::uint16_t>(b + 1);
                    child = test(B(p)->nmap, static_cast<unsigned>(b));
                }
                if (!child) {
                    cur_ = &ents(p, ck)[f.di++];
                    return;
                }
                push(kid(p, f.ci++), 0, 0, 0);
            }
            cur_ = nullptr;
        }

      public:
        using iterator_category = std::forward_iterator_tag;
        using value_type = Entry;
        using difference_type = std::ptrdiff_t;
        using pointer = const Entry*;
        using reference = const Entry&;

        Iter() = default;
        // iterator -> const_iterator. A template, so it never stands in for
        // the copy constructor.
        template <bool C2>
            requires(Const && !C2)
        Iter(const Iter<C2>& o) : depth_(o.depth_), cur_(o.cur_) {
            for (unsigned i = 0; i < depth_; ++i) st_[i] = o.st_[i];
        }

        reference operator*() const { return *cur_; }
        pointer operator->() const { return cur_; }
        const K& key() const { return cur_->key; }
        std::conditional_t<Const, const V&, V&> value() const { return cur_->value; }

        Iter& operator++() {
            advance();
            return *this;
        }
        Iter operator++(int) {
            Iter t = *this;
            advance();
            return t;
        }
        friend bool operator==(const Iter& a, const Iter& b) { return a.cur_ == b.cur_; }
    };

    template <bool Const>
    Iter<Const> make_begin() const {
        Iter<Const> it;
        it.push(root_, 0, 0, 0);
        it.advance();
        return it;
    }

    template <bool Const>
    Iter<Const> make_lower_bound(K key) const {
        Iter<Const> it;
        if (size_ == 0) return it;
        // d: byte position where `key` leaves the path of stored keys.
        const Entry* near = closest(key);
        const int d = near->key == key ? -1 : static_cast<int>(diff_shift(near->key, key));
        Link l = root_;
        for (;;) {
            char* p = ptr(l);
            const unsigned shift = shift_of(l);
            if (static_cast<int>(shift) < d) {
                // The whole subtree sits on one side of `key`.
                if (byte_at(near->key, static_cast<unsigned>(d)) >
                    byte_at(key, static_cast<unsigned>(d)))
                    it.push(l, 0, 0, 0);
                break;
            }
            const unsigned b = byte_at(key, shift);
            const Probe pr = probe(p, is_compact(l), b);
            if (pr.kind == kChild) {
                it.push(l, b + 1, pr.i, pr.j + 1);
                l = kid(p, pr.j);
                continue;
            }
            if (pr.kind == kEntry) {
                it.push(l, b + 1, pr.i + 1, pr.j);
                Entry* e = &ents(p, is_compact(l))[pr.i];
                if (e->key >= key) {
                    it.cur_ = e;
                    return it;
                }
            } else {
                it.push(l, b + 1, pr.i, pr.j);
            }
            break;
        }
        it.advance();
        return it;
    }

  public:
    using key_type = K;
    using mapped_type = V;
    using value_type = Entry;
    using size_type = std::size_t;
    using iterator = Iter<false>;
    using const_iterator = Iter<true>;

    Map() = default;
    Map(const Map& o) : root_(clone(o.root_)), size_(o.size_) {}
    Map(Map&& o) noexcept
        : root_(std::exchange(o.root_, mk(sentinel(), 0, false))),
          size_(std::exchange(o.size_, 0)) {}
    Map& operator=(Map o) noexcept {
        swap(o);
        return *this;
    }
    ~Map() { destroy(root_); }

    void swap(Map& o) noexcept {
        std::swap(root_, o.root_);
        std::swap(size_, o.size_);
    }
    friend void swap(Map& a, Map& b) noexcept { a.swap(b); }

    std::size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }

    void clear() {
        destroy(root_);
        root_ = mk(sentinel(), 0, false);
        size_ = 0;
    }

    // ---- lookup ----------------------------------------------------------

    const V* find(K key) const {
        Link l = root_;
        for (;;) {
            char* p = ptr(l);
            const unsigned b = byte_at(key, shift_of(l));
            if (is_compact(l)) {
                const CHdr* h = C(p);
                const std::uint64_t m = cmatch(h, b);
                if (!m) return nullptr;
                const unsigned lane = static_cast<unsigned>(std::countr_zero(m)) >> kLaneShift;
                const unsigned ci =
                    static_cast<unsigned>(std::popcount(h->cmask & ((1u << lane) - 1)));
                if ((h->cmask >> lane) & 1) {
                    l = kid(p, ci);
                    continue;
                }
                const Entry& e = ents(p, true)[lane - ci];
                return e.key == key ? &e.value : nullptr;
            }
            const BHdr* h = B(p);
            if (test(h->nmap, b)) {
                l = kid(p, rank(h->nmap, b));
                continue;
            }
            if (!test(h->dmap, b)) return nullptr;
            const Entry& e = ents(p, false)[rank(h->dmap, b)];
            return e.key == key ? &e.value : nullptr;
        }
    }
    V* find(K key) { return const_cast<V*>(std::as_const(*this).find(key)); }

    bool contains(K key) const { return find(key) != nullptr; }

    V& at(K key) {
        if (V* v = find(key)) return *v;
        throw std::out_of_range("pcmt::Map::at");
    }
    const V& at(K key) const {
        if (const V* v = find(key)) return *v;
        throw std::out_of_range("pcmt::Map::at");
    }

    // ---- modification ----------------------------------------------------

    // Inserts if the key is absent. Returns the value slot and whether an
    // insertion happened.
    std::pair<V*, bool> insert(K key, const V& value) {
        const Entry fresh{key, value};
        V* v;
        if (size_ == 0) {
            char* n = alloc(0, 1, true);
            CHdr h{};
            h.n = 1;
            h.keys[0] = static_cast<std::uint8_t>(byte_at(key, 0));
            *C(n) = h;
            ents(n, true)[0] = fresh;
            root_ = mk(n, 0, true);
            size_ = 1;
            return {&ents(n, true)[0].value, true};
        }
        Entry* near = closest(key);
        if (near->key == key) return {&near->value, false};
        // d: the byte position where the new key leaves the existing trie.
        const unsigned d = diff_shift(near->key, key);
        if (size_ == 1) {
            char* old = ptr(root_);
            root_ = make_pair(*near, fresh, d, &v);
            dealloc(old, 0);
            size_ = 2;
            return {v, true};
        }
        Link* link = &root_;
        for (;;) {
            char* n = ptr(*link);
            const unsigned shift = shift_of(*link);
            if (shift < d) {
                // Diverges in a skipped byte: put a new node above this one.
                *link = make_branch(*link, byte_at(near->key, d), fresh, d, &v);
                break;
            }
            const unsigned b = byte_at(key, shift);
            if (shift == d) {
                Entry* e = edit(link, b, +1, 0).e;
                *e = fresh;
                v = &e->value;
                break;
            }
            const Probe pr = probe(n, is_compact(*link), b);
            if (pr.kind == kChild) {
                link = &kid(n, pr.j);
                continue;
            }
            // Collides with the inline entry `near`: split the slot.
            const Link sub = make_pair(*near, fresh, d, &v);
            try {
                *edit(link, b, -1, +1).c = sub;
            } catch (...) {
                dealloc(ptr(sub), 0);
                throw;
            }
            break;
        }
        ++size_;
        return {v, true};
    }

    std::pair<V*, bool> insert_or_assign(K key, const V& value) {
        auto r = insert(key, value);
        if (!r.second) *r.first = value;
        return r;
    }

    V& operator[](K key) { return *insert(key, V{}).first; }

    bool erase(K key) {
        Link* parent = nullptr;
        unsigned parent_byte = 0;
        Link* link = &root_;
        for (;;) {
            char* n = ptr(*link);
            const unsigned b = byte_at(key, shift_of(*link));
            const Probe pr = probe(n, is_compact(*link), b);
            if (pr.kind == kChild) {
                parent = link;
                parent_byte = b;
                link = &kid(n, pr.j);
                continue;
            }
            if (pr.kind != kEntry || ents(n, is_compact(*link))[pr.i].key != key) return false;
            edit(link, b, -1, 0);
            --size_;
            // Restore "every node has at least two slots".
            n = ptr(*link);
            unsigned nc, nd;
            counts(n, is_compact(*link), nc, nd);
            if (nc == 0 && nd == 1 && parent) {
                const Entry e = ents(n, true)[0];
                *edit(parent, parent_byte, +1, -1).e = e;
                dealloc(n, 0);
            } else if (nc == 1 && nd == 0) {
                const Link only = kid(n, 0);
                dealloc(n, capc(1));
                *link = only;
            }
            return true;
        }
    }

    // ---- ordered iteration -----------------------------------------------

    iterator begin() { return make_begin<false>(); }
    const_iterator begin() const { return make_begin<true>(); }
    const_iterator cbegin() const { return make_begin<true>(); }
    iterator end() { return {}; }
    const_iterator end() const { return {}; }
    const_iterator cend() const { return {}; }

    // First entry with key >= `key`.
    iterator lower_bound(K key) { return make_lower_bound<false>(key); }
    const_iterator lower_bound(K key) const { return make_lower_bound<true>(key); }

    // ---- introspection ---------------------------------------------------

    Stats stats() const {
        Stats s;
        if (size_) collect(root_, 1, s);
        return s;
    }
};

}  // namespace pcmt
