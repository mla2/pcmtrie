# pcmtrie

A popcount-compressed multibit trie: a dense, ordered map for unsigned integer
keys. Header-only C++20, one file (`pcmtrie.hpp`).

It uses about half the memory of `std::unordered_map`, keeps keys in order, and
looks keys up roughly 10 to 25 times faster than `std::map`. Against
`std::unordered_map` it is about level on lookups up to a million keys and
slower beyond that (see [Benchmarks](#benchmarks)).

```cpp
#include "pcmtrie.hpp"

pcmt::Map<std::uint64_t, std::uint32_t> m;

m.insert(42, 7);                 // returns {V*, inserted}
m[43] = 8;
if (auto* v = m.find(42)) { /* *v == 7 */ }   // V* or nullptr
m.erase(42);

for (const auto& [key, value] : m) { /* ascending key order */ }
for (auto it = m.lower_bound(40); it != m.end(); ++it) { /* keys >= 40 */ }
```

## API

| Call | Result |
|---|---|
| `insert(k, v)` | `{V*, bool}`; does not overwrite an existing key |
| `insert_or_assign(k, v)` | `{V*, bool}`; overwrites |
| `operator[](k)` | `V&`, value-initialised if absent |
| `find(k)` | `V*`, or `nullptr` if absent |
| `at(k)` | `V&`, throws `std::out_of_range` if absent |
| `contains(k)`, `erase(k)` | `bool` |
| `begin()`, `end()`, `lower_bound(k)` | forward iterators, ascending key order |
| `size()`, `empty()`, `clear()`, `swap()` | as usual |
| `stats()` | node count, bytes allocated, depth |

Unlike the standard containers, `find` returns a pointer to the value, not an
iterator.

## How it works

Each node covers one byte of the key, most significant byte first, so it has up
to 256 slots. A slot holds either a pointer to a child node or a key/value entry
stored inline. Only occupied slots take memory.

- **Bitmap nodes (14 to 256 slots):** a 64-byte header with two 256-bit
  bitmaps, one marking child slots and one marking entry slots. A slot's
  position in its array is the popcount of the bitmap below it: four masked
  popcounts, no branches.
- **Compact nodes (1 to 13 slots):** a 16-byte header holding the slot bytes
  themselves in sorted order, a count and a child mask. The slot is found with
  a single 16-byte compare (SSE2 or NEON, with a portable fallback).
- **Lazy expansion:** an entry stays inline in the highest node where its byte
  is unique. A child node is created only when a second key lands in the same
  slot, and is folded back when it drops to one entry.
- **Level skipping:** a node exists only at a byte position where two keys
  actually differ, so every node has at least two slots and a map of n keys has
  at most n-1 nodes. Skipped bytes are not checked on the way down; the full key
  stored in the entry settles it at the end.
- **One allocation per node:** child links grow downwards from the header and
  entries grow upwards, so a lookup needs no size fields.

```
[ child N-1 ... child 1 | child 0 | header | entry 0 | entry 1 ... ]
                                    ^ node pointer
```

The low 4 bits of every child pointer carry the byte position the child tests
and its header format.

## Benchmarks

`u64` keys, `u32` values, `-O2 -march=native`, single thread. Times are
nanoseconds per operation. Lookups probe in random order; "miss" probes keys
that are not in the map. "bytes/key" is heap growth divided by the number of
keys. Each figure is from a single run.

### x86-64: AMD Ryzen 9 9955HX, g++ 14.2, Linux

**1,000,000 keys**

| Keys | Map | insert | hit | miss | iterate | bytes/key |
|---|---|---:|---:|---:|---:|---:|
| random 64-bit | `pcmt::Map` | 86 | 22 | 13 | 7 | 23.0 |
| | `std::unordered_map` | 76 | 23 | 23 | 24 | 43.6 |
| | `std::map` | 286 | 382 | 341 | 94 | 64.0 |
| sequential 0..n | `pcmt::Map` | 36 | 16 | n/a | 4 | 16.3 |
| | `std::unordered_map` | 14 | 14 | 9 | 1 | 43.6 |
| | `std::map` | 61 | 422 | 71 | 4 | 64.0 |
| random 32-bit range | `pcmt::Map` | 83 | 22 | 13 | 7 | 22.8 |
| | `std::unordered_map` | 68 | 21 | 21 | 21 | 43.6 |
| | `std::map` | 272 | 406 | 382 | 89 | 64.0 |

**10,000,000 keys**

| Keys | Map | insert | hit | miss | iterate | bytes/key |
|---|---|---:|---:|---:|---:|---:|
| random 64-bit | `pcmt::Map` | 219 | 78 | 48 | 22 | 25.7 |
| | `std::unordered_map` | 225 | 37 | 37 | 66 | 41.7 |
| | `std::map` | 842 | 922 | 893 | 128 | 64.0 |
| sequential 0..n | `pcmt::Map` | 36 | 53 | 16 | 4 | 16.3 |
| | `std::unordered_map` | 13 | 22 | 21 | 1 | 41.7 |
| | `std::map` | 91 | 1004 | 90 | 5 | 64.0 |
| random 32-bit range | `pcmt::Map` | 216 | 78 | 48 | 22 | 25.6 |
| | `std::unordered_map` | 226 | 33 | 33 | 67 | 41.6 |
| | `std::map` | 870 | 942 | 927 | 132 | 63.9 |

### arm64: Snapdragon X (Oryon), g++ 15.2, Linux under WSL2

This machine is noisier; repeated runs vary by 10 to 20%.

**1,000,000 keys**

| Keys | Map | insert | hit | miss | iterate | bytes/key |
|---|---|---:|---:|---:|---:|---:|
| random 64-bit | `pcmt::Map` | 174 | 49 | 30 | 12 | 23.2 |
| | `std::unordered_map` | 153 | 22 | 22 | 47 | 43.6 |
| | `std::map` | 507 | 606 | 617 | 107 | 64.0 |
| sequential 0..n | `pcmt::Map` | 51 | 31 | n/a | 5 | 16.3 |
| | `std::unordered_map` | 13 | 13 | 12 | 2 | 43.6 |
| | `std::map` | 110 | 646 | 182 | 5 | 64.0 |
| random 32-bit range | `pcmt::Map` | 138 | 46 | 27 | 11 | 22.7 |
| | `std::unordered_map` | 141 | 23 | 23 | 49 | 43.6 |
| | `std::map` | 512 | 650 | 656 | 106 | 64.0 |

**10,000,000 keys**

| Keys | Map | insert | hit | miss | iterate | bytes/key |
|---|---|---:|---:|---:|---:|---:|
| random 64-bit | `pcmt::Map` | 304 | 86 | 53 | 18 | 25.8 |
| | `std::unordered_map` | 231 | 37 | 41 | 94 | 41.7 |
| | `std::map` | 1213 | 1353 | 1395 | 170 | 64.0 |
| sequential 0..n | `pcmt::Map` | 50 | 55 | 17 | 5 | 16.3 |
| | `std::unordered_map` | 13 | 19 | 20 | 1 | 41.7 |
| | `std::map` | 168 | 1433 | 198 | 5 | 64.0 |
| random 32-bit range | `pcmt::Map` | 273 | 81 | 52 | 17 | 25.6 |
| | `std::unordered_map` | 235 | 36 | 38 | 83 | 41.6 |
| | `std::map` | 1238 | 1310 | 1355 | 168 | 63.9 |

The sequential miss figure at 1M is left out: those probes all fail in the top
node and measure nothing useful.

### Reading the numbers

- **Memory:** 16 to 26 bytes per key, against 42 to 44 for
  `std::unordered_map` and 64 for `std::map`. An entry is 16 bytes here
  (8-byte key, 4-byte value, padding), so dense key sets sit at the floor.
- **Lookups against `std::unordered_map`:** level at 1M random keys on
  x86-64 and faster on misses; about 2x slower at 10M. The hash map makes
  about two dependent memory accesses per lookup at any size, while the trie
  makes one per level and is 4 to 5 levels deep at 10M random keys. That
  explanation fits the size scaling but has not been confirmed with a
  profiler.
- **Lookups against `std::map`:** 10 to 25 times faster on random probes.
- **Ordered iteration:** about 3x faster than `std::unordered_map` on random
  keys, and in key order.

## Limits

- Keys are unsigned integers up to 64 bits. Values must be trivially copyable.
- Any `insert` or `erase` invalidates pointers, references and iterators.
- Requires a 64-bit target whose `malloc` returns 16-byte aligned memory.
- The portable compare (`-DPCMT_NO_SIMD`) assumes a little-endian target.
- Compile with `-mpopcnt` or `-march=native` on x86-64; without it
  `std::popcount` falls back to a slow bit trick.
- Not thread-safe for concurrent writers.

## Building

```sh
make check          # differential tests against std::map, under ASan and UBSan
make bench
./bench             # 1,000,000 keys
./bench 10000000
```

`make check` runs the tests twice: once with the SIMD compare and once with the
portable one.

## License

BSD 3-Clause. See [LICENSE](LICENSE).
