#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace e2lsh {

// The coordinate dictionary uses a 128-bit fingerprint of each double row.
// The table stores its first word; the cell stores the second for probing.
struct Hash128 {
  uint64_t h1 = 0;
  uint64_t h2 = 0;
};

inline uint64_t hash128MulXor(uint64_t a, uint64_t b) {
  const __uint128_t r = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
  return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
}

inline uint64_t hash128Load64(const uint8_t* p) {
  uint64_t v = 0;
  std::memcpy(&v, p, 8);
  return v;
}

inline Hash128 hash128(const void* data, std::size_t n, uint64_t seed) {
  static constexpr uint64_t s0 = 0xa0761d6478bd642full;
  static constexpr uint64_t s1 = 0xe7037ed1a0b428dbull;
  static constexpr uint64_t s2 = 0x8ebc6af09c88c6e3ull;
  static constexpr uint64_t s3 = 0x589965cc75374cc3ull;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t a = seed ^ s0;
  uint64_t b = seed ^ s1;
  std::size_t i = 0;
  while (i + 16 <= n) {
    const uint64_t x = hash128Load64(p + i);
    const uint64_t y = hash128Load64(p + i + 8);
    a = hash128MulXor(x ^ s1, y ^ a);
    b = hash128MulXor(y ^ s0, x ^ b);
    i += 16;
  }
  uint8_t tail[16];
  std::memset(tail, 0, sizeof(tail));
  if (i < n) std::memcpy(tail, p + i, n - i);
  a = hash128MulXor(hash128Load64(tail) ^ s2, hash128Load64(tail + 8) ^ a);
  b = hash128MulXor(hash128Load64(tail + 8) ^ s3, hash128Load64(tail) ^ b);
  a = hash128MulXor(a, b ^ static_cast<uint64_t>(n) ^ s0);
  b = hash128MulXor(b, a ^ static_cast<uint64_t>(n) ^ s1);
  return Hash128{a, b};
}

// Keep 0 for empty slots and a tombstone for deleted IDs. Including deleted
// slots in the load factor bounds probe lengths under sliding-window churn.
struct FingerMap {
  static constexpr uint32_t kEmpty = 0;
  static constexpr uint32_t kTomb = 0xFFFFFFFFu;
  struct Slot {
    uint64_t h1 = 0;
    uint32_t id = 0;
  };
  std::vector<Slot> slots;
  uint32_t mask = 0;
  uint32_t n = 0;
  uint32_t tombs = 0;

  bool overloaded() const {
    const uint64_t used = static_cast<uint64_t>(n) + tombs;
    return slots.empty() || used * 10u >= static_cast<uint64_t>(slots.size()) * 7u;
  }

  void grow() {
    // If tombstones alone triggered the rebuild, reclaim them without doubling a sparse map.
    const uint32_t scale = static_cast<uint64_t>(n) * 2 < slots.size() ? 1u : 2u;
    const uint32_t cap = slots.empty() ? 64u : static_cast<uint32_t>(slots.size()) * scale;
    std::vector<Slot> neu(cap);
    const uint32_t m = cap - 1;
    for (const Slot& s : slots) {
      if (s.id == kEmpty || s.id == kTomb) continue;
      uint32_t i = static_cast<uint32_t>(s.h1) & m;
      while (neu[i].id != kEmpty) i = (i + 1) & m;
      neu[i] = s;
    }
    slots.swap(neu);
    mask = m;
    tombs = 0;
  }

  void insert(uint64_t h1, uint32_t id) {
    if (id == kEmpty || id == kTomb) throw std::invalid_argument("FingerMap id reserved");
    for (int attempt = 0; attempt < 2; ++attempt) {
      if (overloaded()) grow();
      uint32_t i = static_cast<uint32_t>(h1) & mask;
      bool have_tomb = false;
      uint32_t tomb_at = 0;
      const uint32_t cap = static_cast<uint32_t>(slots.size());
      for (uint32_t t = 0; t < cap; ++t) {
        const uint32_t cur = slots[i].id;
        if (cur == kEmpty) {
          const uint32_t dst = have_tomb ? tomb_at : i;
          if (have_tomb) --tombs;
          slots[dst] = Slot{h1, id};
          ++n;
          return;
        }
        if (cur == kTomb && !have_tomb) {
          have_tomb = true;
          tomb_at = i;
        }
        i = (i + 1) & mask;
      }
      // No empty slot (tombstones filled the table). Rehash and retry once.
      grow();
    }
    throw std::runtime_error("FingerMap::insert: no empty slot after rehash");
  }

  template <class GetH2>
  uint32_t find(uint64_t h1, uint64_t h2, GetH2 get_h2) const {
    if (slots.empty()) return 0;
    uint32_t i = static_cast<uint32_t>(h1) & mask;
    for (uint32_t t = 0; t < static_cast<uint32_t>(slots.size()); ++t) {
      const uint32_t id = slots[i].id;
      if (id == kEmpty) return 0;
      if (id != kTomb && slots[i].h1 == h1 && get_h2(id) == h2) return id;
      i = (i + 1) & mask;
    }
    return 0;
  }

  void erase(uint64_t h1, uint32_t id) {
    if (slots.empty() || id == kEmpty) return;
    uint32_t i = static_cast<uint32_t>(h1) & mask;
    for (uint32_t t = 0; t < static_cast<uint32_t>(slots.size()); ++t) {
      const uint32_t cur = slots[i].id;
      if (cur == kEmpty) return;
      if (cur == id && slots[i].h1 == h1) {
        slots[i].id = kTomb;
        --n;
        ++tombs;
        return;
      }
      i = (i + 1) & mask;
    }
  }
};

}  // namespace e2lsh
