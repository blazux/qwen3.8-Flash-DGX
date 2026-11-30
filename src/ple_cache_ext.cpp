// Compact 4-way set-associative row cache + parallel mmap gather for Qwen3.8-Flash-Next PLE.
//
// Why: Each PLE row is 160 bytes at a uniformly hashed address across a 48.8 GiB table.
// The Linux page cache stores 4,096-byte pages -> 25.6x RAM amplification. A 1.4 GiB
// compact row cache holds 8.39M rows (equivalent to ~34 GiB of OS page cache), turning
// 2.6 ms decode page-fault stalls into ~10-20 us L1/DRAM cache hits with zero GIL overhead.
//
// Build:
//   g++ -O3 -std=c++17 -shared -fPIC -pthread src/ple_cache_ext.cpp -o _ple_cache.so

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr int kWays = 4;
constexpr uint64_t kFibHashMul = 11400714819323198485ULL;

struct ShardDesc {
    const uint8_t* base;
    int64_t rows;
};

struct MissItem {
    int64_t id;
    int32_t out_idx;
    int32_t shard_idx;
    int64_t local_row;
};

// Lightweight reusable thread pool (zero allocation per gather call).
class WorkerPool {
public:
    explicit WorkerPool(int num_threads) : stop_(false), generation_(0), active_(0) {
        int n = std::max(1, num_threads);
        threads_.reserve(n);
        for (int i = 0; i < n; ++i) {
            threads_.emplace_back([this, i]() { this->loop(i); });
        }
    }

    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++generation_;
        }
        cv_work_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

    int num_threads() const { return static_cast<int>(threads_.size()); }

    template <typename Fn>
    void parallel_for(int count, Fn&& fn) {
        if (count <= 1 || threads_.size() <= 1) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        int nworkers = std::min(count, static_cast<int>(threads_.size()));
        task_fn_ = [&](int tid) {
            for (int i = tid; i < count; i += nworkers) {
                fn(i);
            }
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_workers_ = nworkers;
            active_ = nworkers;
            ++generation_;
        }
        cv_work_.notify_all();

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return active_ == 0; });
        task_fn_ = nullptr;
    }

private:
    void loop(int tid) {
        uint64_t seen_gen = 0;
        while (true) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
            if (stop_) return;
            seen_gen = generation_;
            bool run = (tid < active_workers_);
            lk.unlock();

            if (run) {
                task_fn_(tid);
                lk.lock();
                if (--active_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_;
    uint64_t generation_;
    int active_workers_ = 0;
    int active_;
    std::function<void(int)> task_fn_;
};

class PleRowCache {
public:
    PleRowCache(
        const uint8_t* const* shard_ptrs,
        const int64_t* shard_rows,
        int num_shards,
        int64_t shard_size,
        int64_t rows_total,
        int row_bytes,
        int64_t cache_bytes,
        int num_workers
    )
        : shard_size_(shard_size),
          rows_total_(rows_total),
          row_bytes_(row_bytes),
          pool_(num_workers) {
        shards_.resize(num_shards);
        for (int i = 0; i < num_shards; ++i) {
            shards_[i] = ShardDesc{shard_ptrs[i], shard_rows[i]};
        }

        // Size set count to largest power-of-two whose total bytes <= cache_bytes.
        // Each set has 4 ways: 4 * (8 key bytes + row_bytes) + 1 byte meta.
        int64_t bytes_per_set = kWays * (static_cast<int64_t>(sizeof(int64_t)) + row_bytes_) + 1;
        uint64_t max_sets = (cache_bytes > 0) ? static_cast<uint64_t>(cache_bytes / bytes_per_set) : 0;
        uint64_t num_sets = 0;
        if (max_sets >= 16) {
            num_sets = 1;
            while ((num_sets << 1) <= max_sets) num_sets <<= 1;
        }
        num_sets_ = num_sets;
        shift_ = 64;
        if (num_sets_ > 0) {
            uint64_t tmp = num_sets_;
            int bits = 0;
            while (tmp > 1) {
                tmp >>= 1;
                ++bits;
            }
            shift_ = 64 - bits;
            keys_.assign(num_sets_ * kWays, -1);
            values_.resize(num_sets_ * kWays * static_cast<uint64_t>(row_bytes_));
            meta_.assign(num_sets_, 0);
        }
    }

    int64_t capacity_rows() const {
        return static_cast<int64_t>(num_sets_ * kWays);
    }

    int64_t capacity_bytes() const {
        return static_cast<int64_t>(
            keys_.size() * sizeof(int64_t) + values_.size() + meta_.size()
        );
    }

    // Gather `count` row IDs directly into `out` (shape [count, row_bytes]).
    // Returns 0 on success, -1 on out-of-range id.
    int gather_direct(
        const int64_t* ids,
        int count,
        uint8_t* out,
        int64_t* out_hits,
        int64_t* out_misses
    ) {
        if (count <= 0) {
            if (out_hits) *out_hits = 0;
            if (out_misses) *out_misses = 0;
            return 0;
        }

        // Fast bounds check + cache probe.
        std::vector<MissItem> misses;
        misses.reserve(std::min(count, 4096));
        int64_t hits = 0;
        const size_t rb = static_cast<size_t>(row_bytes_);

        if (num_sets_ > 0) {
            for (int i = 0; i < count; ++i) {
                int64_t id = ids[i];
                if (id < 0 || id >= rows_total_) return -1;
                uint64_t s = hash_set(id);
                const int64_t* skeys = keys_.data() + s * kWays;
                int found = -1;
                if (skeys[0] == id) found = 0;
                else if (skeys[1] == id) found = 1;
                else if (skeys[2] == id) found = 2;
                else if (skeys[3] == id) found = 3;

                if (found >= 0) {
                    const uint8_t* src = values_.data() + (s * kWays + found) * rb;
                    std::memcpy(out + static_cast<size_t>(i) * rb, src, rb);
                    meta_[s] |= static_cast<uint8_t>(1U << (found + 4));  // mark referenced
                    ++hits;
                } else {
                    int32_t si = static_cast<int32_t>(id / shard_size_);
                    int64_t lr = id - static_cast<int64_t>(si) * shard_size_;
                    if (si < 0 || si >= static_cast<int32_t>(shards_.size()) ||
                        shards_[si].base == nullptr || lr >= shards_[si].rows) {
                        return -1;
                    }
                    misses.push_back(MissItem{id, i, si, lr});
                }
            }
        } else {
            for (int i = 0; i < count; ++i) {
                int64_t id = ids[i];
                if (id < 0 || id >= rows_total_) return -1;
                int32_t si = static_cast<int32_t>(id / shard_size_);
                int64_t lr = id - static_cast<int64_t>(si) * shard_size_;
                if (si < 0 || si >= static_cast<int32_t>(shards_.size()) ||
                    shards_[si].base == nullptr || lr >= shards_[si].rows) {
                    return -1;
                }
                misses.push_back(MissItem{id, i, si, lr});
            }
        }

        const int nmiss = static_cast<int>(misses.size());
        if (nmiss > 0) {
            if (nmiss > 1) {
                std::sort(misses.begin(), misses.end(), [](const MissItem& a, const MissItem& b) {
                    if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
                    return a.local_row < b.local_row;
                });
            }

            // Fetch misses from mmap in parallel (page faults overlap across threads)
            // directly into `out`, then populate the compact cache.
            if (nmiss <= 4) {
                for (int m = 0; m < nmiss; ++m) {
                    const MissItem& it = misses[m];
                    const uint8_t* src = shards_[it.shard_idx].base + static_cast<size_t>(it.local_row) * rb;
                    uint8_t* dst = out + static_cast<size_t>(it.out_idx) * rb;
                    std::memcpy(dst, src, rb);
                }
            } else {
                // Partition contiguous runs across threads for NVMe I/O parallelism.
                int chunks = std::min(nmiss, pool_.num_threads());
                int per_chunk = (nmiss + chunks - 1) / chunks;
                pool_.parallel_for(chunks, [&](int ci) {
                    int beg = ci * per_chunk;
                    int end = std::min(nmiss, beg + per_chunk);
                    for (int m = beg; m < end; ++m) {
                        const MissItem& it = misses[m];
                        const uint8_t* src = shards_[it.shard_idx].base + static_cast<size_t>(it.local_row) * rb;
                        uint8_t* dst = out + static_cast<size_t>(it.out_idx) * rb;
                        std::memcpy(dst, src, rb);
                    }
                });
            }

            // Insert fetched rows into the compact 4-way cache.
            // Skip flooding the cache on giant single-shot cold prefills only if desired?
            // Actually 4-way clock eviction naturally protects referenced hot entries!
            if (num_sets_ > 0) {
                int64_t prev_id = -1;
                for (int m = 0; m < nmiss; ++m) {
                    const MissItem& it = misses[m];
                    if (it.id == prev_id) continue;  // avoid duplicate insert
                    prev_id = it.id;
                    const uint8_t* row_ptr = out + static_cast<size_t>(it.out_idx) * rb;
                    insert_row(it.id, row_ptr, rb);
                }
            }
        }

        if (out_hits) *out_hits = hits;
        if (out_misses) *out_misses = nmiss;
        return 0;
    }

private:
    static constexpr size_t kNumLockStripes = 1024;

    inline uint64_t hash_set(int64_t id) const {
        return (static_cast<uint64_t>(id) * kFibHashMul) >> shift_;
    }

    // 4-way CLOCK eviction: low 2 bits = hand pointer, high 4 bits = reference bits.
    inline void insert_row(int64_t id, const uint8_t* row_ptr, size_t rb) {
        uint64_t s = hash_set(id);
        int64_t* skeys = keys_.data() + s * kWays;
        // Check if already present or empty slot available.
        int victim = -1;
        for (int w = 0; w < kWays; ++w) {
            if (skeys[w] == id) {
                meta_[s] |= static_cast<uint8_t>(1U << (w + 4));
                return;
            }
            if (skeys[w] < 0 && victim < 0) {
                victim = w;
            }
        }
        uint8_t m = meta_[s];
        if (victim < 0) {
            int hand = m & 0x3;
            uint8_t refs = (m >> 4) & 0xF;
            for (int step = 0; step < kWays * 2; ++step) {
                if ((refs & (1U << hand)) == 0) {
                    victim = hand;
                    hand = (hand + 1) & 3;
                    break;
                }
                refs &= static_cast<uint8_t>(~(1U << hand));
                hand = (hand + 1) & 3;
            }
            if (victim < 0) victim = 0;
            m = static_cast<uint8_t>((refs << 4) | (hand & 3));
        }
        skeys[victim] = id;
        std::memcpy(values_.data() + (s * kWays + victim) * rb, row_ptr, rb);
        // Newly inserted row starts with ref=0 so cold one-off prefill rows are
        // evicted before repeatedly hit hot decode rows (scan-resistant CLOCK!).
        m &= static_cast<uint8_t>(~(1U << (victim + 4)));
        meta_[s] = m;
    }

    std::vector<ShardDesc> shards_;
    int64_t shard_size_;
    int64_t rows_total_;
    int row_bytes_;
    uint64_t num_sets_ = 0;
    int shift_ = 64;
    std::vector<int64_t> keys_;
    std::vector<uint8_t> values_;
    std::vector<uint8_t> meta_;
    WorkerPool pool_;
};

}  // namespace

extern "C" {

void* ple_cache_create(
    const uint8_t* const* shard_ptrs,
    const int64_t* shard_rows,
    int num_shards,
    int64_t shard_size,
    int64_t rows_total,
    int row_bytes,
    int64_t cache_bytes,
    int num_workers
) {
    return new PleRowCache(
        shard_ptrs, shard_rows, num_shards, shard_size, rows_total,
        row_bytes, cache_bytes, num_workers
    );
}

void ple_cache_destroy(void* handle) {
    delete static_cast<PleRowCache*>(handle);
}

int64_t ple_cache_capacity_rows(void* handle) {
    return static_cast<PleRowCache*>(handle)->capacity_rows();
}

int64_t ple_cache_capacity_bytes(void* handle) {
    return static_cast<PleRowCache*>(handle)->capacity_bytes();
}

int ple_cache_gather_direct(
    void* handle,
    const int64_t* ids,
    int count,
    uint8_t* out,
    int64_t* out_hits,
    int64_t* out_misses
) {
    return static_cast<PleRowCache*>(handle)->gather_direct(
        ids, count, out, out_hits, out_misses
    );
}

}  // extern "C"
