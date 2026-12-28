#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace ssclab_native {

static constexpr int MEMORY_DFS_THRESHOLD = 150000;
static constexpr int64_t MEM_PRESSURE_BYTES = 1600000000LL; // 1.6 GB native node/basis budget

// ---------------------------------------------------------------------------
// Persistent ref-counted BoundDelta chain (iterative release -> no stack overflow)
// ---------------------------------------------------------------------------
struct BoundDeltaNode {
    std::atomic<int> refcount;
    BoundDeltaNode* parent;
    int var_idx;
    double lb;
    double ub;

    BoundDeltaNode(BoundDeltaNode* p, int v, double l, double u) noexcept
        : refcount(1), parent(p), var_idx(v), lb(l), ub(u) {
        if (p != nullptr) {
            p->refcount.fetch_add(1, std::memory_order_relaxed);
        }
    }
};

inline void retain_delta(BoundDeltaNode* d) noexcept {
    if (d != nullptr) {
        d->refcount.fetch_add(1, std::memory_order_relaxed);
    }
}

inline void release_delta(BoundDeltaNode* d) noexcept {
    while (d != nullptr) {
        if (d->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            BoundDeltaNode* p = d->parent;
            delete d;
            d = p;
        } else {
            break;
        }
    }
}

inline void materialize_delta_bounds(
    const BoundDeltaNode* head,
    const double* root_lb,
    const double* root_ub,
    double* out_lb,
    double* out_ub,
    int n
) noexcept {
    if (n <= 0) return;
    std::memcpy(out_lb, root_lb, static_cast<size_t>(n) * sizeof(double));
    std::memcpy(out_ub, root_ub, static_cast<size_t>(n) * sizeof(double));
    const BoundDeltaNode* d = head;
    while (d != nullptr) {
        int j = d->var_idx;
        if (d->lb > out_lb[j]) out_lb[j] = d->lb;
        if (d->ub < out_ub[j]) out_ub[j] = d->ub;
        d = d->parent;
    }
}

// ---------------------------------------------------------------------------
// Ref-counted BasisSnapshot (single contiguous malloc block for cache locality & 3x fewer heap ops)
// ---------------------------------------------------------------------------
struct BasisSnap {
    std::atomic<int> refcount;
    int num_rows;
    int total_cols;
    int64_t approx_bytes;
    int* basis;
    int8_t* var_status;
    std::atomic<int64_t>* mem_counter;

    BasisSnap(int m, int tc, int64_t bytes, int* b_ptr, int8_t* st_ptr, std::atomic<int64_t>* mc) noexcept
        : refcount(1),
          num_rows(m),
          total_cols(tc),
          approx_bytes(bytes),
          basis(b_ptr),
          var_status(st_ptr),
          mem_counter(mc) {
        if (mem_counter != nullptr) {
            mem_counter->fetch_add(approx_bytes, std::memory_order_relaxed);
        }
    }

    ~BasisSnap() {
        if (mem_counter != nullptr) {
            mem_counter->fetch_sub(approx_bytes, std::memory_order_relaxed);
        }
    }

    static BasisSnap* create(
        const int* b, const signed char* st, int m, int tc, std::atomic<int64_t>* mc
    ) {
        size_t header_sz = (sizeof(BasisSnap) + 7u) & ~size_t(7u);
        size_t basis_sz = (m > 0) ? (static_cast<size_t>(m) * sizeof(int)) : 0u;
        size_t status_sz = (tc > 0) ? static_cast<size_t>(tc) : 0u;
        size_t total_sz = header_sz + basis_sz + status_sz;
        void* raw = std::malloc(total_sz);
        if (raw == nullptr) {
            throw std::bad_alloc();
        }
        uint8_t* bytes = static_cast<uint8_t*>(raw);
        int* b_ptr = (m > 0) ? reinterpret_cast<int*>(bytes + header_sz) : nullptr;
        int8_t* st_ptr = (tc > 0) ? reinterpret_cast<int8_t*>(bytes + header_sz + basis_sz) : nullptr;
        if (m > 0 && b != nullptr) {
            std::memcpy(b_ptr, b, basis_sz);
        }
        if (tc > 0 && st != nullptr) {
            std::memcpy(st_ptr, st, status_sz);
        }
        return new (raw) BasisSnap(m, tc, static_cast<int64_t>(total_sz), b_ptr, st_ptr, mc);
    }
};

inline void retain_basis(BasisSnap* s) noexcept {
    if (s != nullptr) {
        s->refcount.fetch_add(1, std::memory_order_relaxed);
    }
}

inline void release_basis(BasisSnap* s) noexcept {
    if (s != nullptr && s->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        s->~BasisSnap();
        std::free(s);
    }
}

inline BasisSnap* create_basis_snap(
    const int* b, const signed char* st, int m, int tc, std::atomic<int64_t>* mc
) {
    return BasisSnap::create(b, st, m, tc, mc);
}

// ---------------------------------------------------------------------------
// Ref-counted SearchNode
// ---------------------------------------------------------------------------
struct NativeSearchNode {
    std::atomic<int> refcount;
    int64_t id;
    BoundDeltaNode* bounds;
    BasisSnap* basis;
    double parent_bound;
    double estimate;
    int depth;
    int branch_var;
    bool branch_up;
    double branch_frac;
    bool removed;
    std::atomic<int64_t>* mem_counter;

    NativeSearchNode(
        int64_t node_id,
        BoundDeltaNode* bnd,
        BasisSnap* bas,
        double p_bnd,
        double est,
        int dep,
        int b_var,
        bool b_up,
        double b_frac,
        std::atomic<int64_t>* mc
    ) noexcept
        : refcount(1),
          id(node_id),
          bounds(bnd),
          basis(bas),
          parent_bound(p_bnd),
          estimate(est),
          depth(dep),
          branch_var(b_var),
          branch_up(b_up),
          branch_frac(b_frac),
          removed(false),
          mem_counter(mc) {
        retain_delta(bounds);
        retain_basis(basis);
        if (mem_counter != nullptr) {
            mem_counter->fetch_add(static_cast<int64_t>(sizeof(NativeSearchNode)), std::memory_order_relaxed);
        }
    }

    ~NativeSearchNode() {
        release_delta(bounds);
        release_basis(basis);
        if (mem_counter != nullptr) {
            mem_counter->fetch_sub(static_cast<int64_t>(sizeof(NativeSearchNode)), std::memory_order_relaxed);
        }
    }
};

inline void retain_node(NativeSearchNode* nd) noexcept {
    if (nd != nullptr) {
        nd->refcount.fetch_add(1, std::memory_order_relaxed);
    }
}

inline void release_node(NativeSearchNode* nd) noexcept {
    if (nd != nullptr && nd->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        delete nd;
    }
}

// Min-heap comparators for std::push_heap / std::pop_heap (returns true if a has LOWER priority than b)
struct BestBoundGreater {
    inline bool operator()(const NativeSearchNode* a, const NativeSearchNode* b) const noexcept {
        if (a->parent_bound != b->parent_bound) return a->parent_bound > b->parent_bound;
        if (a->estimate != b->estimate) return a->estimate > b->estimate;
        if (a->depth != b->depth) return a->depth < b->depth; // deeper preferred on tie
        return a->id > b->id;
    }
};

struct BestEstimateGreater {
    inline bool operator()(const NativeSearchNode* a, const NativeSearchNode* b) const noexcept {
        if (a->estimate != b->estimate) return a->estimate > b->estimate;
        if (a->parent_bound != b->parent_bound) return a->parent_bound > b->parent_bound;
        if (a->depth != b->depth) return a->depth < b->depth;
        return a->id > b->id;
    }
};

// ---------------------------------------------------------------------------
// Thread-safe NativeNodeQueue (100% C++17 nogil)
// ---------------------------------------------------------------------------
class NativeNodeQueue {
public:
    // Read-mostly atomics isolated on their own cache line to prevent false sharing across workers
    alignas(64) std::atomic<bool> stop_requested{false};
    std::atomic<bool> has_incumbent{false};
    std::atomic<double> global_cutoff{std::numeric_limits<double>::infinity()};
    std::atomic<double> incumbent_internal_obj{std::numeric_limits<double>::infinity()};
    std::atomic<int64_t> incumbent_version{0};

    // Write-heavy counters on a separate cache line
    alignas(64) std::atomic<int64_t> approx_bytes{0};
    std::atomic<int> approx_live_nodes{0};

    explicit NativeNodeQueue(
        bool just_take_feasible,
        int base_estimate_period = 5,
        bool dynamic_adaptation = false
    )
        : just_take_feasible_(just_take_feasible),
          base_estimate_period_(std::max(2, base_estimate_period)),
          dynamic_adaptation_(dynamic_adaptation) {}

    ~NativeNodeQueue() {
        clear_all_unlocked();
    }

    int64_t next_id() noexcept {
        return id_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
    }

    inline bool should_drop_basis() const noexcept {
        return approx_bytes.load(std::memory_order_relaxed) >= MEM_PRESSURE_BYTES;
    }

    inline bool is_memory_saving_mode() const noexcept {
        return approx_live_nodes.load(std::memory_order_relaxed) >= MEMORY_DFS_THRESHOLD
            || should_drop_basis();
    }

    inline bool is_stop_requested() const noexcept {
        return stop_requested.load(std::memory_order_acquire);
    }

    inline bool get_has_incumbent() const noexcept {
        return has_incumbent.load(std::memory_order_acquire);
    }

    inline double get_global_cutoff() const noexcept {
        return global_cutoff.load(std::memory_order_acquire);
    }

    inline double get_incumbent_internal_obj() const noexcept {
        return incumbent_internal_obj.load(std::memory_order_acquire);
    }

    inline int64_t get_incumbent_version() const noexcept {
        return incumbent_version.load(std::memory_order_acquire);
    }

    inline int get_live_nodes() const noexcept {
        return approx_live_nodes.load(std::memory_order_relaxed);
    }

    inline int64_t get_approx_bytes() const noexcept {
        return approx_bytes.load(std::memory_order_relaxed);
    }

    inline std::atomic<int64_t>* mem_counter_ptr() noexcept {
        return &approx_bytes;
    }

    // Transfers one reference of `node` (takes ownership; releases if pruned/stopped)
    void push_owned(NativeSearchNode* node) {
        if (node == nullptr) return;
        double cut = global_cutoff.load(std::memory_order_acquire);
        if (stop_requested.load(std::memory_order_acquire) || node->parent_bound >= cut - 1e-9) {
            release_node(node);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            double c2 = global_cutoff.load(std::memory_order_relaxed);
            if (stop_requested.load(std::memory_order_relaxed) || node->parent_bound >= c2 - 1e-9) {
                release_node(node);
                return;
            }
            // Two heaps hold 1 ref each: caller gave 1 ref, retain 1 extra
            retain_node(node);
            bb_heap_.push_back(node);
            std::push_heap(bb_heap_.begin(), bb_heap_.end(), BestBoundGreater{});
            be_heap_.push_back(node);
            std::push_heap(be_heap_.begin(), be_heap_.end(), BestEstimateGreater{});
            live_nodes_++;
            approx_live_nodes.store(live_nodes_, std::memory_order_relaxed);
        }
        cv_.notify_one();
    }

    void update_cutoff(double new_cutoff, double new_inc_obj = std::numeric_limits<double>::infinity()) {
        std::lock_guard<std::mutex> lk(mtx_);
        has_incumbent.store(true, std::memory_order_release);
        double cur_inc = incumbent_internal_obj.load(std::memory_order_relaxed);
        if (new_inc_obj < cur_inc) {
            incumbent_internal_obj.store(new_inc_obj, std::memory_order_release);
        }
        double cur = global_cutoff.load(std::memory_order_relaxed);
        if (new_cutoff < cur) {
            global_cutoff.store(new_cutoff, std::memory_order_release);
            last_incumbent_pop_ = pop_counter_;
            incumbent_version.fetch_add(1, std::memory_order_release);
        }
    }

    void request_stop() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_requested.store(true, std::memory_order_release);
        }
        cv_.notify_all();
    }

    void clear_on_abort() {
        std::vector<NativeSearchNode*> deferred;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_requested.store(true, std::memory_order_release);
            collect_clear_unlocked(deferred);
            bb_heap_.shrink_to_fit();
            be_heap_.shrink_to_fit();
        }
        cv_.notify_all();
        for (NativeSearchNode* n : deferred) release_node(n);
    }

    void mark_worker_finished() {
        bool notify = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (active_workers_ > 0) active_workers_--;
            if (live_nodes_ == 0 && active_workers_ == 0) {
                notify = true;
            }
        }
        if (notify) cv_.notify_all();
    }

    // Returns owned reference (caller must call release_node when done) or nullptr when finished
    NativeSearchNode* pop_or_wait() {
        std::vector<NativeSearchNode*> deferred;
        NativeSearchNode* result = nullptr;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            while (!stop_requested.load(std::memory_order_relaxed)) {
                NativeSearchNode* node = poll_valid_locked(deferred);
                if (node != nullptr) {
                    active_workers_++;
                    result = node;
                    break;
                }
                if (active_workers_ == 0) {
                    cv_.notify_all();
                    break;
                }
                cv_.wait(lk);
            }
        }
        for (NativeSearchNode* n : deferred) release_node(n);
        return result;
    }

private:
    std::mutex mtx_;
    std::condition_variable cv_;
    std::vector<NativeSearchNode*> bb_heap_;
    std::vector<NativeSearchNode*> be_heap_;
    std::atomic<int64_t> id_seq_{0};
    int live_nodes_{0};
    int active_workers_{0};
    int64_t pop_counter_{0};
    int64_t last_incumbent_pop_{0};
    bool just_take_feasible_{false};
    int base_estimate_period_{5};
    bool dynamic_adaptation_{false};

    void clear_all_unlocked() {
        for (NativeSearchNode* n : bb_heap_) release_node(n);
        for (NativeSearchNode* n : be_heap_) release_node(n);
        bb_heap_.clear();
        be_heap_.clear();
        live_nodes_ = 0;
        approx_live_nodes.store(0, std::memory_order_relaxed);
    }

    void collect_clear_unlocked(std::vector<NativeSearchNode*>& deferred) {
        deferred.reserve(deferred.size() + bb_heap_.size() + be_heap_.size());
        deferred.insert(deferred.end(), bb_heap_.begin(), bb_heap_.end());
        deferred.insert(deferred.end(), be_heap_.begin(), be_heap_.end());
        bb_heap_.clear();
        be_heap_.clear();
        live_nodes_ = 0;
        approx_live_nodes.store(0, std::memory_order_relaxed);
    }

    template <typename Cmp>
    void sweep_heap_locked(std::vector<NativeSearchNode*>& h, Cmp cmp, std::vector<NativeSearchNode*>& deferred) {
        size_t w = 0;
        for (size_t i = 0; i < h.size(); ++i) {
            if (h[i]->removed) {
                deferred.push_back(h[i]);
            } else {
                h[w++] = h[i];
            }
        }
        h.resize(w);
        std::make_heap(h.begin(), h.end(), cmp);
    }

    double peek_best_open_bound_locked() {
        while (!bb_heap_.empty()) {
            NativeSearchNode* top = bb_heap_.front();
            if (top->removed) {
                std::pop_heap(bb_heap_.begin(), bb_heap_.end(), BestBoundGreater{});
                release_node(bb_heap_.back());
                bb_heap_.pop_back();
                continue;
            }
            return top->parent_bound;
        }
        return std::numeric_limits<double>::infinity();
    }

    NativeSearchNode* poll_valid_locked(std::vector<NativeSearchNode*>& deferred) {
        bool has_inc = has_incumbent.load(std::memory_order_relaxed);
        double cutoff = global_cutoff.load(std::memory_order_relaxed);
        bool use_est = false;
        if (!dynamic_adaptation_) {
            use_est = (!has_inc)
                   || just_take_feasible_
                   || ((pop_counter_ % base_estimate_period_) == 0);
        } else if (just_take_feasible_) {
            use_est = true;
        } else if (!has_inc) {
            // 90% Best-Estimate + 10% Best-Bound even without incumbent to avoid stalling on infeasible models
            use_est = (pop_counter_ % 10) != 0;
        } else {
            double best_bound = peek_best_open_bound_locked();
            double rel_gap = (std::isfinite(best_bound) && std::isfinite(cutoff))
                ? std::max(0.0, (cutoff - best_bound) / (1.0 + std::fabs(cutoff)))
                : 1.0;
            int64_t pops_since_inc = pop_counter_ - last_incumbent_pop_;
            int period = base_estimate_period_;
            if (rel_gap < 0.02) {
                period = std::min(16, std::max(2, base_estimate_period_ * 2));
            } else if ((rel_gap > 0.15 && pops_since_inc > 400) || pops_since_inc > 1000) {
                period = std::max(2, std::min(base_estimate_period_, std::max(3, (base_estimate_period_ * 2) / 3)));
            }
            use_est = (pop_counter_ % period) == 0;
        }

        if (use_est) {
            while (!be_heap_.empty()) {
                std::pop_heap(be_heap_.begin(), be_heap_.end(), BestEstimateGreater{});
                NativeSearchNode* nd = be_heap_.back();
                be_heap_.pop_back();
                if (nd->removed) {
                    deferred.push_back(nd);
                    continue;
                }
                nd->removed = true;
                live_nodes_--;
                approx_live_nodes.store(live_nodes_, std::memory_order_relaxed);
                if (nd->parent_bound >= cutoff - 1e-9) {
                    deferred.push_back(nd);
                    continue;
                }
                pop_counter_++;
                while (!bb_heap_.empty() && bb_heap_.front()->removed) {
                    std::pop_heap(bb_heap_.begin(), bb_heap_.end(), BestBoundGreater{});
                    deferred.push_back(bb_heap_.back());
                    bb_heap_.pop_back();
                }
                size_t thresh = static_cast<size_t>(2 * std::max(1024, live_nodes_));
                if (bb_heap_.size() > thresh) sweep_heap_locked(bb_heap_, BestBoundGreater{}, deferred);
                if (be_heap_.size() > thresh) sweep_heap_locked(be_heap_, BestEstimateGreater{}, deferred);
                return nd; // transfers heap ref to caller
            }
        } else {
            while (!bb_heap_.empty()) {
                std::pop_heap(bb_heap_.begin(), bb_heap_.end(), BestBoundGreater{});
                NativeSearchNode* nd = bb_heap_.back();
                bb_heap_.pop_back();
                if (nd->removed) {
                    deferred.push_back(nd);
                    continue;
                }
                nd->removed = true;
                live_nodes_--;
                approx_live_nodes.store(live_nodes_, std::memory_order_relaxed);
                if (nd->parent_bound >= cutoff - 1e-9) {
                    deferred.push_back(nd);
                    // bb_heap_ is ascending in parent_bound: all remaining open nodes are also cut off
                    collect_clear_unlocked(deferred);
                    return nullptr;
                }
                pop_counter_++;
                while (!be_heap_.empty() && be_heap_.front()->removed) {
                    std::pop_heap(be_heap_.begin(), be_heap_.end(), BestEstimateGreater{});
                    deferred.push_back(be_heap_.back());
                    be_heap_.pop_back();
                }
                size_t thresh = static_cast<size_t>(2 * std::max(1024, live_nodes_));
                if (be_heap_.size() > thresh) sweep_heap_locked(be_heap_, BestEstimateGreater{}, deferred);
                if (bb_heap_.size() > thresh) sweep_heap_locked(bb_heap_, BestBoundGreater{}, deferred);
                return nd;
            }
        }

        collect_clear_unlocked(deferred);
        return nullptr;
    }
};

// ---------------------------------------------------------------------------
// Thread-safe NativePseudoCostTable (100% C++17 nogil, batched updates + SB attempt cap)
// ---------------------------------------------------------------------------
struct PcUpdate {
    int var_idx;
    bool is_up;
    double unit;
};

class NativePseudoCostTable {
public:
    int num_vars;
    std::unique_ptr<std::atomic<double>[]> down_sum;
    std::unique_ptr<std::atomic<double>[]> up_sum;
    std::unique_ptr<std::atomic<int>[]> down_count;
    std::unique_ptr<std::atomic<int>[]> up_count;
    std::unique_ptr<std::atomic<int>[]> sb_probes;
    std::atomic<double> global_down_sum{0.0};
    std::atomic<double> global_up_sum{0.0};
    std::atomic<int> global_down_count{0};
    std::atomic<int> global_up_count{0};
    mutable std::mutex mtx;

    explicit NativePseudoCostTable(int n)
        : num_vars(std::max(0, n)),
          down_sum(num_vars > 0 ? new std::atomic<double>[static_cast<size_t>(num_vars)] : nullptr),
          up_sum(num_vars > 0 ? new std::atomic<double>[static_cast<size_t>(num_vars)] : nullptr),
          down_count(num_vars > 0 ? new std::atomic<int>[static_cast<size_t>(num_vars)] : nullptr),
          up_count(num_vars > 0 ? new std::atomic<int>[static_cast<size_t>(num_vars)] : nullptr),
          sb_probes(num_vars > 0 ? new std::atomic<int>[static_cast<size_t>(num_vars)] : nullptr) {
        for (int j = 0; j < num_vars; ++j) {
            down_sum[j].store(0.0, std::memory_order_relaxed);
            up_sum[j].store(0.0, std::memory_order_relaxed);
            down_count[j].store(0, std::memory_order_relaxed);
            up_count[j].store(0, std::memory_order_relaxed);
            sb_probes[j].store(0, std::memory_order_relaxed);
        }
    }

    void init_from(
        const double* ds, const double* us,
        const int* dc, const int* uc,
        double gds, double gus, int gdc, int guc
    ) {
        std::lock_guard<std::mutex> lk(mtx);
        for (int j = 0; j < num_vars; ++j) {
            down_sum[j].store(ds[j], std::memory_order_relaxed);
            up_sum[j].store(us[j], std::memory_order_relaxed);
            down_count[j].store(dc[j], std::memory_order_release);
            up_count[j].store(uc[j], std::memory_order_release);
            sb_probes[j].store(0, std::memory_order_relaxed);
        }
        global_down_sum.store(gds, std::memory_order_relaxed);
        global_up_sum.store(gus, std::memory_order_relaxed);
        global_down_count.store(gdc, std::memory_order_release);
        global_up_count.store(guc, std::memory_order_release);
    }

    inline bool is_var_reliable_fast(int var_idx, int rel_thresh) const noexcept {
        if (var_idx < 0 || var_idx >= num_vars) return true;
        return (down_count[var_idx].load(std::memory_order_relaxed) >= rel_thresh
                && up_count[var_idx].load(std::memory_order_relaxed) >= rel_thresh)
            || (sb_probes[var_idx].load(std::memory_order_relaxed) >= 2 * rel_thresh);
    }

    void record_sb_attempt(int var_idx) noexcept {
        if (var_idx < 0 || var_idx >= num_vars) return;
        std::lock_guard<std::mutex> lk(mtx);
        int cur = sb_probes[var_idx].load(std::memory_order_relaxed);
        sb_probes[var_idx].store(cur + 1, std::memory_order_relaxed);
    }

    void record(int var_idx, bool is_up, double frac, double degradation) noexcept {
        if (var_idx < 0 || var_idx >= num_vars || frac <= 1e-6) return;
        double deg = (degradation > 0.0) ? degradation : 0.0;
        double unit = deg / frac;
        std::lock_guard<std::mutex> lk(mtx);
        if (is_up) {
            up_sum[var_idx].store(up_sum[var_idx].load(std::memory_order_relaxed) + unit, std::memory_order_relaxed);
            up_count[var_idx].store(up_count[var_idx].load(std::memory_order_relaxed) + 1, std::memory_order_release);
            global_up_sum.store(global_up_sum.load(std::memory_order_relaxed) + unit, std::memory_order_relaxed);
            global_up_count.store(global_up_count.load(std::memory_order_relaxed) + 1, std::memory_order_release);
        } else {
            down_sum[var_idx].store(down_sum[var_idx].load(std::memory_order_relaxed) + unit, std::memory_order_relaxed);
            down_count[var_idx].store(down_count[var_idx].load(std::memory_order_relaxed) + 1, std::memory_order_release);
            global_down_sum.store(global_down_sum.load(std::memory_order_relaxed) + unit, std::memory_order_relaxed);
            global_down_count.store(global_down_count.load(std::memory_order_relaxed) + 1, std::memory_order_release);
        }
    }

    void record_batch(const PcUpdate* items, int count) noexcept {
        if (count <= 0) return;
        std::lock_guard<std::mutex> lk(mtx);
        double gds = global_down_sum.load(std::memory_order_relaxed);
        double gus = global_up_sum.load(std::memory_order_relaxed);
        int gdc = global_down_count.load(std::memory_order_relaxed);
        int guc = global_up_count.load(std::memory_order_relaxed);
        for (int i = 0; i < count; ++i) {
            int j = items[i].var_idx;
            if (j < 0 || j >= num_vars) continue;
            double unit = items[i].unit;
            if (items[i].is_up) {
                up_sum[j].store(up_sum[j].load(std::memory_order_relaxed) + unit, std::memory_order_relaxed);
                up_count[j].store(up_count[j].load(std::memory_order_relaxed) + 1, std::memory_order_release);
                gus += unit;
                guc += 1;
            } else {
                down_sum[j].store(down_sum[j].load(std::memory_order_relaxed) + unit, std::memory_order_relaxed);
                down_count[j].store(down_count[j].load(std::memory_order_relaxed) + 1, std::memory_order_release);
                gds += unit;
                gdc += 1;
            }
        }
        global_down_sum.store(gds, std::memory_order_relaxed);
        global_up_sum.store(gus, std::memory_order_relaxed);
        global_down_count.store(gdc, std::memory_order_release);
        global_up_count.store(guc, std::memory_order_release);
    }

    // Zero-alloc single-pass candidate scan (race-free atomic acquire/release snapshot)
    int select_candidates(
        const double* x_lp,
        const double* node_lb,
        const double* node_ub,
        const signed char* var_type,
        const double* obj,
        int rel_thresh,
        double int_tol,
        bool allow_sb,
        int* best_var_out,
        double* best_ddeg_out,
        double* best_udeg_out,
        bool* need_sb_out,
        int* frac_vars_buf,
        double* score_by_var,
        double* ddeg_by_var,
        double* udeg_by_var,
        uint8_t* rel_by_var
    ) const noexcept {
        int gdc = global_down_count.load(std::memory_order_acquire);
        int guc = global_up_count.load(std::memory_order_acquire);
        double g_d_avg = (gdc > 0) ? (global_down_sum.load(std::memory_order_relaxed) / gdc) : -1.0;
        double g_u_avg = (guc > 0) ? (global_up_sum.load(std::memory_order_relaxed) / guc) : -1.0;
        const int sb_cap = 2 * rel_thresh;

        int count = 0;
        int best_var = -1;
        double best_score = -1.0;
        double best_d = 0.0;
        double best_u = 0.0;
        bool any_unrel = false;

        for (int j = 0; j < num_vars; ++j) {
            if (var_type[j] == 0) continue; // VAR_CONTINUOUS
            double lo = node_lb[j];
            double hi = node_ub[j];
            if (hi - lo <= int_tol) continue;
            double v = x_lp[j];
            if (!std::isinf(lo) && v < lo) v = lo;
            if (!std::isinf(hi) && v > hi) v = hi;
            double frac = v - std::floor(v);
            if (frac > int_tol && frac < 1.0 - int_tol) {
                double frac_up = 1.0 - frac;
                double abs_cj = std::fabs(obj[j]);
                int dc = down_count[j].load(std::memory_order_acquire);
                int uc = up_count[j].load(std::memory_order_acquire);
                double avg_d, avg_d_est, avg_u, avg_u_est;
                if (dc > 0) {
                    avg_d = down_sum[j].load(std::memory_order_relaxed) / dc;
                    avg_d_est = avg_d;
                } else if (g_d_avg >= 0.0) {
                    avg_d = g_d_avg;
                    avg_d_est = g_d_avg;
                } else {
                    avg_d = (abs_cj > 1e-3) ? abs_cj : 1e-3;
                    avg_d_est = 1e-3;
                }
                if (uc > 0) {
                    avg_u = up_sum[j].load(std::memory_order_relaxed) / uc;
                    avg_u_est = avg_u;
                } else if (g_u_avg >= 0.0) {
                    avg_u = g_u_avg;
                    avg_u_est = g_u_avg;
                } else {
                    avg_u = (abs_cj > 1e-3) ? abs_cj : 1e-3;
                    avg_u_est = 1e-3;
                }
                double est_d = avg_d * frac;
                double est_u = avg_u * frac_up;
                double s = std::max(est_d, 1e-6) * std::max(est_u, 1e-6);
                if (std::isnan(s)) s = 0.0;
                bool rel = (dc >= rel_thresh && uc >= rel_thresh)
                    || (sb_probes[j].load(std::memory_order_relaxed) >= sb_cap);
                if (!rel) any_unrel = true;

                double ddeg = avg_d_est * frac;
                double udeg = avg_u_est * frac_up;

                frac_vars_buf[count] = j;
                score_by_var[j] = s;
                ddeg_by_var[j] = ddeg;
                udeg_by_var[j] = udeg;
                rel_by_var[j] = rel ? 1 : 0;
                if (s > best_score) {
                    best_score = s;
                    best_var = j;
                    best_d = ddeg;
                    best_u = udeg;
                }
                count++;
            }
        }

        *best_var_out = best_var;
        *best_ddeg_out = best_d;
        *best_udeg_out = best_u;
        bool need_sb = (count > 1) && allow_sb && any_unrel;
        *need_sb_out = need_sb;
        if (need_sb) {
            std::sort(frac_vars_buf, frac_vars_buf + count, [score_by_var](int a, int b) {
                double sa = score_by_var[a];
                double sb = score_by_var[b];
                if (sa != sb) return sa > sb;
                return a < b;
            });
        }
        return count;
    }
};

// ---------------------------------------------------------------------------
// Shared atomic stats & control flags across all worker threads
// ---------------------------------------------------------------------------
struct NativeSharedStats {
    std::atomic<int64_t> nodes_explored{0};
    std::atomic<int64_t> lp_solves{0};
    std::atomic<int64_t> simplex_iterations{0};
    std::atomic<int64_t> lp_time_nanos{0};
    std::atomic<int64_t> nodes_pruned_by_bound{0};
    std::atomic<int64_t> nodes_pruned_by_infeasibility{0};
    std::atomic<int64_t> strong_branch_calls{0};
    std::atomic<int64_t> strong_branch_iterations{0};

    std::atomic<int64_t> next_rins_node{250};
    int64_t rins_backoff{4};
    std::atomic<bool> rins_running{false};
    std::atomic<bool> hit_max_simplex{false};

    std::mutex unresolved_mtx;
    double min_unresolved_bound{std::numeric_limits<double>::infinity()};

    void record_unresolved(double parent_bound) {
        std::lock_guard<std::mutex> lk(unresolved_mtx);
        if (parent_bound < min_unresolved_bound) {
            min_unresolved_bound = parent_bound;
        }
    }

    double get_min_unresolved() {
        std::lock_guard<std::mutex> lk(unresolved_mtx);
        return min_unresolved_bound;
    }

    void configure_rins(int64_t first_node, int64_t backoff) noexcept {
        next_rins_node.store(std::max<int64_t>(1, first_node), std::memory_order_relaxed);
        rins_backoff = std::max<int64_t>(2, backoff);
    }

    bool try_claim_rins(int64_t explored) noexcept {
        int64_t target = next_rins_node.load(std::memory_order_relaxed);
        if (explored < target) return false;
        bool expected = false;
        if (!rins_running.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            return false;
        }
        target = next_rins_node.load(std::memory_order_relaxed);
        if (explored < target) {
            rins_running.store(false, std::memory_order_release);
            return false;
        }
        int64_t max_safe = std::numeric_limits<int64_t>::max() / rins_backoff;
        int64_t scaled = (target > max_safe) ? std::numeric_limits<int64_t>::max() : (target * rins_backoff);
        int64_t next_t = std::max(explored + 250, scaled);
        next_rins_node.compare_exchange_strong(target, next_t, std::memory_order_acq_rel);
        return true;
    }

    void release_rins() noexcept {
        rins_running.store(false, std::memory_order_release);
    }

    void seed(
        int64_t nodes, int64_t lp_s, int64_t s_it, int64_t lp_ns,
        int64_t p_b, int64_t p_i, int64_t sb_c, int64_t sb_i
    ) noexcept {
        nodes_explored.store(nodes, std::memory_order_relaxed);
        lp_solves.store(lp_s, std::memory_order_relaxed);
        simplex_iterations.store(s_it, std::memory_order_relaxed);
        lp_time_nanos.store(lp_ns, std::memory_order_relaxed);
        nodes_pruned_by_bound.store(p_b, std::memory_order_relaxed);
        nodes_pruned_by_infeasibility.store(p_i, std::memory_order_relaxed);
        strong_branch_calls.store(sb_c, std::memory_order_relaxed);
        strong_branch_iterations.store(sb_i, std::memory_order_relaxed);
    }

    inline int64_t add_nodes_explored(int64_t d) noexcept {
        return nodes_explored.fetch_add(d, std::memory_order_relaxed) + d;
    }

    inline void add_lp_solve(int64_t iters, int64_t dt_ns) noexcept {
        lp_solves.fetch_add(1, std::memory_order_relaxed);
        simplex_iterations.fetch_add(iters, std::memory_order_relaxed);
        lp_time_nanos.fetch_add(dt_ns, std::memory_order_relaxed);
    }

    inline int64_t flush_worker_batch(
        int64_t d_nodes,
        int64_t d_lp_solves,
        int64_t d_iters,
        int64_t d_lp_ns,
        int64_t d_pruned_bnd,
        int64_t d_pruned_inf
    ) noexcept {
        if (d_lp_solves > 0) lp_solves.fetch_add(d_lp_solves, std::memory_order_relaxed);
        if (d_iters > 0) simplex_iterations.fetch_add(d_iters, std::memory_order_relaxed);
        if (d_lp_ns > 0) lp_time_nanos.fetch_add(d_lp_ns, std::memory_order_relaxed);
        if (d_pruned_bnd > 0) nodes_pruned_by_bound.fetch_add(d_pruned_bnd, std::memory_order_relaxed);
        if (d_pruned_inf > 0) nodes_pruned_by_infeasibility.fetch_add(d_pruned_inf, std::memory_order_relaxed);
        if (d_nodes > 0) {
            return nodes_explored.fetch_add(d_nodes, std::memory_order_relaxed) + d_nodes;
        }
        return nodes_explored.load(std::memory_order_relaxed);
    }

    inline void add_pruned_bound() noexcept {
        nodes_pruned_by_bound.fetch_add(1, std::memory_order_relaxed);
    }

    inline void add_pruned_infeas() noexcept {
        nodes_pruned_by_infeasibility.fetch_add(1, std::memory_order_relaxed);
    }

    inline void add_strong_branch(int64_t calls, int64_t iters) noexcept {
        if (calls > 0) strong_branch_calls.fetch_add(calls, std::memory_order_relaxed);
        if (iters > 0) strong_branch_iterations.fetch_add(iters, std::memory_order_relaxed);
    }

    inline void set_hit_max_simplex() noexcept {
        hit_max_simplex.store(true, std::memory_order_release);
    }

    inline bool get_hit_max_simplex() const noexcept {
        return hit_max_simplex.load(std::memory_order_acquire);
    }

    inline int64_t get_nodes_explored() const noexcept { return nodes_explored.load(std::memory_order_relaxed); }
    inline int64_t get_lp_solves() const noexcept { return lp_solves.load(std::memory_order_relaxed); }
    inline int64_t get_simplex_iterations() const noexcept { return simplex_iterations.load(std::memory_order_relaxed); }
    inline int64_t get_lp_time_nanos() const noexcept { return lp_time_nanos.load(std::memory_order_relaxed); }
    inline int64_t get_pruned_bound() const noexcept { return nodes_pruned_by_bound.load(std::memory_order_relaxed); }
    inline int64_t get_pruned_infeas() const noexcept { return nodes_pruned_by_infeasibility.load(std::memory_order_relaxed); }
    inline int64_t get_sb_calls() const noexcept { return strong_branch_calls.load(std::memory_order_relaxed); }
    inline int64_t get_sb_iters() const noexcept { return strong_branch_iterations.load(std::memory_order_relaxed); }
};

inline int64_t steady_now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
}

} // namespace ssclab_native
