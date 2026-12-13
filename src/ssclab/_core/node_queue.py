"""Thread-safe PseudoCostTable, SearchNode, and hybrid Best-Bound/Best-Estimate NodeQueue."""

from __future__ import annotations

import heapq
import itertools
import math
import threading
import numpy as np

from ssclab.config import BasisSnapshot


class PseudoCostTable:
    """Thread-safe pseudo-cost tracker for reliability branching."""

    def __init__(self, num_vars: int) -> None:
        self._lock = threading.Lock()
        self.num_vars = int(num_vars)
        self._down_sum = np.zeros(self.num_vars, dtype=np.float64)
        self._up_sum = np.zeros(self.num_vars, dtype=np.float64)
        self._down_count = np.zeros(self.num_vars, dtype=np.int32)
        self._up_count = np.zeros(self.num_vars, dtype=np.int32)
        self._global_down_sum = 0.0
        self._global_up_sum = 0.0
        self._global_down_count = 0
        self._global_up_count = 0

    def record(self, var_idx: int, is_up: bool, frac: float, degradation: float) -> None:
        if var_idx < 0 or var_idx >= self.num_vars or frac <= 1e-6:
            return
        deg = max(0.0, float(degradation))
        unit = deg / float(frac)
        with self._lock:
            if is_up:
                self._up_sum[var_idx] += unit
                self._up_count[var_idx] += 1
                self._global_up_sum += unit
                self._global_up_count += 1
            else:
                self._down_sum[var_idx] += unit
                self._down_count[var_idx] += 1
                self._global_down_sum += unit
                self._global_down_count += 1

    def is_reliable(self, var_idx: int, reliability_threshold: int) -> bool:
        with self._lock:
            return (
                int(self._down_count[var_idx]) >= reliability_threshold
                and int(self._up_count[var_idx]) >= reliability_threshold
            )

    def score(self, var_idx: int, frac_down: float, abs_cj: float) -> float:
        frac_up = 1.0 - frac_down
        with self._lock:
            dc = int(self._down_count[var_idx])
            uc = int(self._up_count[var_idx])
            avg_d = (
                float(self._down_sum[var_idx]) / dc
                if dc > 0
                else (self._global_down_sum / self._global_down_count if self._global_down_count > 0 else max(1e-3, abs_cj))
            )
            avg_u = (
                float(self._up_sum[var_idx]) / uc
                if uc > 0
                else (self._global_up_sum / self._global_up_count if self._global_up_count > 0 else max(1e-3, abs_cj))
            )
        est_d = avg_d * frac_down
        est_u = avg_u * frac_up
        return max(est_d, 1e-6) * max(est_u, 1e-6)

    def estimate_degradation(self, var_idx: int, is_up: bool, frac: float) -> float:
        with self._lock:
            if is_up:
                uc = int(self._up_count[var_idx])
                avg = (
                    float(self._up_sum[var_idx]) / uc
                    if uc > 0
                    else (self._global_up_sum / self._global_up_count if self._global_up_count > 0 else 1e-3)
                )
            else:
                dc = int(self._down_count[var_idx])
                avg = (
                    float(self._down_sum[var_idx]) / dc
                    if dc > 0
                    else (self._global_down_sum / self._global_down_count if self._global_down_count > 0 else 1e-3)
                )
        return avg * frac


_NODE_ID_COUNTER = itertools.count(1)


class SearchNode:
    """Node in the Branch-and-Cut search tree."""

    __slots__ = (
        "id",
        "lb",
        "ub",
        "basis",
        "parent_bound",
        "estimate",
        "depth",
        "branch_var",
        "branch_up",
        "branch_frac",
        "removed",
    )

    def __init__(
        self,
        lb: np.ndarray,
        ub: np.ndarray,
        basis: BasisSnapshot | None,
        parent_bound: float,
        estimate: float,
        depth: int,
        branch_var: int,
        branch_up: bool,
        branch_frac: float,
    ) -> None:
        self.id: int = next(_NODE_ID_COUNTER)
        self.lb = lb
        self.ub = ub
        self.basis = basis
        self.parent_bound = float(parent_bound)
        self.estimate = float(estimate)
        self.depth = int(depth)
        self.branch_var = int(branch_var)
        self.branch_up = bool(branch_up)
        self.branch_frac = float(branch_frac)
        self.removed = False


class NodeQueue:
    """Thread-safe hybrid Best-Bound / Best-Estimate node queue with lazy pruning."""

    def __init__(self, just_take_feasible: bool) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._best_bound_heap: list[tuple[float, float, int, int, SearchNode]] = []
        self._best_estimate_heap: list[tuple[float, float, int, int, SearchNode]] = []
        self._live_nodes = 0
        self._active_workers = 0
        self._pop_counter = 0
        self._stop_requested = False
        self._has_incumbent = False
        self._global_cutoff = math.inf
        self._just_take_feasible = bool(just_take_feasible)

    def push(self, node: SearchNode) -> None:
        if node.parent_bound >= self._global_cutoff - 1e-9:
            return
        with self._cond:
            if self._stop_requested or node.parent_bound >= self._global_cutoff - 1e-9:
                return
            heapq.heappush(
                self._best_bound_heap,
                (node.parent_bound, node.estimate, -node.depth, node.id, node),
            )
            heapq.heappush(
                self._best_estimate_heap,
                (node.estimate, node.parent_bound, -node.depth, node.id, node),
            )
            self._live_nodes += 1
            self._cond.notify()

    def update_cutoff(self, new_cutoff: float) -> None:
        with self._cond:
            self._has_incumbent = True
            if new_cutoff < self._global_cutoff:
                self._global_cutoff = new_cutoff

    def request_stop(self) -> None:
        with self._cond:
            self._stop_requested = True
            self._cond.notify_all()

    @property
    def is_stop_requested(self) -> bool:
        return self._stop_requested

    def mark_worker_finished(self) -> None:
        with self._cond:
            if self._active_workers > 0:
                self._active_workers -= 1
            if self._live_nodes == 0 and self._active_workers == 0:
                self._cond.notify_all()

    def pop_or_wait(self) -> SearchNode | None:
        with self._cond:
            while not self._stop_requested:
                node = self._poll_valid_locked()
                if node is not None:
                    self._active_workers += 1
                    return node
                if self._active_workers == 0:
                    self._cond.notify_all()
                    return None
                self._cond.wait()
            return None

    def _poll_valid_locked(self) -> SearchNode | None:
        use_estimate = (
            (not self._has_incumbent)
            or self._just_take_feasible
            or ((self._pop_counter % 5) == 0)
        )
        primary = self._best_estimate_heap if use_estimate else self._best_bound_heap
        while primary:
            node = heapq.heappop(primary)[4]
            if node.removed:
                continue
            node.removed = True
            self._live_nodes -= 1
            if node.parent_bound >= self._global_cutoff - 1e-9:
                continue
            self._pop_counter += 1
            return node
        self._best_bound_heap.clear()
        self._best_estimate_heap.clear()
        self._live_nodes = 0
        return None

    def peek_best_open_bound(self) -> float:
        with self._cond:
            while self._best_bound_heap:
                top = self._best_bound_heap[0][4]
                if top.removed:
                    heapq.heappop(self._best_bound_heap)
                    continue
                return top.parent_bound
            return math.inf
