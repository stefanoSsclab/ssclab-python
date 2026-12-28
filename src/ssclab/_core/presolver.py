"""LP/MILP Presolver: FBBT, fixed variable substitution, redundant row removal,
binary coefficient tightening, safe dual fixing, conflict graph, and VUB extraction.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import time
import numpy as np

from ssclab.config import SolverConfig, SolverStats
from ssclab.model import (
    MipModel,
    SOS_TYPE_1,
    SosConstraint,
    VAR_BINARY,
    VAR_CONTINUOUS,
    VAR_INTEGER,
)


class PostsolveMap:
    """Maps between original and presolved variable/row indices, plus LIFO affine substitutions."""

    def __init__(
        self,
        orig_num_vars: int,
        presolved_num_vars: int,
        orig_to_presolved: np.ndarray,
        presolved_to_orig: np.ndarray,
        orig_fixed_values: np.ndarray,
        orig_num_rows: int = 0,
        presolved_row_to_orig: np.ndarray | None = None,
        sub_elim: np.ndarray | None = None,
        sub_keep: np.ndarray | None = None,
        sub_alpha: np.ndarray | None = None,
        sub_beta: np.ndarray | None = None,
    ) -> None:
        self.orig_num_vars = int(orig_num_vars)
        self.presolved_num_vars = int(presolved_num_vars)
        self.orig_to_presolved = np.ascontiguousarray(orig_to_presolved, dtype=np.int32)
        self.presolved_to_orig = np.ascontiguousarray(presolved_to_orig, dtype=np.int32)
        self.orig_fixed_values = np.ascontiguousarray(orig_fixed_values, dtype=np.float64)
        self.orig_num_rows = int(orig_num_rows)
        self.presolved_row_to_orig = presolved_row_to_orig
        self.sub_elim = (
            np.ascontiguousarray(sub_elim, dtype=np.int32)
            if sub_elim is not None and len(sub_elim) > 0
            else np.empty(0, dtype=np.int32)
        )
        self.sub_keep = (
            np.ascontiguousarray(sub_keep, dtype=np.int32)
            if sub_keep is not None and len(sub_keep) > 0
            else np.empty(0, dtype=np.int32)
        )
        self.sub_alpha = (
            np.ascontiguousarray(sub_alpha, dtype=np.float64)
            if sub_alpha is not None and len(sub_alpha) > 0
            else np.empty(0, dtype=np.float64)
        )
        self.sub_beta = (
            np.ascontiguousarray(sub_beta, dtype=np.float64)
            if sub_beta is not None and len(sub_beta) > 0
            else np.empty(0, dtype=np.float64)
        )

    def unmap_solution(self, presolved_x: np.ndarray | None) -> np.ndarray:
        from ssclab._core._milp_kernels import unmap_solution_fast

        px = (
            np.ascontiguousarray(presolved_x, dtype=np.float64)
            if presolved_x is not None
            else np.empty(0, dtype=np.float64)
        )
        return unmap_solution_fast(
            px,
            self.orig_to_presolved,
            self.orig_fixed_values,
            self.orig_num_vars,
            self.sub_elim,
            self.sub_keep,
            self.sub_alpha,
            self.sub_beta,
        )


class ConflictGraph:
    """Undirected conflict graph among binary literals: 2*v for (x_v=1), 2*v+1 for (x_v=0)."""

    def __init__(self, num_vars: int) -> None:
        self.num_vars = int(num_vars)
        self._adj: list[list[int] | None] = [None] * (2 * self.num_vars)
        self._edge_count = 0

    def add_conflict(self, lit_a: int, lit_b: int) -> None:
        if lit_a == lit_b or lit_a < 0 or lit_b < 0 or lit_a >= len(self._adj) or lit_b >= len(self._adj):
            return
        cur_a = self._adj[lit_a]
        cur_b = self._adj[lit_b]
        if (cur_a is not None and len(cur_a) >= 64) or (cur_b is not None and len(cur_b) >= 64):
            return
        added_a = self._add_edge(lit_a, lit_b)
        added_b = self._add_edge(lit_b, lit_a)
        if added_a and added_b:
            self._edge_count += 2

    def _add_edge(self, u: int, v: int) -> bool:
        cur = self._adj[u]
        if cur is None:
            self._adj[u] = [v]
            return True
        if v in cur or len(cur) >= 64:
            return False
        cur.append(v)
        return True

    def get_neighbors(self, lit: int) -> list[int]:
        if lit < 0 or lit >= len(self._adj):
            return []
        nb = self._adj[lit]
        return nb if nb is not None else []

    def are_conflicting(self, lit_a: int, lit_b: int) -> bool:
        if lit_a < 0 or lit_a >= len(self._adj):
            return False
        nb = self._adj[lit_a]
        return nb is not None and lit_b in nb

    @property
    def is_empty(self) -> bool:
        return self._edge_count == 0

    @property
    def edge_count(self) -> int:
        """Number of undirected conflict edges (matching Java ConflictGraph.getEdgeCount())."""
        return self._edge_count // 2

    def to_csr_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Export conflict graph as flat contiguous int32 CSR arrays (cg_ptr, cg_adj) for C nogil NodePropagator."""
        num_lits = len(self._adj)
        cg_ptr = np.empty(num_lits + 1, dtype=np.int32)
        cg_ptr[0] = 0
        total = 0
        for u in range(num_lits):
            nb = self._adj[u]
            if nb is not None:
                total += len(nb)
            cg_ptr[u + 1] = total
        cg_adj = np.empty(total, dtype=np.int32)
        if total > 0:
            pos = 0
            for u in range(num_lits):
                nb = self._adj[u]
                if nb is not None:
                    k = len(nb)
                    cg_adj[pos : pos + k] = nb
                    pos += k
        return cg_ptr, cg_adj


@dataclass(frozen=True)
class VubInfo:
    """Variable Upper Bound entry: x_var <= coeff * x_bin_var + constant."""

    bin_var: int
    coeff: float
    constant: float


@dataclass
class PresolveResult:
    infeasible: bool
    presolved_model: MipModel | None
    postsolve_map: PostsolveMap | None
    conflict_graph: ConflictGraph | None
    vub_map: dict[int, VubInfo] | None
    packing_orbitopes: list[list[list[int]]] = field(default_factory=list)


def presolve(orig: MipModel, config: SolverConfig, stats: SolverStats) -> PresolveResult:
    """Run iterative FBBT, bound tightening, dual fixing, and compaction."""
    t0 = time.perf_counter_ns()
    n = orig.num_vars
    p_tol = config.primal_tol

    obj = orig.obj.copy()
    obj_offset = float(orig.obj_offset)
    lb = orig.lb.copy()
    ub = orig.ub.copy()
    var_type = orig.var_type.copy()
    is_semi = orig.is_semicont.copy()
    semi_lb = orig.semi_lower.copy()
    semi_ub = orig.semi_upper.copy()

    protected_var = is_semi.copy()
    is_sos_var = np.zeros(n, dtype=np.bool_)

    r_cols: list[np.ndarray] = [c.copy() for c in orig.row_col_idx]
    r_vals: list[np.ndarray] = [v.copy() for v in orig.row_val]
    r_lhs_list: list[float] = [float(x) for x in orig.row_lhs]
    r_rhs_list: list[float] = [float(x) for x in orig.row_rhs]

    # Linearize forced binary SOS constraints and protect all SOS variables
    for sos in orig.sos_constraints:
        for v_idx in sos.var_indices:
            v = int(v_idx)
            protected_var[v] = True
            is_sos_var[v] = True
            if sos.forced and sos.binary:
                var_type[v] = VAR_BINARY
                lb[v] = max(lb[v], 0.0)
                ub[v] = min(ub[v], 1.0)
                if lb[v] > ub[v] + p_tol:
                    stats.presolve_time_nanos += time.perf_counter_ns() - t0
                    return PresolveResult(True, None, None, None, None)
        if sos.forced and sos.binary:
            k = len(sos.var_indices)
            target = 1.0 if sos.sos_type == SOS_TYPE_1 else 2.0
            r_cols.append(sos.var_indices.copy())
            r_vals.append(np.ones(k, dtype=np.float64))
            r_lhs_list.append(target)
            r_rhs_list.append(target)

    m = len(r_cols)
    r_lhs = np.array(r_lhs_list, dtype=np.float64)
    r_rhs = np.array(r_rhs_list, dtype=np.float64)
    row_active = np.ones(m, dtype=np.bool_)

    stats.presolve_rows_before = m
    stats.presolve_cols_before = n

    is_milp = orig.has_integer_or_binary_vars()
    col_fixed = np.zeros(n, dtype=np.bool_)
    col_substituted = np.zeros(n, dtype=np.bool_)
    fixed_val = np.zeros(n, dtype=np.float64)
    sub_elim_list: list[int] = []
    sub_keep_list: list[int] = []
    sub_alpha_list: list[float] = []
    sub_beta_list: list[float] = []
    fixed_count = 0
    tighten_count = 0

    for _pass in range(14):
        progress = False

        # 1. Integrality & Semicontinuous bound tightening + fixed variable check
        for j in range(n):
            if col_fixed[j]:
                continue
            if is_semi[j]:
                if ub[j] < semi_lb[j] - 1e-9:
                    if lb[j] > 1e-9:
                        stats.presolve_time_nanos += time.perf_counter_ns() - t0
                        return PresolveResult(True, None, None, None, None)
                    lb[j] = 0.0
                    ub[j] = 0.0
                    is_semi[j] = False
                    if not is_sos_var[j]:
                        protected_var[j] = False
                    progress = True
                elif lb[j] > 1e-9:
                    new_lb = max(lb[j], semi_lb[j])
                    if new_lb > lb[j] + 1e-9:
                        lb[j] = new_lb
                        tighten_count += 1
                        progress = True
                    is_semi[j] = False

            if var_type[j] != VAR_CONTINUOUS and not is_semi[j]:
                if not math.isinf(lb[j]):
                    cl = math.ceil(lb[j] - 1e-9)
                    if cl > lb[j] + 1e-12:
                        lb[j] = cl
                        tighten_count += 1
                        progress = True
                if not math.isinf(ub[j]):
                    fu = math.floor(ub[j] + 1e-9)
                    if fu < ub[j] - 1e-12:
                        ub[j] = fu
                        tighten_count += 1
                        progress = True
                if var_type[j] == VAR_INTEGER and lb[j] >= -1e-9 and ub[j] <= 1.0 + 1e-9:
                    var_type[j] = VAR_BINARY

            if lb[j] > ub[j] + p_tol:
                stats.presolve_time_nanos += time.perf_counter_ns() - t0
                return PresolveResult(True, None, None, None, None)

            if (
                not protected_var[j]
                and not math.isinf(lb[j])
                and not math.isinf(ub[j])
                and abs(ub[j] - lb[j]) <= 1e-9
            ):
                fv = 0.5 * (lb[j] + ub[j])
                if var_type[j] != VAR_CONTINUOUS:
                    fv = float(np.rint(fv))
                col_fixed[j] = True
                fixed_val[j] = fv
                lb[j] = fv
                ub[j] = fv
                obj_offset += obj[j] * fv
                obj[j] = 0.0
                fixed_count += 1
                progress = True

        # 2. Substitute fixed vars and process empty/singleton/FBBT rows
        for i in range(m):
            if not row_active[i]:
                continue
            cols = r_cols[i]
            vals = r_vals[i]
            new_cols_list: list[int] = []
            new_vals_list: list[float] = []
            for k in range(len(cols)):
                j = int(cols[k])
                a = float(vals[k])
                if abs(a) <= 1e-13:
                    continue
                if col_fixed[j]:
                    delta = a * float(fixed_val[j])
                    if not math.isinf(r_lhs[i]):
                        r_lhs[i] -= delta
                    if not math.isinf(r_rhs[i]):
                        r_rhs[i] -= delta
                else:
                    new_cols_list.append(j)
                    new_vals_list.append(a)

            new_len = len(new_cols_list)
            if new_len != len(cols):
                r_cols[i] = np.array(new_cols_list, dtype=np.int32)
                r_vals[i] = np.array(new_vals_list, dtype=np.float64)
                cols = r_cols[i]
                vals = r_vals[i]

            # Empty row
            if new_len == 0:
                if (not math.isinf(r_lhs[i]) and 0.0 < r_lhs[i] - p_tol) or (
                    not math.isinf(r_rhs[i]) and 0.0 > r_rhs[i] + p_tol
                ):
                    stats.presolve_time_nanos += time.perf_counter_ns() - t0
                    return PresolveResult(True, None, None, None, None)
                row_active[i] = False
                progress = True
                continue

            # Singleton row
            if new_len == 1:
                j = int(cols[0])
                a = float(vals[0])
                if not is_semi[j]:
                    new_lo = float(lb[j])
                    new_hi = float(ub[j])
                    if a > 0.0:
                        if not math.isinf(r_lhs[i]):
                            new_lo = max(new_lo, float(r_lhs[i]) / a)
                        if not math.isinf(r_rhs[i]):
                            new_hi = min(new_hi, float(r_rhs[i]) / a)
                    else:
                        if not math.isinf(r_rhs[i]):
                            new_lo = max(new_lo, float(r_rhs[i]) / a)
                        if not math.isinf(r_lhs[i]):
                            new_hi = min(new_hi, float(r_lhs[i]) / a)
                    if var_type[j] != VAR_CONTINUOUS:
                        if not math.isinf(new_lo):
                            new_lo = math.ceil(new_lo - 1e-9)
                        if not math.isinf(new_hi):
                            new_hi = math.floor(new_hi + 1e-9)
                    if new_lo > new_hi + p_tol:
                        stats.presolve_time_nanos += time.perf_counter_ns() - t0
                        return PresolveResult(True, None, None, None, None)
                    if new_lo > lb[j] + 1e-9 or new_hi < ub[j] - 1e-9:
                        lb[j] = new_lo
                        ub[j] = new_hi
                        tighten_count += 1
                    row_active[i] = False
                    progress = True
                    continue

            # Activity-based FBBT + redundant row check
            min_act = 0.0
            max_act = 0.0
            inf_min = 0
            inf_max = 0
            for k in range(new_len):
                j = int(cols[k])
                a = float(vals[k])
                if a > 0.0:
                    if math.isinf(lb[j]):
                        inf_min += 1
                    else:
                        min_act += a * float(lb[j])
                    if math.isinf(ub[j]):
                        inf_max += 1
                    else:
                        max_act += a * float(ub[j])
                else:
                    if math.isinf(ub[j]):
                        inf_min += 1
                    else:
                        min_act += a * float(ub[j])
                    if math.isinf(lb[j]):
                        inf_max += 1
                    else:
                        max_act += a * float(lb[j])

            if (inf_max == 0 and not math.isinf(r_lhs[i]) and max_act < r_lhs[i] - p_tol) or (
                inf_min == 0 and not math.isinf(r_rhs[i]) and min_act > r_rhs[i] + p_tol
            ):
                stats.presolve_time_nanos += time.perf_counter_ns() - t0
                return PresolveResult(True, None, None, None, None)

            lhs_redundant = math.isinf(r_lhs[i]) or (inf_min == 0 and min_act >= r_lhs[i] - 1e-9)
            rhs_redundant = math.isinf(r_rhs[i]) or (inf_max == 0 and max_act <= r_rhs[i] + 1e-9)
            if lhs_redundant and rhs_redundant:
                row_active[i] = False
                progress = True
                continue
            if lhs_redundant and not math.isinf(r_lhs[i]):
                r_lhs[i] = -math.inf
            if rhs_redundant and not math.isinf(r_rhs[i]):
                r_rhs[i] = math.inf

            # Bound tightening from r_rhs (<=)
            if not math.isinf(r_rhs[i]) and inf_min <= 1:
                for k in range(new_len):
                    j = int(cols[k])
                    if is_semi[j]:
                        continue
                    a = float(vals[k])
                    if a > 1e-12:
                        if math.isinf(lb[j]):
                            if inf_min == 1:
                                rest_min = min_act
                            else:
                                continue
                        else:
                            if inf_min == 0:
                                rest_min = min_act - a * float(lb[j])
                            else:
                                continue
                        new_ub = (float(r_rhs[i]) - rest_min) / a
                        if var_type[j] != VAR_CONTINUOUS:
                            new_ub = math.floor(new_ub + 1e-9)
                        if new_ub < ub[j] - 1e-7:
                            ub[j] = new_ub
                            tighten_count += 1
                            progress = True
                    elif a < -1e-12:
                        if math.isinf(ub[j]):
                            if inf_min == 1:
                                rest_min = min_act
                            else:
                                continue
                        else:
                            if inf_min == 0:
                                rest_min = min_act - a * float(ub[j])
                            else:
                                continue
                        new_lb = (float(r_rhs[i]) - rest_min) / a
                        if var_type[j] != VAR_CONTINUOUS:
                            new_lb = math.ceil(new_lb - 1e-9)
                        if new_lb > lb[j] + 1e-7:
                            lb[j] = new_lb
                            tighten_count += 1
                            progress = True

            # Bound tightening from r_lhs (>=)
            if not math.isinf(r_lhs[i]) and inf_max <= 1:
                for k in range(new_len):
                    j = int(cols[k])
                    if is_semi[j]:
                        continue
                    a = float(vals[k])
                    if a > 1e-12:
                        if math.isinf(ub[j]):
                            if inf_max == 1:
                                rest_max = max_act
                            else:
                                continue
                        else:
                            if inf_max == 0:
                                rest_max = max_act - a * float(ub[j])
                            else:
                                continue
                        new_lb = (float(r_lhs[i]) - rest_max) / a
                        if var_type[j] != VAR_CONTINUOUS:
                            new_lb = math.ceil(new_lb - 1e-9)
                        if new_lb > lb[j] + 1e-7:
                            lb[j] = new_lb
                            tighten_count += 1
                            progress = True
                    elif a < -1e-12:
                        if math.isinf(lb[j]):
                            if inf_max == 1:
                                rest_max = max_act
                            else:
                                continue
                        else:
                            if inf_max == 0:
                                rest_max = max_act - a * float(lb[j])
                            else:
                                continue
                        new_ub = (float(r_lhs[i]) - rest_max) / a
                        if var_type[j] != VAR_CONTINUOUS:
                            new_ub = math.floor(new_ub + 1e-9)
                        if new_ub < ub[j] - 1e-7:
                            ub[j] = new_ub
                            tighten_count += 1
                            progress = True

            # Binary coefficient tightening (Savelsbergh) on pure <= rows (both a > 0 and Big-M a < 0)
            if (
                math.isinf(r_lhs[i])
                and not math.isinf(r_rhs[i])
                and inf_max == 0
                and max_act > r_rhs[i] + 1e-9
                and abs(max_act) < 1e12
            ):
                for k in range(new_len):
                    j = int(cols[k])
                    if var_type[j] != VAR_BINARY or is_semi[j] or lb[j] != 0.0 or ub[j] != 1.0:
                        continue
                    a = float(vals[k])
                    if a > 1e-9 and max_act - a < r_rhs[i] - 1e-7:
                        new_a = max_act - float(r_rhs[i])
                        new_rhs = max_act - a
                        vals[k] = new_a
                        r_rhs[i] = new_rhs
                        max_act = new_rhs + new_a
                        tighten_count += 1
                        progress = True
                    elif a < -1e-9 and max_act + a < r_rhs[i] - 1e-7:
                        safe_max = max_act + 1e-9 * (1.0 + abs(max_act))
                        new_a = float(r_rhs[i]) - safe_max
                        if new_a < -1e-9 and new_a > a + 1e-7:
                            vals[k] = new_a
                            tighten_count += 1
                            progress = True

            # Binary coefficient tightening (Savelsbergh) on pure >= rows (both a < 0 and Big-M a > 0)
            if (
                math.isinf(r_rhs[i])
                and not math.isinf(r_lhs[i])
                and inf_min == 0
                and min_act < r_lhs[i] - 1e-9
                and abs(min_act) < 1e12
            ):
                for k in range(new_len):
                    j = int(cols[k])
                    if var_type[j] != VAR_BINARY or is_semi[j] or lb[j] != 0.0 or ub[j] != 1.0:
                        continue
                    a = float(vals[k])
                    if a < -1e-9 and min_act - a > r_lhs[i] + 1e-7:
                        new_a = min_act - float(r_lhs[i])
                        new_lhs = min_act - a
                        vals[k] = new_a
                        r_lhs[i] = new_lhs
                        min_act = new_lhs + new_a
                        tighten_count += 1
                        progress = True
                    elif a > 1e-9 and min_act + a > r_lhs[i] + 1e-7:
                        safe_min = min_act - 1e-9 * (1.0 + abs(min_act))
                        new_a = float(r_lhs[i]) - safe_min
                        if new_a > 1e-9 and new_a < a - 1e-7:
                            vals[k] = new_a
                            tighten_count += 1
                            progress = True

        # 3. Safe dual fixing (single-direction locking for unprotected vars)
        up_locks = np.zeros(n, dtype=np.int32)
        down_locks = np.zeros(n, dtype=np.int32)
        for i in range(m):
            if not row_active[i]:
                continue
            has_lhs = not math.isinf(r_lhs[i])
            has_rhs = not math.isinf(r_rhs[i])
            cols = r_cols[i]
            vals = r_vals[i]
            for k in range(len(cols)):
                j = int(cols[k])
                a = float(vals[k])
                if has_rhs:
                    if a > 0.0:
                        up_locks[j] += 1
                    elif a < 0.0:
                        down_locks[j] += 1
                if has_lhs:
                    if a > 0.0:
                        down_locks[j] += 1
                    elif a < 0.0:
                        up_locks[j] += 1

        for j in range(n):
            if col_fixed[j] or protected_var[j]:
                continue
            if obj[j] >= -1e-12 and down_locks[j] == 0 and not math.isinf(lb[j]):
                col_fixed[j] = True
                fixed_val[j] = lb[j]
                ub[j] = lb[j]
                obj_offset += obj[j] * fixed_val[j]
                obj[j] = 0.0
                fixed_count += 1
                progress = True
            elif obj[j] <= 1e-12 and up_locks[j] == 0 and not math.isinf(ub[j]):
                col_fixed[j] = True
                fixed_val[j] = ub[j]
                lb[j] = ub[j]
                obj_offset += obj[j] * fixed_val[j]
                obj[j] = 0.0
                fixed_count += 1
                progress = True

        # 4. MILP-only safe doubleton equality substitution (continuous elim) + duplicate degree-1 VUB binary merge
        if is_milp and not progress and _pass < 12 and n <= 20000 and m <= 20000:
            col_deg = np.zeros(n, dtype=np.int32)
            has_zero_const_vub = np.zeros(n, dtype=np.bool_)
            col_rows_adj: list[list[int]] = [[] for _ in range(n)]
            for i in range(m):
                if not row_active[i]:
                    continue
                cols = r_cols[i]
                vals = r_vals[i]
                clen = len(cols)
                for k in range(clen):
                    cj = int(cols[k])
                    col_deg[cj] += 1
                    col_rows_adj[cj].append(i)
                if clen == 2:
                    j0, j1 = int(cols[0]), int(cols[1])
                    b0 = (var_type[j0] == VAR_BINARY) or (
                        var_type[j0] == VAR_INTEGER and lb[j0] >= -1e-9 and ub[j0] <= 1.0 + 1e-9
                    )
                    b1 = (var_type[j1] == VAR_BINARY) or (
                        var_type[j1] == VAR_INTEGER and lb[j1] >= -1e-9 and ub[j1] <= 1.0 + 1e-9
                    )
                    if b0 != b1:
                        cont_c = j1 if b0 else j0
                        a_cont = float(vals[1] if b0 else vals[0])
                        a_bin = float(vals[0] if b0 else vals[1])
                        if lb[cont_c] >= -1e-9:
                            if not math.isinf(r_rhs[i]) and a_cont > 1e-12 and a_bin < -1e-12 and abs(float(r_rhs[i]) / a_cont) <= 1e-9:
                                has_zero_const_vub[cont_c] = True
                            if not math.isinf(r_lhs[i]) and a_cont < -1e-12 and a_bin > 1e-12 and abs(float(r_lhs[i]) / a_cont) <= 1e-9:
                                has_zero_const_vub[cont_c] = True

            # 4a. Doubleton equality substitution: a0*x0 + a1*x1 = b
            elim_this_pass = 0
            for i in range(m):
                if elim_this_pass >= 256:
                    break
                if not row_active[i]:
                    continue
                cols = r_cols[i]
                if len(cols) != 2:
                    continue
                if math.isinf(r_lhs[i]) or math.isinf(r_rhs[i]) or abs(float(r_rhs[i]) - float(r_lhs[i])) > 1e-12:
                    continue
                j0, j1 = int(cols[0]), int(cols[1])
                if j0 == j1 or col_fixed[j0] or col_fixed[j1] or col_substituted[j0] or col_substituted[j1]:
                    continue
                a0 = float(r_vals[i][0])
                a1 = float(r_vals[i][1])
                if abs(a0) <= 1e-10 or abs(a1) <= 1e-10:
                    continue
                b = 0.5 * (float(r_lhs[i]) + float(r_rhs[i]))
                zero_rhs = abs(b) <= 1e-9

                can0 = (var_type[j0] == VAR_CONTINUOUS) and not protected_var[j0] and col_deg[j0] <= 12
                can1 = (var_type[j1] == VAR_CONTINUOUS) and not protected_var[j1] and col_deg[j1] <= 12
                if not zero_rhs:
                    if has_zero_const_vub[j0]:
                        can0 = False
                    if has_zero_const_vub[j1]:
                        can1 = False
                if not can0 and not can1:
                    continue

                if can0 and can1:
                    if col_deg[j0] < col_deg[j1] or (
                        col_deg[j0] == col_deg[j1] and not has_zero_const_vub[j0] and has_zero_const_vub[j1]
                    ):
                        x_elim, x_keep, a_elim, a_keep = j0, j1, a0, a1
                    else:
                        x_elim, x_keep, a_elim, a_keep = j1, j0, a1, a0
                elif can0:
                    x_elim, x_keep, a_elim, a_keep = j0, j1, a0, a1
                else:
                    x_elim, x_keep, a_elim, a_keep = j1, j0, a1, a0

                alpha = -a_keep / a_elim
                beta = b / a_elim
                abs_alpha = abs(alpha)
                if abs_alpha < 1e-4 or abs_alpha > 1e4 or abs(beta) > 1e9:
                    continue

                # Transfer bounds of x_elim onto x_keep
                new_lo = float(lb[x_keep])
                new_hi = float(ub[x_keep])
                if alpha > 0.0:
                    if not math.isinf(lb[x_elim]):
                        new_lo = max(new_lo, (float(lb[x_elim]) - beta) / alpha)
                    if not math.isinf(ub[x_elim]):
                        new_hi = min(new_hi, (float(ub[x_elim]) - beta) / alpha)
                else:
                    if not math.isinf(ub[x_elim]):
                        new_lo = max(new_lo, (float(ub[x_elim]) - beta) / alpha)
                    if not math.isinf(lb[x_elim]):
                        new_hi = min(new_hi, (float(lb[x_elim]) - beta) / alpha)
                if var_type[x_keep] != VAR_CONTINUOUS and not is_semi[x_keep]:
                    if not math.isinf(new_lo):
                        new_lo = math.ceil(new_lo - 1e-9)
                    if not math.isinf(new_hi):
                        new_hi = math.floor(new_hi + 1e-9)
                if new_lo > new_hi + p_tol:
                    stats.presolve_time_nanos += time.perf_counter_ns() - t0
                    return PresolveResult(True, None, None, None, None)
                if new_lo > lb[x_keep] + 1e-9:
                    lb[x_keep] = new_lo
                    tighten_count += 1
                if new_hi < ub[x_keep] - 1e-9:
                    ub[x_keep] = new_hi
                    tighten_count += 1

                # Transfer objective
                obj_offset += float(obj[x_elim]) * beta
                obj[x_keep] += float(obj[x_elim]) * alpha
                obj[x_elim] = 0.0

                # Deactivate doubleton row and substitute x_elim in all other active rows containing it
                row_active[i] = False
                col_deg[x_keep] -= 1
                seen_rows: set[int] = set()
                for r in col_rows_adj[x_elim]:
                    if r in seen_rows or not row_active[r]:
                        continue
                    seen_rows.add(r)
                    rc = r_cols[r]
                    rv = r_vals[r]
                    pos_elim = -1
                    pos_keep = -1
                    for k in range(len(rc)):
                        ck = int(rc[k])
                        if ck == x_elim:
                            pos_elim = k
                        elif ck == x_keep:
                            pos_keep = k
                    if pos_elim < 0:
                        continue
                    c = float(rv[pos_elim])
                    rhs_shift = c * beta
                    if not math.isinf(r_lhs[r]):
                        r_lhs[r] -= rhs_shift
                    if not math.isinf(r_rhs[r]):
                        r_rhs[r] -= rhs_shift
                    add_to_keep = c * alpha
                    if pos_keep >= 0:
                        rv[pos_keep] += add_to_keep
                        nc_list: list[int] = []
                        nv_list: list[float] = []
                        for k in range(len(rc)):
                            if k == pos_elim:
                                continue
                            vk = float(rv[k])
                            if abs(vk) > 1e-13:
                                nc_list.append(int(rc[k]))
                                nv_list.append(vk)
                            elif k == pos_keep:
                                col_deg[x_keep] -= 1
                        r_cols[r] = np.array(nc_list, dtype=np.int32)
                        r_vals[r] = np.array(nv_list, dtype=np.float64)
                    else:
                        rc[pos_elim] = x_keep
                        rv[pos_elim] = add_to_keep
                        col_deg[x_keep] += 1
                        col_rows_adj[x_keep].append(r)

                col_fixed[x_elim] = True
                col_substituted[x_elim] = True
                fixed_val[x_elim] = 0.0
                sub_elim_list.append(x_elim)
                sub_keep_list.append(x_keep)
                sub_alpha_list.append(alpha)
                sub_beta_list.append(beta)
                fixed_count += 1
                elim_this_pass += 1
                progress = True

            # 4b. Merge duplicate degree-1 VUB binaries on the same continuous variable x >= 0
            if not progress:
                first_vub_row = np.full(n, -1, dtype=np.int32)
                first_vub_bin = np.full(n, -1, dtype=np.int32)
                first_vub_u = np.zeros(n, dtype=np.float64)
                for i in range(m):
                    if not row_active[i]:
                        continue
                    cols = r_cols[i]
                    if len(cols) != 2:
                        continue
                    is_pure_le = math.isinf(r_lhs[i]) and not math.isinf(r_rhs[i])
                    is_pure_ge = math.isinf(r_rhs[i]) and not math.isinf(r_lhs[i])
                    if not is_pure_le and not is_pure_ge:
                        continue
                    j0, j1 = int(cols[0]), int(cols[1])
                    a0, a1 = float(r_vals[i][0]), float(r_vals[i][1])
                    b0 = (
                        var_type[j0] == VAR_BINARY
                        and not protected_var[j0]
                        and lb[j0] >= -1e-9
                        and ub[j0] <= 1.0 + 1e-9
                        and ub[j0] - lb[j0] > 0.5
                    )
                    b1 = (
                        var_type[j1] == VAR_BINARY
                        and not protected_var[j1]
                        and lb[j1] >= -1e-9
                        and ub[j1] <= 1.0 + 1e-9
                        and ub[j1] - lb[j1] > 0.5
                    )
                    if b0 == b1:
                        continue
                    cont_c = j1 if b0 else j0
                    bin_c = j0 if b0 else j1
                    a_cont = a1 if b0 else a0
                    a_bin = a0 if b0 else a1
                    if var_type[cont_c] != VAR_CONTINUOUS or col_fixed[cont_c] or col_substituted[cont_c] or lb[cont_c] < -1e-9:
                        continue
                    if col_deg[bin_c] != 1 or col_fixed[bin_c] or col_substituted[bin_c] or obj[bin_c] < -1e-12:
                        continue
                    u = -1.0
                    if is_pure_le and a_cont > 1e-12 and a_bin < -1e-12 and abs(float(r_rhs[i]) / a_cont) <= 1e-9:
                        u = -a_bin / a_cont
                    elif is_pure_ge and a_cont < -1e-12 and a_bin > 1e-12 and abs(float(r_lhs[i]) / a_cont) <= 1e-9:
                        u = a_bin / (-a_cont)
                    if u <= 1e-12:
                        continue
                    if first_vub_row[cont_c] < 0:
                        first_vub_row[cont_c] = i
                        first_vub_bin[cont_c] = bin_c
                        first_vub_u[cont_c] = u
                    else:
                        r_keep = int(first_vub_row[cont_c])
                        y_keep = int(first_vub_bin[cont_c])
                        if y_keep == bin_c:
                            continue
                        u_min = min(float(first_vub_u[cont_c]), u)
                        first_vub_u[cont_c] = u_min

                        r_cols[r_keep] = np.array([cont_c, y_keep], dtype=np.int32)
                        r_vals[r_keep] = np.array([1.0, -u_min], dtype=np.float64)
                        r_lhs[r_keep] = -math.inf
                        r_rhs[r_keep] = 0.0

                        obj[y_keep] += obj[bin_c]
                        obj[bin_c] = 0.0
                        row_active[i] = False
                        col_fixed[bin_c] = True
                        col_substituted[bin_c] = True
                        fixed_val[bin_c] = 0.0
                        sub_elim_list.append(bin_c)
                        sub_keep_list.append(y_keep)
                        sub_alpha_list.append(1.0)
                        sub_beta_list.append(0.0)
                        fixed_count += 1
                        progress = True

        if not progress:
            break

    # Ensure any variables fixed on the final pass (e.g. Step 3 dual fixing) are stripped before Step 5b/6/compaction
    if not _strip_fixed_vars_from_rows(m, col_fixed, fixed_val, r_cols, r_vals, r_lhs, r_rhs, row_active, p_tol):
        stats.presolve_time_nanos += time.perf_counter_ns() - t0
        return PresolveResult(True, None, None, None, None)
    fixed_before_post_steps = fixed_count

    # 5. MILP-only Implied-Integer Detection (equality & objective-locked bottleneck variables)
    if is_milp:
        up_l = np.zeros(n, dtype=np.int32)
        dn_l = np.zeros(n, dtype=np.int32)
        for i in range(m):
            if not row_active[i]:
                continue
            h_l = not math.isinf(r_lhs[i])
            h_r = not math.isinf(r_rhs[i])
            cols = r_cols[i]
            vals = r_vals[i]
            for k in range(len(cols)):
                j = int(cols[k])
                a = float(vals[k])
                if h_r:
                    if a > 0.0:
                        up_l[j] += 1
                    elif a < 0.0:
                        dn_l[j] += 1
                if h_l:
                    if a > 0.0:
                        dn_l[j] += 1
                    elif a < 0.0:
                        up_l[j] += 1

        for _imp_pass in range(2):
            promoted = False
            # Case A: Equality row with |a_j| == 1 and all other vars integer/binary with integer coeffs & integer RHS
            for i in range(m):
                if not row_active[i]:
                    continue
                if math.isinf(r_lhs[i]) or math.isinf(r_rhs[i]) or abs(float(r_rhs[i]) - float(r_lhs[i])) > 1e-12:
                    continue
                b = 0.5 * (float(r_lhs[i]) + float(r_rhs[i]))
                if abs(b - round(b)) > 1e-11:
                    continue
                cols = r_cols[i]
                vals = r_vals[i]
                cont_var = -1
                cont_a = 0.0
                ok = True
                for k in range(len(cols)):
                    j = int(cols[k])
                    if col_fixed[j]:
                        continue
                    a = float(vals[k])
                    if var_type[j] == VAR_CONTINUOUS:
                        if cont_var >= 0 or is_semi[j] or protected_var[j]:
                            ok = False
                            break
                        cont_var = j
                        cont_a = a
                    elif abs(a - round(a)) > 1e-11:
                        ok = False
                        break
                if ok and cont_var >= 0 and abs(abs(cont_a) - 1.0) <= 1e-11:
                    var_type[cont_var] = VAR_INTEGER
                    if not math.isinf(lb[cont_var]):
                        lb[cont_var] = math.ceil(float(lb[cont_var]) - 1e-9)
                    if not math.isinf(ub[cont_var]):
                        ub[cont_var] = math.floor(float(ub[cont_var]) + 1e-9)
                    if lb[cont_var] > ub[cont_var] + p_tol:
                        stats.presolve_time_nanos += time.perf_counter_ns() - t0
                        return PresolveResult(True, None, None, None, None)
                    if lb[cont_var] >= -1e-9 and ub[cont_var] <= 1.0 + 1e-9:
                        var_type[cont_var] = VAR_BINARY
                    promoted = True

            # Case B: Objective-locked bottleneck/min-max/max-min continuous variable
            cand_imp = np.zeros(n, dtype=np.bool_)
            cand_cnt = 0
            for j in range(n):
                if col_fixed[j] or var_type[j] != VAR_CONTINUOUS or is_semi[j] or protected_var[j]:
                    continue
                push_up = (
                    obj[j] < -1e-12
                    and dn_l[j] == 0
                    and up_l[j] >= 1
                    and (math.isinf(ub[j]) or abs(float(ub[j]) - round(float(ub[j]))) <= 1e-11)
                )
                push_dn = (
                    obj[j] > 1e-12
                    and up_l[j] == 0
                    and dn_l[j] >= 1
                    and (math.isinf(lb[j]) or abs(float(lb[j]) - round(float(lb[j]))) <= 1e-11)
                )
                if push_up or push_dn:
                    cand_imp[j] = True
                    cand_cnt += 1

            if cand_cnt > 0:
                for i in range(m):
                    if not row_active[i]:
                        continue
                    cols = r_cols[i]
                    vals = r_vals[i]
                    touches_cand = False
                    for k in range(len(cols)):
                        if cand_imp[int(cols[k])]:
                            touches_cand = True
                            break
                    if not touches_cand:
                        continue
                    rhs_int = math.isinf(r_rhs[i]) or abs(float(r_rhs[i]) - round(float(r_rhs[i]))) <= 1e-11
                    lhs_int = math.isinf(r_lhs[i]) or abs(float(r_lhs[i]) - round(float(r_lhs[i]))) <= 1e-11
                    cont_in_row = 0
                    all_other_int = rhs_int and lhs_int
                    if all_other_int:
                        for k in range(len(cols)):
                            j = int(cols[k])
                            if col_fixed[j]:
                                continue
                            a = float(vals[k])
                            if var_type[j] == VAR_CONTINUOUS:
                                cont_in_row += 1
                                if abs(abs(a) - 1.0) > 1e-11:
                                    all_other_int = False
                                    break
                            elif abs(a - round(a)) > 1e-11:
                                all_other_int = False
                                break
                    if not all_other_int or cont_in_row != 1:
                        for k in range(len(cols)):
                            cand_imp[int(cols[k])] = False

                for j in range(n):
                    if cand_imp[j]:
                        var_type[j] = VAR_INTEGER
                        if not math.isinf(lb[j]):
                            lb[j] = math.ceil(float(lb[j]) - 1e-9)
                        if not math.isinf(ub[j]):
                            ub[j] = math.floor(float(ub[j]) + 1e-9)
                        if lb[j] > ub[j] + p_tol:
                            stats.presolve_time_nanos += time.perf_counter_ns() - t0
                            return PresolveResult(True, None, None, None, None)
                        if lb[j] >= -1e-9 and ub[j] <= 1.0 + 1e-9:
                            var_type[j] = VAR_BINARY
                        tighten_count += 1
                        promoted = True

            if not promoted:
                break

    # 5b. MILP-only Exact GF(2) Parity RREF Fixing (solves linear mod-2 binary equality subsystems)
    if is_milp:
        parity_infeas, obj_offset, fixed_count = _apply_exact_gf2_parity_fixing(
            n,
            m,
            obj,
            lb,
            ub,
            var_type,
            is_semi,
            protected_var,
            col_fixed,
            fixed_val,
            r_cols,
            r_vals,
            r_lhs,
            r_rhs,
            row_active,
            p_tol,
            obj_offset,
            fixed_count,
        )
        if parity_infeas:
            stats.presolve_time_nanos += time.perf_counter_ns() - t0
            return PresolveResult(True, None, None, None, None)

    # 6. MILP-only Exact Symmetry Breaking (duplicate binary cardinality groups + verified block automorphisms)
    raw_packing_orbitopes: list[list[list[int]]] = []
    if is_milp:
        active_r = int(np.sum(row_active))
        active_v = int(n - np.sum(col_fixed))
        if 2 <= active_r <= 5000 and 4 <= active_v <= 10000:
            sym_infeas, obj_offset, fixed_count, raw_packing_orbitopes = _apply_exact_symmetry_breaking(
                n,
                m,
                obj,
                lb,
                ub,
                var_type,
                is_semi,
                protected_var,
                col_fixed,
                fixed_val,
                r_cols,
                r_vals,
                r_lhs,
                r_rhs,
                row_active,
                p_tol,
                obj_offset,
                fixed_count,
            )
            if sym_infeas:
                stats.presolve_time_nanos += time.perf_counter_ns() - t0
                return PresolveResult(True, None, None, None, None)

    # Lightweight post-Step-5b/6 FBBT & fixed-variable cascade (propagates GF(2) and orbitope zeros)
    if fixed_count > fixed_before_post_steps:
        ok_post, obj_offset, fixed_count, tighten_count = _run_post_fix_fbbt_and_strip(
            n, m, obj, lb, ub, var_type, is_semi, protected_var,
            col_fixed, fixed_val, r_cols, r_vals, r_lhs, r_rhs, row_active,
            p_tol, obj_offset, fixed_count, tighten_count,
        )
        if not ok_post:
            stats.presolve_time_nanos += time.perf_counter_ns() - t0
            return PresolveResult(True, None, None, None, None)

    # Compact remaining non-fixed variables
    orig_to_presolved = np.full(n, -1, dtype=np.int32)
    presolved_to_orig_list: list[int] = []
    for j in range(n):
        if not col_fixed[j]:
            orig_to_presolved[j] = len(presolved_to_orig_list)
            presolved_to_orig_list.append(j)
    p_vars = len(presolved_to_orig_list)
    presolved_to_orig = np.array(presolved_to_orig_list, dtype=np.int32)

    p_obj = obj[presolved_to_orig] if p_vars > 0 else np.empty(0, dtype=np.float64)
    p_lb = lb[presolved_to_orig] if p_vars > 0 else np.empty(0, dtype=np.float64)
    p_ub = ub[presolved_to_orig] if p_vars > 0 else np.empty(0, dtype=np.float64)
    p_type = var_type[presolved_to_orig] if p_vars > 0 else np.empty(0, dtype=np.int8)
    p_semi = is_semi[presolved_to_orig] if p_vars > 0 else np.empty(0, dtype=np.bool_)
    if p_vars > 0:
        bin_promo = (p_type == VAR_INTEGER) & (~p_semi) & (p_lb >= -1e-9) & (p_ub <= 1.0 + 1e-9)
        if np.any(bin_promo):
            p_type[bin_promo] = VAR_BINARY
    p_semi_lb = semi_lb[presolved_to_orig] if p_vars > 0 else np.empty(0, dtype=np.float64)
    p_semi_ub = semi_ub[presolved_to_orig] if p_vars > 0 else np.empty(0, dtype=np.float64)
    p_names = [orig.var_names[oj] for oj in presolved_to_orig_list]

    p_row_cols: list[np.ndarray] = []
    p_row_vals: list[np.ndarray] = []
    p_row_lhs_list: list[float] = []
    p_row_rhs_list: list[float] = []
    presolved_row_to_orig_list: list[int] = []

    for i in range(m):
        if not row_active[i]:
            continue
        cols = r_cols[i]
        mapped_cols = orig_to_presolved[cols] if len(cols) > 0 else np.empty(0, dtype=np.int32)
        p_row_cols.append(mapped_cols)
        p_row_vals.append(r_vals[i])
        p_row_lhs_list.append(float(r_lhs[i]))
        p_row_rhs_list.append(float(r_rhs[i]))
        presolved_row_to_orig_list.append(i)

    p_rows = len(p_row_cols)
    p_row_lhs = np.array(p_row_lhs_list, dtype=np.float64)
    p_row_rhs = np.array(p_row_rhs_list, dtype=np.float64)
    presolved_row_to_orig = np.array(presolved_row_to_orig_list, dtype=np.int32)

    p_sos: list[SosConstraint] = []
    for sos in orig.sos_constraints:
        mapped = orig_to_presolved[sos.var_indices].astype(np.int32)
        p_sos.append(SosConstraint(sos.sos_type, sos.forced, sos.binary, mapped))

    presolved_model = MipModel(
        num_vars=p_vars,
        num_rows=p_rows,
        maximize=orig.maximize,
        obj=p_obj,
        obj_offset=obj_offset,
        lb=p_lb,
        ub=p_ub,
        var_type=p_type,
        is_semicont=p_semi,
        semi_lower=p_semi_lb,
        semi_upper=p_semi_ub,
        var_names=p_names,
        row_col_idx=p_row_cols,
        row_val=p_row_vals,
        row_lhs=p_row_lhs,
        row_rhs=p_row_rhs,
        sos_constraints=p_sos,
    )

    post_map = PostsolveMap(
        n,
        p_vars,
        orig_to_presolved,
        presolved_to_orig,
        fixed_val,
        m,
        presolved_row_to_orig,
        np.array(sub_elim_list, dtype=np.int32) if sub_elim_list else None,
        np.array(sub_keep_list, dtype=np.int32) if sub_keep_list else None,
        np.array(sub_alpha_list, dtype=np.float64) if sub_alpha_list else None,
        np.array(sub_beta_list, dtype=np.float64) if sub_beta_list else None,
    )

    has_binary = bool(np.any(presolved_model.var_type == VAR_BINARY)) if p_vars > 0 else False
    conflict_graph = _extract_conflicts(presolved_model, p_tol) if has_binary else ConflictGraph(p_vars)
    vub_map = _extract_vubs(presolved_model) if has_binary else {}

    mapped_orbitopes: list[list[list[int]]] = []
    if raw_packing_orbitopes:
        for raw in raw_packing_orbitopes:
            has_fixed_one = False
            mapped_orb: list[list[int]] = []
            for row in raw:
                m_row: list[int] = []
                for oj in row:
                    if 0 <= oj < n and col_fixed[oj] and fixed_val[oj] > 0.5:
                        has_fixed_one = True
                        break
                    m_row.append(int(orig_to_presolved[oj]) if 0 <= oj < n else -1)
                if has_fixed_one:
                    break
                mapped_orb.append(m_row)
            if not has_fixed_one:
                mapped_orbitopes.append(mapped_orb)

    stats.presolve_rows_after = p_rows
    stats.presolve_cols_after = p_vars
    stats.presolve_fixed_vars = fixed_count
    stats.presolve_bound_tightenings = tighten_count
    stats.presolve_time_nanos += time.perf_counter_ns() - t0

    return PresolveResult(False, presolved_model, post_map, conflict_graph, vub_map, mapped_orbitopes)


def _bnd_key(v: float) -> tuple[int, int | str]:
    if math.isinf(v):
        return (0, -1) if v < 0.0 else (2, 1)
    return (1, _num_key(v))


def _num_key(v: float) -> int | str:
    if abs(v) <= 1e9:
        return int(round(v * 1e9))
    return f"{v:.12e}"


def _run_post_fix_fbbt_and_strip(
    n: int,
    m: int,
    obj: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    var_type: np.ndarray,
    is_semi: np.ndarray,
    protected_var: np.ndarray,
    col_fixed: np.ndarray,
    fixed_val: np.ndarray,
    r_cols: list[np.ndarray],
    r_vals: list[np.ndarray],
    r_lhs: np.ndarray,
    r_rhs: np.ndarray,
    row_active: np.ndarray,
    p_tol: float,
    obj_offset: float,
    fixed_count: int,
    tighten_count: int,
) -> tuple[bool, float, int, int]:
    for _pass in range(3):
        progress = False
        for j in range(n):
            if col_fixed[j]:
                continue
            if var_type[j] != VAR_CONTINUOUS and not is_semi[j]:
                if not math.isinf(lb[j]):
                    cl = math.ceil(float(lb[j]) - 1e-9)
                    if cl > float(lb[j]) + 1e-12:
                        lb[j] = cl
                        tighten_count += 1
                        progress = True
                if not math.isinf(ub[j]):
                    fu = math.floor(float(ub[j]) + 1e-9)
                    if fu < float(ub[j]) - 1e-12:
                        ub[j] = fu
                        tighten_count += 1
                        progress = True
            if lb[j] > ub[j] + p_tol:
                return False, obj_offset, fixed_count, tighten_count
            if (not protected_var[j]) and (not math.isinf(lb[j])) and (not math.isinf(ub[j])) and (ub[j] - lb[j]) <= p_tol:
                fv = 0.5 * (float(lb[j]) + float(ub[j]))
                if var_type[j] != VAR_CONTINUOUS:
                    fv = float(round(fv))
                if fv == -0.0:
                    fv = 0.0
                col_fixed[j] = True
                fixed_val[j] = fv
                lb[j] = fv
                ub[j] = fv
                obj_offset += float(obj[j]) * fv
                obj[j] = 0.0
                fixed_count += 1
                progress = True
        if not _strip_fixed_vars_from_rows(m, col_fixed, fixed_val, r_cols, r_vals, r_lhs, r_rhs, row_active, p_tol):
            return False, obj_offset, fixed_count, tighten_count
        for i in range(m):
            if not row_active[i]:
                continue
            cols = r_cols[i]
            vals = r_vals[i]
            rlen = len(cols)
            if rlen == 0:
                if (not math.isinf(r_lhs[i]) and 0.0 < float(r_lhs[i]) - p_tol) or (
                    not math.isinf(r_rhs[i]) and 0.0 > float(r_rhs[i]) + p_tol
                ):
                    return False, obj_offset, fixed_count, tighten_count
                row_active[i] = False
                continue
            if rlen == 1:
                j = int(cols[0])
                a = float(vals[0])
                if abs(a) <= 1e-13:
                    continue
                if not math.isinf(r_rhs[i]):
                    b = float(r_rhs[i]) / a
                    if a > 0.0:
                        if b < float(ub[j]) - 1e-12:
                            ub[j] = b
                            tighten_count += 1
                            progress = True
                    else:
                        if b > float(lb[j]) + 1e-12:
                            lb[j] = b
                            tighten_count += 1
                            progress = True
                if not math.isinf(r_lhs[i]):
                    b = float(r_lhs[i]) / a
                    if a > 0.0:
                        if b > float(lb[j]) + 1e-12:
                            lb[j] = b
                            tighten_count += 1
                            progress = True
                    else:
                        if b < float(ub[j]) - 1e-12:
                            ub[j] = b
                            tighten_count += 1
                            progress = True
                if lb[j] > ub[j] + p_tol:
                    return False, obj_offset, fixed_count, tighten_count
                row_active[i] = False
                progress = True
                continue
            if rlen > 64:
                continue
            min_act = 0.0
            max_act = 0.0
            inf_min = 0
            inf_max = 0
            inf_min_k = -1
            inf_max_k = -1
            for k in range(rlen):
                j = int(cols[k])
                a = float(vals[k])
                lj = float(lb[j])
                uj = float(ub[j])
                if a > 0.0:
                    if math.isinf(lj):
                        inf_min += 1
                        inf_min_k = k
                    else:
                        min_act += a * lj
                    if math.isinf(uj):
                        inf_max += 1
                        inf_max_k = k
                    else:
                        max_act += a * uj
                else:
                    if math.isinf(uj):
                        inf_min += 1
                        inf_min_k = k
                    else:
                        min_act += a * uj
                    if math.isinf(lj):
                        inf_max += 1
                        inf_max_k = k
                    else:
                        max_act += a * lj
            has_r = not math.isinf(r_rhs[i])
            has_l = not math.isinf(r_lhs[i])
            rhs_i = float(r_rhs[i])
            lhs_i = float(r_lhs[i])
            if inf_min == 0 and has_r and min_act > rhs_i + p_tol * (1.0 + abs(rhs_i)):
                return False, obj_offset, fixed_count, tighten_count
            if inf_max == 0 and has_l and max_act < lhs_i - p_tol * (1.0 + abs(lhs_i)):
                return False, obj_offset, fixed_count, tighten_count
            rhs_red = (not has_r) or (inf_max == 0 and max_act <= rhs_i + p_tol)
            lhs_red = (not has_l) or (inf_min == 0 and min_act >= lhs_i - p_tol)
            if rhs_red and lhs_red:
                row_active[i] = False
                progress = True
                continue
            if inf_min <= 1 and has_r:
                for k in range(rlen):
                    if inf_min == 1 and k != inf_min_k:
                        continue
                    j = int(cols[k])
                    a = float(vals[k])
                    if abs(a) < 1e-10:
                        continue
                    rest_min = (min_act - a * (float(lb[j]) if a > 0.0 else float(ub[j]))) if inf_min == 0 else min_act
                    nb = (rhs_i - rest_min) / a
                    if a > 0.0:
                        if nb < float(ub[j]) - 1e-9 * (1.0 + abs(float(ub[j]))):
                            ub[j] = nb
                            tighten_count += 1
                            progress = True
                            if lb[j] > ub[j] + p_tol:
                                return False, obj_offset, fixed_count, tighten_count
                    else:
                        if nb > float(lb[j]) + 1e-9 * (1.0 + abs(float(lb[j]))):
                            lb[j] = nb
                            tighten_count += 1
                            progress = True
                            if lb[j] > ub[j] + p_tol:
                                return False, obj_offset, fixed_count, tighten_count
            if inf_max <= 1 and has_l:
                for k in range(rlen):
                    if inf_max == 1 and k != inf_max_k:
                        continue
                    j = int(cols[k])
                    a = float(vals[k])
                    if abs(a) < 1e-10:
                        continue
                    rest_max = (max_act - a * (float(ub[j]) if a > 0.0 else float(lb[j]))) if inf_max == 0 else max_act
                    nb = (lhs_i - rest_max) / a
                    if a > 0.0:
                        if nb > float(lb[j]) + 1e-9 * (1.0 + abs(float(lb[j]))):
                            lb[j] = nb
                            tighten_count += 1
                            progress = True
                            if lb[j] > ub[j] + p_tol:
                                return False, obj_offset, fixed_count, tighten_count
                    else:
                        if nb < float(ub[j]) - 1e-9 * (1.0 + abs(float(ub[j]))):
                            ub[j] = nb
                            tighten_count += 1
                            progress = True
                            if lb[j] > ub[j] + p_tol:
                                return False, obj_offset, fixed_count, tighten_count
        if not progress:
            break
    ok_fin = _strip_fixed_vars_from_rows(m, col_fixed, fixed_val, r_cols, r_vals, r_lhs, r_rhs, row_active, p_tol)
    return ok_fin, obj_offset, fixed_count, tighten_count


def _apply_exact_gf2_parity_fixing(
    n: int,
    m: int,
    obj: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    var_type: np.ndarray,
    is_semi: np.ndarray,
    protected_var: np.ndarray,
    col_fixed: np.ndarray,
    fixed_val: np.ndarray,
    r_cols: list[np.ndarray],
    r_vals: list[np.ndarray],
    r_lhs: np.ndarray,
    r_rhs: np.ndarray,
    row_active: np.ndarray,
    p_tol: float,
    obj_offset: float,
    fixed_count: int,
) -> tuple[bool, float, int]:
    """Exact GF(2) Full RREF on binary mod-2 equality subsystems + singleton equality cascade."""
    MAX_EQS = 512
    MAX_VARS = 512

    var_to_local = np.full(n, -1, dtype=np.int32)
    local_to_var: list[int] = []
    eq_rows: list[int] = []
    eq_rhs_par: list[int] = []

    for i in range(m):
        if len(eq_rows) >= MAX_EQS:
            break
        if not row_active[i]:
            continue
        if math.isinf(r_lhs[i]) or math.isinf(r_rhs[i]) or abs(float(r_rhs[i]) - float(r_lhs[i])) > 1e-9:
            continue
        b = 0.5 * (float(r_lhs[i]) + float(r_rhs[i]))
        if abs(b) > 1e12 or abs(b - round(b)) > 1e-9:
            continue
        cols = r_cols[i]
        vals = r_vals[i]
        rlen = len(cols)
        if rlen == 0 or rlen > 200:
            continue

        ok = True
        odd_cnt = 0
        new_vars = 0
        for k in range(rlen):
            j = int(cols[k])
            if col_fixed[j]:
                continue
            a = float(vals[k])
            if var_type[j] == VAR_CONTINUOUS or abs(a) > 1e12 or abs(a - round(a)) > 1e-9:
                ok = False
                break
            ai = int(round(a))
            if ai & 1:
                if (
                    var_type[j] != VAR_BINARY
                    or is_semi[j]
                    or protected_var[j]
                    or lb[j] < -1e-9
                    or ub[j] > 1.0 + 1e-9
                    or (ub[j] - lb[j]) < 0.5
                ):
                    ok = False
                    break
                odd_cnt += 1
                if var_to_local[j] < 0:
                    new_vars += 1
        if not ok:
            continue
        r_par = int(round(b)) & 1
        if odd_cnt == 0:
            if r_par == 1:
                return True, obj_offset, fixed_count
            continue
        if len(local_to_var) + new_vars > MAX_VARS:
            continue
        for k in range(rlen):
            j = int(cols[k])
            if col_fixed[j]:
                continue
            if (int(round(float(vals[k]))) & 1) and var_to_local[j] < 0:
                var_to_local[j] = len(local_to_var)
                local_to_var.append(j)
        eq_rows.append(i)
        eq_rhs_par.append(r_par)

    eq_cnt = len(eq_rows)
    n_loc = len(local_to_var)
    if eq_cnt == 0 or n_loc == 0:
        return False, obj_offset, fixed_count

    mat: list[int] = [0] * eq_cnt
    rhs: list[int] = list(eq_rhs_par)
    for r in range(eq_cnt):
        i = eq_rows[r]
        cols = r_cols[i]
        vals = r_vals[i]
        mask = 0
        for k in range(len(cols)):
            j = int(cols[k])
            if col_fixed[j]:
                continue
            if int(round(float(vals[k]))) & 1:
                mask ^= 1 << int(var_to_local[j])
        mat[r] = mask

    # Full GF(2) Reduced Row Echelon Form (forward + backward elimination)
    piv_row = 0
    for col in range(n_loc):
        if piv_row >= eq_cnt:
            break
        bit = 1 << col
        sel = -1
        for r in range(piv_row, eq_cnt):
            if mat[r] & bit:
                sel = r
                break
        if sel < 0:
            continue
        if sel != piv_row:
            mat[piv_row], mat[sel] = mat[sel], mat[piv_row]
            rhs[piv_row], rhs[sel] = rhs[sel], rhs[piv_row]
        p_row = mat[piv_row]
        p_rhs = rhs[piv_row]
        for r in range(eq_cnt):
            if r != piv_row and (mat[r] & bit):
                mat[r] ^= p_row
                rhs[r] ^= p_rhs
        piv_row += 1

    fixed_any = False
    for r in range(eq_cnt):
        mask = mat[r]
        if mask == 0:
            if rhs[r] == 1:
                return True, obj_offset, fixed_count
        elif (mask & (mask - 1)) == 0:
            lv = mask.bit_length() - 1
            j = local_to_var[lv]
            fv = 1.0 if rhs[r] == 1 else 0.0
            if not col_fixed[j]:
                lb[j] = fv
                ub[j] = fv
                col_fixed[j] = True
                fixed_val[j] = fv
                obj_offset += float(obj[j]) * fv
                obj[j] = 0.0
                fixed_count += 1
                fixed_any = True
            elif abs(float(fixed_val[j]) - fv) > p_tol:
                return True, obj_offset, fixed_count

    if not fixed_any:
        return False, obj_offset, fixed_count

    if not _strip_fixed_vars_from_rows(m, col_fixed, fixed_val, r_cols, r_vals, r_lhs, r_rhs, row_active, p_tol):
        return True, obj_offset, fixed_count

    # Singleton-equality cascade
    for _pass in range(4):
        prog = False
        for i in range(m):
            if not row_active[i]:
                continue
            cols = r_cols[i]
            if len(cols) != 1:
                continue
            if math.isinf(r_lhs[i]) or math.isinf(r_rhs[i]) or abs(float(r_rhs[i]) - float(r_lhs[i])) > 1e-9:
                continue
            j = int(cols[0])
            a = float(r_vals[i][0])
            if abs(a) <= 1e-12:
                continue
            val = 0.5 * (float(r_lhs[i]) + float(r_rhs[i])) / a
            if var_type[j] != VAR_CONTINUOUS:
                rv = round(val)
                if abs(val - rv) > 1e-6:
                    return True, obj_offset, fixed_count
                val = float(rv)
            if val < float(lb[j]) - p_tol or val > float(ub[j]) + p_tol:
                return True, obj_offset, fixed_count
            if (not col_fixed[j]) and (not is_semi[j]) and (not protected_var[j]):
                lb[j] = val
                ub[j] = val
                col_fixed[j] = True
                fixed_val[j] = val
                obj_offset += float(obj[j]) * val
                obj[j] = 0.0
                fixed_count += 1
                row_active[i] = False
                prog = True
        if not prog:
            break
        if not _strip_fixed_vars_from_rows(m, col_fixed, fixed_val, r_cols, r_vals, r_lhs, r_rhs, row_active, p_tol):
            return True, obj_offset, fixed_count

    return False, obj_offset, fixed_count


def _strip_fixed_vars_from_rows(
    m: int,
    col_fixed: np.ndarray,
    fixed_val: np.ndarray,
    r_cols: list[np.ndarray],
    r_vals: list[np.ndarray],
    r_lhs: np.ndarray,
    r_rhs: np.ndarray,
    row_active: np.ndarray,
    p_tol: float,
) -> bool:
    for i in range(m):
        if not row_active[i]:
            continue
        cols = r_cols[i]
        vals = r_vals[i]
        keep_mask = ~col_fixed[cols]
        if bool(np.all(keep_mask)):
            continue
        fixed_mask = ~keep_mask
        shift = float(np.dot(vals[fixed_mask], fixed_val[cols[fixed_mask]]))
        if not math.isinf(r_lhs[i]):
            r_lhs[i] -= shift
        if not math.isinf(r_rhs[i]):
            r_rhs[i] -= shift
        new_cols = np.ascontiguousarray(cols[keep_mask], dtype=np.int32)
        new_vals = np.ascontiguousarray(vals[keep_mask], dtype=np.float64)
        r_cols[i] = new_cols
        r_vals[i] = new_vals
        if len(new_cols) == 0:
            if ((not math.isinf(r_lhs[i])) and r_lhs[i] > p_tol) or (
                (not math.isinf(r_rhs[i])) and r_rhs[i] < -p_tol
            ):
                return False
            row_active[i] = False
    return True


def _apply_exact_symmetry_breaking(
    n: int,
    m: int,
    obj: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    var_type: np.ndarray,
    is_semi: np.ndarray,
    protected_var: np.ndarray,
    col_fixed: np.ndarray,
    fixed_val: np.ndarray,
    r_cols: list[np.ndarray],
    r_vals: list[np.ndarray],
    r_lhs: np.ndarray,
    r_rhs: np.ndarray,
    row_active: np.ndarray,
    p_tol: float,
    obj_offset: float,
    fixed_count: int,
) -> tuple[bool, float, int, list[list[list[int]]]]:
    col_rows: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(m):
        if not row_active[i]:
            continue
        cols = r_cols[i]
        vals = r_vals[i]
        for k in range(len(cols)):
            col_rows[int(cols[k])].append((i, float(vals[k])))

    # 6a. Exact Duplicate Binary Cardinality Row Fixing
    fixed_any_6a = False
    for i in range(m):
        if not row_active[i]:
            continue
        if math.isinf(r_lhs[i]) or math.isinf(r_rhs[i]) or abs(float(r_rhs[i]) - float(r_lhs[i])) > 1e-11:
            continue
        cols = r_cols[i]
        vals = r_vals[i]
        rlen = len(cols)
        if rlen < 2:
            continue
        d_raw = 0.5 * (float(r_lhs[i]) + float(r_rhs[i]))
        d = int(round(d_raw))
        if abs(d_raw - d) > 1e-9 or d < 0 or d > rlen:
            continue

        all_unit_bin = True
        for k in range(rlen):
            j = int(cols[k])
            if (
                col_fixed[j]
                or protected_var[j]
                or is_semi[j]
                or var_type[j] != VAR_BINARY
                or lb[j] < -1e-9
                or ub[j] > 1.0 + 1e-9
                or (ub[j] - lb[j]) < 0.5
                or abs(float(vals[k]) - 1.0) > 1e-11
            ):
                all_unit_bin = False
                break
        if not all_unit_bin:
            continue

        ref = int(cols[0])
        ref_inc = col_rows[ref]
        ref_deg = len(ref_inc)
        ref_obj = float(obj[ref])
        all_exact_dup = True
        for k in range(1, rlen):
            j = int(cols[k])
            if abs(float(obj[j]) - ref_obj) > 1e-12 or len(col_rows[j]) != ref_deg:
                all_exact_dup = False
                break
            j_inc = col_rows[j]
            for t in range(ref_deg):
                if j_inc[t][0] != ref_inc[t][0] or abs(j_inc[t][1] - ref_inc[t][1]) > 1e-12:
                    all_exact_dup = False
                    break
            if not all_exact_dup:
                break
        if not all_exact_dup:
            continue

        for k in range(rlen):
            j = int(cols[k])
            fv = 1.0 if k < d else 0.0
            lb[j] = fv
            ub[j] = fv
            col_fixed[j] = True
            fixed_val[j] = fv
            obj_offset += float(obj[j]) * fv
            obj[j] = 0.0
            fixed_count += 1
        row_active[i] = False
        fixed_any_6a = True

    if fixed_any_6a:
        if not _strip_fixed_vars_from_rows(m, col_fixed, fixed_val, r_cols, r_vals, r_lhs, r_rhs, row_active, p_tol):
            return True, obj_offset, fixed_count, []
        col_rows = [[] for _ in range(n)]
        for i in range(m):
            if not row_active[i]:
                continue
            cols = r_cols[i]
            vals = r_vals[i]
            for k in range(len(cols)):
                col_rows[int(cols[k])].append((i, float(vals[k])))

    # 6b. Exact Multi-Row Symmetric Block Automorphism Detection & Breaking
    row_groups: dict[tuple, list[int]] = defaultdict(list)
    for i in range(m):
        if not row_active[i]:
            continue
        cols = r_cols[i]
        vals = r_vals[i]
        rlen = len(cols)
        if rlen < 2 or rlen > 64:
            continue
        entries = tuple(
            sorted(
                (
                    _num_key(float(vals[k])),
                    int(var_type[int(cols[k])]),
                    _bnd_key(float(lb[int(cols[k])])),
                    _bnd_key(float(ub[int(cols[k])])),
                    _num_key(float(obj[int(cols[k])])),
                )
                for k in range(rlen)
            )
        )
        row_groups[(_bnd_key(float(r_lhs[i])), _bnd_key(float(r_rhs[i])), entries)].append(i)

    cand_groups = [gl for gl in row_groups.values() if 2 <= len(gl) <= 200]
    cand_groups.sort(key=lambda gl: (-len(gl), -len(r_cols[gl[0]]), gl[0]))

    used_vars = np.zeros(n, dtype=np.bool_)
    block_of_var = np.full(n, -1, dtype=np.int32)
    packing_orbitopes: list[list[list[int]]] = []
    fixed_any_6b = False

    def _row_local_sig(r: int, block_vars: set[int]) -> tuple:
        cols = r_cols[r]
        vals = r_vals[r]
        shared_part = tuple(
            sorted((int(cols[p]), _num_key(float(vals[p]))) for p in range(len(cols)) if int(cols[p]) not in block_vars)
        )
        priv_part = tuple(
            sorted(
                (_num_key(float(vals[p])), int(var_type[int(cols[p])]), _num_key(float(obj[int(cols[p])])))
                for p in range(len(cols))
                if int(cols[p]) in block_vars
            )
        )
        return (_bnd_key(float(r_lhs[r])), _bnd_key(float(r_rhs[r])), shared_part, priv_part)

    def _canonical_row_image(r: int, phi: dict[int, int] | None, b0_vars: set[int] | None) -> tuple:
        cols = r_cols[r]
        vals = r_vals[r]
        if phi is not None and b0_vars is not None:
            terms = tuple(
                sorted(
                    (phi[int(cols[p])] if int(cols[p]) in b0_vars else int(cols[p]), _num_key(float(vals[p])))
                    for p in range(len(cols))
                )
            )
        else:
            terms = tuple(sorted((int(cols[p]), _num_key(float(vals[p]))) for p in range(len(cols))))
        return (_bnd_key(float(r_lhs[r])), _bnd_key(float(r_rhs[r])), terms)

    for rlist in cand_groups:
        K = len(rlist)
        if any(not row_active[r] for r in rlist):
            continue
        var_cnt: dict[int, int] = defaultdict(int)
        for r in rlist:
            for c in r_cols[r]:
                var_cnt[int(c)] += 1

        blocks_vars: list[set[int]] = [set() for _ in range(K)]
        blocks_rows: list[set[int]] = [{rlist[bk]} for bk in range(K)]
        touched_block_vars: list[int] = []
        ok = True
        for bk, r in enumerate(rlist):
            for c in r_cols[r]:
                ci = int(c)
                cnt = var_cnt[ci]
                if cnt == 1:
                    if used_vars[ci] or col_fixed[ci] or protected_var[ci] or is_semi[ci]:
                        ok = False
                        break
                    block_of_var[ci] = bk
                    blocks_vars[bk].add(ci)
                    touched_block_vars.append(ci)
                elif cnt != K:
                    ok = False
                    break
            if not ok or not blocks_vars[bk]:
                ok = False
                break

        coupling_rows: set[int] = set()
        if ok:
            changed = True
            while changed and ok:
                changed = False
                touched_rows: set[int] = set()
                for bk in range(K):
                    for v in blocks_vars[bk]:
                        for rr, _ in col_rows[v]:
                            if row_active[rr] and rr not in blocks_rows[bk] and rr not in coupling_rows:
                                touched_rows.add(rr)
                wave_claim: dict[int, int] = {}
                for rr in touched_rows:
                    hit_blocks: set[int] = set()
                    for c in r_cols[rr]:
                        b = int(block_of_var[int(c)])
                        if b >= 0:
                            hit_blocks.add(b)
                    if len(hit_blocks) == K:
                        coupling_rows.add(rr)
                        for b in range(K):
                            blocks_rows[b].discard(rr)
                    elif len(hit_blocks) == 1:
                        bk = next(iter(hit_blocks))
                        blocks_rows[bk].add(rr)
                        for c in r_cols[rr]:
                            ci = int(c)
                            if block_of_var[ci] < 0:
                                in_other = False
                                for r2, _ in col_rows[ci]:
                                    if r2 == rr or not row_active[r2]:
                                        continue
                                    for c2 in r_cols[r2]:
                                        b2 = int(block_of_var[int(c2)])
                                        if b2 >= 0 and b2 != bk:
                                            in_other = True
                                            break
                                    if in_other:
                                        break
                                if not in_other:
                                    prev_claim = wave_claim.get(ci)
                                    if prev_claim is None:
                                        wave_claim[ci] = bk
                                    elif prev_claim != bk:
                                        wave_claim[ci] = -2
                    else:
                        ok = False
                        break
                if ok and wave_claim:
                    for ci, bk in wave_claim.items():
                        if bk < 0:
                            continue
                        if used_vars[ci] or col_fixed[ci] or protected_var[ci] or is_semi[ci]:
                            ok = False
                            break
                        block_of_var[ci] = bk
                        blocks_vars[bk].add(ci)
                        touched_block_vars.append(ci)
                        changed = True

        if ok:
            if len({len(s) for s in blocks_vars}) != 1 or len({len(s) for s in blocks_rows}) != 1:
                ok = False

        row_sig_cache: dict[int, tuple] = {}
        if ok:
            for r in blocks_rows[0]:
                row_sig_cache[r] = _row_local_sig(r, blocks_vars[0])
            b0_rsigs = sorted(row_sig_cache[r] for r in blocks_rows[0])
            for bk in range(1, K):
                bk_sigs = []
                for r in blocks_rows[bk]:
                    rs = _row_local_sig(r, blocks_vars[bk])
                    row_sig_cache[r] = rs
                    bk_sigs.append(rs)
                bk_sigs.sort()
                if bk_sigs != b0_rsigs:
                    ok = False
                    break

        block_var_maps: list[dict[tuple, list[int]]] = []
        if ok:
            for bk in range(K):
                vmap: dict[tuple, list[int]] = defaultdict(list)
                for v in sorted(blocks_vars[bk]):
                    coup = tuple(sorted((rr, _num_key(aa)) for rr, aa in col_rows[v] if rr in coupling_rows))
                    priv = tuple(sorted((row_sig_cache[rr], _num_key(aa)) for rr, aa in col_rows[v] if rr in blocks_rows[bk]))
                    vsig = (
                        int(var_type[v]),
                        _bnd_key(float(lb[v])),
                        _bnd_key(float(ub[v])),
                        _num_key(float(obj[v])),
                        coup,
                        priv,
                    )
                    vmap[vsig].append(v)
                block_var_maps.append(vmap)

            b0_map = block_var_maps[0]
            for bk in range(1, K):
                bm = block_var_maps[bk]
                if len(bm) != len(b0_map) or any(s not in bm or len(bm[s]) != len(vl) for s, vl in b0_map.items()):
                    ok = False
                    break

        if ok:
            b0_map = block_var_maps[0]
            for bk in range(1, K):
                phi: dict[int, int] = {}
                for s, l0 in b0_map.items():
                    lk = block_var_maps[bk][s]
                    for v0, vk in zip(l0, lk):
                        if (
                            var_type[v0] != var_type[vk]
                            or abs(float(obj[v0]) - float(obj[vk])) > 1e-12
                            or (math.isinf(lb[v0]) != math.isinf(lb[vk]))
                            or ((not math.isinf(lb[v0])) and abs(float(lb[v0]) - float(lb[vk])) > 1e-12)
                            or (math.isinf(ub[v0]) != math.isinf(ub[vk]))
                            or ((not math.isinf(ub[v0])) and abs(float(ub[v0]) - float(ub[vk])) > 1e-12)
                        ):
                            ok = False
                            break
                        phi[v0] = vk
                    if not ok:
                        break
                if not ok:
                    break
                exp_imgs = sorted(_canonical_row_image(r0, phi, blocks_vars[0]) for r0 in blocks_rows[0])
                act_imgs = sorted(_canonical_row_image(rk, None, None) for rk in blocks_rows[bk])
                if exp_imgs != act_imgs:
                    ok = False
                    break

        if ok:
            b0_map = block_var_maps[0]
            bin_mat: list[list[int]] = []
            for sk in sorted(b0_map.keys()):
                l0 = b0_map[sk]
                for pos, v0 in enumerate(l0):
                    if var_type[v0] == VAR_BINARY and lb[v0] >= -1e-9 and ub[v0] <= 1.0 + 1e-9 and (ub[v0] - lb[v0]) > 0.5:
                        bin_mat.append([block_var_maps[bk][sk][pos] for bk in range(K)])

            if bin_mat:
                # Case 1: Cardinality equality row sum_{k=0..K-1} x_{r,k} = d (1 <= d <= K-1)
                best_card_mi = -1
                best_card_cr = -1
                best_card_d = -1
                best_card_w = -1.0
                best_card_mid = math.inf

                for mi, row_vars in enumerate(bin_mat):
                    vset = set(row_vars)
                    for cr in coupling_rows:
                        if not row_active[cr] or len(r_cols[cr]) != K:
                            continue
                        if math.isinf(r_lhs[cr]) or math.isinf(r_rhs[cr]) or abs(float(r_rhs[cr]) - float(r_lhs[cr])) > 1e-11:
                            continue
                        d_raw = 0.5 * (float(r_lhs[cr]) + float(r_rhs[cr]))
                        d = int(round(d_raw))
                        if abs(d_raw - d) > 1e-9 or d <= 0 or d >= K:
                            continue
                        cc = r_cols[cr]
                        cv = r_vals[cr]
                        if all((int(cc[t]) in vset) and abs(float(cv[t]) - 1.0) <= 1e-11 for t in range(K)):
                            max_w = 0.0
                            for rr, aa in col_rows[row_vars[0]]:
                                if rr in blocks_rows[0] and abs(aa) > max_w:
                                    max_w = abs(aa)
                            mid_dist = abs(d - 0.5 * K)
                            if max_w > best_card_w + 1e-9 or (
                                abs(max_w - best_card_w) <= 1e-9 and mid_dist < best_card_mid
                            ):
                                best_card_w = max_w
                                best_card_mid = mid_dist
                                best_card_mi = mi
                                best_card_cr = cr
                                best_card_d = d
                            break

                if best_card_mi >= 0:
                    row_vars = bin_mat[best_card_mi]
                    for bk in range(K):
                        j = row_vars[bk]
                        fv = 1.0 if bk < best_card_d else 0.0
                        lb[j] = fv
                        ub[j] = fv
                        col_fixed[j] = True
                        fixed_val[j] = fv
                        obj_offset += float(obj[j]) * fv
                        obj[j] = 0.0
                        fixed_count += 1
                    row_active[best_card_cr] = False
                    fixed_any_6b = True
                    for bk in range(K):
                        for v in blocks_vars[bk]:
                            used_vars[v] = True
                else:
                    # Case 2: Packing/Partitioning Orbitope
                    packed_rows: list[list[int]] = []
                    for row_vars in bin_mat:
                        vset = set(row_vars)
                        is_packed = False
                        for cr in coupling_rows:
                            if not row_active[cr] or math.isinf(r_rhs[cr]) or float(r_rhs[cr]) > 1.0 + 1e-9:
                                continue
                            cc = r_cols[cr]
                            cv = r_vals[cr]
                            if len(cc) < K:
                                continue
                            found_in_row = 0
                            all_non_neg = True
                            for t in range(len(cc)):
                                cj = int(cc[t])
                                val = float(cv[t])
                                if lb[cj] < -1e-9 or val < -1e-12:
                                    all_non_neg = False
                                    break
                                if cj in vset:
                                    if val < 1.0 - 1e-9:
                                        all_non_neg = False
                                        break
                                    found_in_row += 1
                            if all_non_neg and found_in_row == K:
                                is_packed = True
                                break
                        if is_packed:
                            packed_rows.append(row_vars)

                    if len(packed_rows) >= 2:
                        mp = len(packed_rows)
                        for k in range(1, K):
                            for r in range(min(k, mp)):
                                j = packed_rows[r][k]
                                if not col_fixed[j]:
                                    lb[j] = 0.0
                                    ub[j] = 0.0
                                    col_fixed[j] = True
                                    fixed_val[j] = 0.0
                                    obj[j] = 0.0
                                    fixed_count += 1
                                    fixed_any_6b = True
                        packing_orbitopes.append(packed_rows)
                        for bk in range(K):
                            for v in blocks_vars[bk]:
                                used_vars[v] = True

        for v in touched_block_vars:
            block_of_var[v] = -1

    if fixed_any_6b:
        if not _strip_fixed_vars_from_rows(m, col_fixed, fixed_val, r_cols, r_vals, r_lhs, r_rhs, row_active, p_tol):
            return True, obj_offset, fixed_count, []

    return False, obj_offset, fixed_count, packing_orbitopes


def _extract_conflicts(model: MipModel, tol: float) -> ConflictGraph:
    cg = ConflictGraph(model.num_vars)
    for i in range(model.num_rows):
        has_rhs = not math.isinf(model.row_rhs[i])
        has_lhs = not math.isinf(model.row_lhs[i])
        if not has_rhs and not has_lhs:
            continue
        cols = model.row_col_idx[i]
        vals = model.row_val[i]
        if len(cols) < 2 or len(cols) > 60:
            continue
        min_act = 0.0
        max_act = 0.0
        finite_min = has_rhs
        finite_max = has_lhs
        for k in range(len(cols)):
            j = int(cols[k])
            a = float(vals[k])
            lj = float(model.lb[j])
            uj = float(model.ub[j])
            if finite_min:
                if a > 0.0:
                    if math.isinf(lj):
                        finite_min = False
                    else:
                        min_act += a * lj
                else:
                    if math.isinf(uj):
                        finite_min = False
                    else:
                        min_act += a * uj
            if finite_max:
                if a > 0.0:
                    if math.isinf(uj):
                        finite_max = False
                    else:
                        max_act += a * uj
                else:
                    if math.isinf(lj):
                        finite_max = False
                    else:
                        max_act += a * lj
            if not finite_min and not finite_max:
                break
        if not finite_min and not finite_max:
            continue

        rhs_i = float(model.row_rhs[i])
        lhs_i = float(model.row_lhs[i])
        for p in range(len(cols)):
            j1 = int(cols[p])
            if model.var_type[j1] != VAR_BINARY:
                continue
            a1 = float(vals[p])
            l1 = float(model.lb[j1])
            u1 = float(model.ub[j1])
            for q in range(p + 1, len(cols)):
                j2 = int(cols[q])
                if model.var_type[j2] != VAR_BINARY:
                    continue
                a2 = float(vals[q])
                l2 = float(model.lb[j2])
                u2 = float(model.ub[j2])
                for v1 in (0, 1):
                    c1_min = (a1 * (v1 - l1) if a1 > 0.0 else a1 * (v1 - u1)) if finite_min else 0.0
                    c1_max = (a1 * (v1 - u1) if a1 > 0.0 else a1 * (v1 - l1)) if finite_max else 0.0
                    for v2 in (0, 1):
                        conflict = False
                        if finite_min:
                            c2_min = a2 * (v2 - l2) if a2 > 0.0 else a2 * (v2 - u2)
                            if min_act + c1_min + c2_min > rhs_i + tol:
                                conflict = True
                        if (not conflict) and finite_max:
                            c2_max = a2 * (v2 - u2) if a2 > 0.0 else a2 * (v2 - l2)
                            if max_act + c1_max + c2_max < lhs_i - tol:
                                conflict = True
                        if conflict:
                            lit1 = 2 * j1 if v1 == 1 else 2 * j1 + 1
                            lit2 = 2 * j2 if v2 == 1 else 2 * j2 + 1
                            cg.add_conflict(lit1, lit2)
    return cg


def _is_binary_like(model: MipModel, j: int) -> bool:
    vt = int(model.var_type[j])
    if vt == VAR_BINARY:
        return True
    if vt == VAR_INTEGER:
        return float(model.lb[j]) >= -1e-9 and float(model.ub[j]) <= 1.0 + 1e-9
    return False


def _extract_vubs(model: MipModel) -> dict[int, VubInfo]:
    vub_map: dict[int, VubInfo] = {}
    for i in range(model.num_rows):
        cols = model.row_col_idx[i]
        vals = model.row_val[i]
        if len(cols) != 2:
            continue
        j0, j1 = int(cols[0]), int(cols[1])
        a0, a1 = float(vals[0]), float(vals[1])

        b0 = _is_binary_like(model, j0)
        b1 = _is_binary_like(model, j1)
        if not b0 and b1:
            cont_col, bin_col, a_cont, a_bin = j0, j1, a0, a1
        elif not b1 and b0:
            cont_col, bin_col, a_cont, a_bin = j1, j0, a1, a0
        else:
            continue

        if model.lb[cont_col] < -1e-9:
            continue

        if not math.isinf(model.row_rhs[i]) and a_cont > 1e-12 and a_bin < -1e-12:
            coeff = -a_bin / a_cont
            constant = float(model.row_rhs[i]) / a_cont
            if abs(constant) <= 1e-9 and coeff > 0.0:
                prev = vub_map.get(cont_col)
                if prev is None or coeff < prev.coeff:
                    vub_map[cont_col] = VubInfo(bin_col, coeff, 0.0)

        if not math.isinf(model.row_lhs[i]) and a_cont < -1e-12 and a_bin > 1e-12:
            coeff = a_bin / (-a_cont)
            constant = (-float(model.row_lhs[i])) / (-a_cont)
            if abs(constant) <= 1e-9 and coeff > 0.0:
                prev = vub_map.get(cont_col)
                if prev is None or coeff < prev.coeff:
                    vub_map[cont_col] = VubInfo(bin_col, coeff, 0.0)
    return vub_map
