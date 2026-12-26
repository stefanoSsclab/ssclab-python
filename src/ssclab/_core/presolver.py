"""LP/MILP Presolver: FBBT, fixed variable substitution, redundant row removal,
binary coefficient tightening, safe dual fixing, conflict graph, and VUB extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    """Maps between original and presolved variable/row indices."""

    def __init__(
        self,
        orig_num_vars: int,
        presolved_num_vars: int,
        orig_to_presolved: np.ndarray,
        presolved_to_orig: np.ndarray,
        orig_fixed_values: np.ndarray,
        orig_num_rows: int = 0,
        presolved_row_to_orig: np.ndarray | None = None,
    ) -> None:
        self.orig_num_vars = int(orig_num_vars)
        self.presolved_num_vars = int(presolved_num_vars)
        self.orig_to_presolved = np.ascontiguousarray(orig_to_presolved, dtype=np.int32)
        self.presolved_to_orig = np.ascontiguousarray(presolved_to_orig, dtype=np.int32)
        self.orig_fixed_values = np.ascontiguousarray(orig_fixed_values, dtype=np.float64)
        self.orig_num_rows = int(orig_num_rows)
        self.presolved_row_to_orig = presolved_row_to_orig

    def unmap_solution(self, presolved_x: np.ndarray | None) -> np.ndarray:
        from ssclab._core._milp_kernels import unmap_solution_fast

        if presolved_x is None:
            return self.orig_fixed_values.copy()
        px = np.ascontiguousarray(presolved_x, dtype=np.float64)
        return unmap_solution_fast(px, self.orig_to_presolved, self.orig_fixed_values, self.orig_num_vars)


class ConflictGraph:
    """Undirected conflict graph among binary literals: 2*v for (x_v=1), 2*v+1 for (x_v=0)."""

    def __init__(self, num_vars: int) -> None:
        self.num_vars = int(num_vars)
        self._adj: list[list[int] | None] = [None] * (2 * self.num_vars)
        self._edge_count = 0

    def add_conflict(self, lit_a: int, lit_b: int) -> None:
        if lit_a == lit_b or lit_a < 0 or lit_b < 0 or lit_a >= len(self._adj) or lit_b >= len(self._adj):
            return
        self._add_edge(lit_a, lit_b)
        self._add_edge(lit_b, lit_a)

    def _add_edge(self, u: int, v: int) -> None:
        cur = self._adj[u]
        if cur is None:
            self._adj[u] = [v]
            self._edge_count += 1
            return
        if v in cur or len(cur) >= 64:
            return
        cur.append(v)
        self._edge_count += 1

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

    r_cols: list[np.ndarray] = [c.copy() for c in orig.row_col_idx]
    r_vals: list[np.ndarray] = [v.copy() for v in orig.row_val]
    r_lhs_list: list[float] = [float(x) for x in orig.row_lhs]
    r_rhs_list: list[float] = [float(x) for x in orig.row_rhs]

    # Linearize forced binary SOS constraints and protect all SOS variables
    for sos in orig.sos_constraints:
        for v_idx in sos.var_indices:
            v = int(v_idx)
            protected_var[v] = True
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

    col_fixed = np.zeros(n, dtype=np.bool_)
    fixed_val = np.zeros(n, dtype=np.float64)
    fixed_count = 0
    tighten_count = 0

    for _pass in range(10):
        progress = False

        # 1. Integrality & Semicontinuous bound tightening + fixed variable check
        for j in range(n):
            if col_fixed[j]:
                continue
            if is_semi[j]:
                if ub[j] < semi_lb[j] - 1e-9:
                    lb[j] = 0.0
                    ub[j] = 0.0
                    is_semi[j] = False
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

        if not progress:
            break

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
        n, p_vars, orig_to_presolved, presolved_to_orig, fixed_val, m, presolved_row_to_orig
    )

    has_binary = bool(np.any(presolved_model.var_type == VAR_BINARY)) if p_vars > 0 else False
    conflict_graph = _extract_conflicts(presolved_model, p_tol) if has_binary else ConflictGraph(p_vars)
    vub_map = _extract_vubs(presolved_model) if has_binary else {}

    stats.presolve_rows_after = p_rows
    stats.presolve_cols_after = p_vars
    stats.presolve_fixed_vars = fixed_count
    stats.presolve_bound_tightenings = tighten_count
    stats.presolve_time_nanos += time.perf_counter_ns() - t0

    return PresolveResult(False, presolved_model, post_map, conflict_graph, vub_map)


def _extract_conflicts(model: MipModel, tol: float) -> ConflictGraph:
    cg = ConflictGraph(model.num_vars)
    for i in range(model.num_rows):
        if math.isinf(model.row_rhs[i]):
            continue
        cols = model.row_col_idx[i]
        vals = model.row_val[i]
        if len(cols) < 2 or len(cols) > 60:
            continue
        min_act = 0.0
        finite_min = True
        for k in range(len(cols)):
            j = int(cols[k])
            a = float(vals[k])
            if a > 0.0:
                if math.isinf(model.lb[j]):
                    finite_min = False
                    break
                min_act += a * float(model.lb[j])
            else:
                if math.isinf(model.ub[j]):
                    finite_min = False
                    break
                min_act += a * float(model.ub[j])
        if not finite_min:
            continue

        rhs_i = float(model.row_rhs[i])
        for p in range(len(cols)):
            j1 = int(cols[p])
            if model.var_type[j1] != VAR_BINARY:
                continue
            a1 = float(vals[p])
            for q in range(p + 1, len(cols)):
                j2 = int(cols[q])
                if model.var_type[j2] != VAR_BINARY:
                    continue
                a2 = float(vals[q])
                for v1 in (0, 1):
                    c1 = a1 * (v1 - float(model.lb[j1])) if a1 > 0.0 else a1 * (v1 - float(model.ub[j1]))
                    for v2 in (0, 1):
                        c2 = a2 * (v2 - float(model.lb[j2])) if a2 > 0.0 else a2 * (v2 - float(model.ub[j2]))
                        if min_act + c1 + c2 > rhs_i + tol:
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
