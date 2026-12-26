"""Structural feature extraction (18 features) and zero-dependency Bayesian strategy selector.

1:1 mirror of Java `ModelFeatures`, `FeatureExtractor`, and `BayesianStrategySelector`
(mode=soft, trained_instances=102, confidence_threshold=0.6200).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping
import numpy as np

from ssclab.config import BasisStatus, SolverConfig
from ssclab.model import MipModel, VAR_BINARY, VAR_CONTINUOUS, VAR_INTEGER
from ssclab.types import StrategyProfile
from ssclab._core.dual_simplex import LpResult
from ssclab._core.presolver import ConflictGraph, VubInfo

NUM_FEATURES = 18

FEATURE_NAMES: tuple[str, ...] = (
    "log_num_vars",
    "log_num_rows",
    "density",
    "log_avg_row_len",
    "presolve_var_reduction",
    "presolve_row_reduction",
    "frac_binary",
    "frac_general_int",
    "frac_equality_rows",
    "frac_set_constraint_rows",
    "log_coeff_dynamic_range",
    "vub_density",
    "log_conflict_density",
    "frac_int_vars_fractional",
    "mean_fractionality",
    "log_root_lp_iter_per_row",
    "dual_degeneracy_proxy",
    "pure_integer_obj",
)

_EQ_TOL = 1e-9
_DUAL_DEG_TOL = 1e-7
_MIN_VARIANCE = 1e-4
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def extract_features(
    original_model: MipModel | None,
    presolved_model: MipModel | None,
    conflict_graph: ConflictGraph | None,
    vub_map: Mapping[int, VubInfo] | None,
    presolved_root: LpResult | None,
    config: SolverConfig | None,
) -> np.ndarray:
    """Extract 18 scale-invariant structural and Root-LP features in O(nnz) time."""
    f = np.zeros(NUM_FEATURES, dtype=np.float64)
    if presolved_model is None:
        return f

    n = int(presolved_model.num_vars)
    m = int(presolved_model.num_rows)
    n_orig = int(original_model.num_vars) if original_model is not None else n
    m_orig = int(original_model.num_rows) if original_model is not None else m

    vt = presolved_model.var_type
    n_bin = int(np.count_nonzero(vt == VAR_BINARY)) if n > 0 else 0
    n_int = int(np.count_nonzero(vt == VAR_INTEGER)) if n > 0 else 0

    nnz = 0
    n_eq_rows = 0
    n_set_rows = 0
    min_abs_a = math.inf
    max_abs_a = 0.0

    row_lhs = presolved_model.row_lhs
    row_rhs = presolved_model.row_rhs
    row_col_idx = presolved_model.row_col_idx
    row_val = presolved_model.row_val

    for i in range(m):
        lhs = float(row_lhs[i])
        rhs = float(row_rhs[i])
        has_l = not math.isinf(lhs)
        has_r = not math.isinf(rhs)
        if has_l and has_r and abs(rhs - lhs) <= _EQ_TOL:
            n_eq_rows += 1

        cols = row_col_idx[i]
        vals = row_val[i]
        length = len(cols)
        nnz += length

        if length > 0:
            abs_v = np.abs(vals)
            pos_mask = abs_v > 0.0
            if np.any(pos_mask):
                pos_vals = abs_v[pos_mask]
                r_min = float(pos_vals.min())
                r_max = float(pos_vals.max())
                if r_min < min_abs_a:
                    min_abs_a = r_min
                if r_max > max_abs_a:
                    max_abs_a = r_max

            if (has_l or has_r) and bool(np.all(vt[cols] == VAR_BINARY)) and bool(
                np.all(np.abs(abs_v - 1.0) <= _EQ_TOL)
            ):
                bounds_ok = True
                if has_l and (abs(lhs) > length or abs(lhs - round(lhs)) > _EQ_TOL):
                    bounds_ok = False
                if bounds_ok and has_r and (abs(rhs) > length or abs(rhs - round(rhs)) > _EQ_TOL):
                    bounds_ok = False
                if bounds_ok:
                    n_set_rows += 1

    denom_vars = float(max(1, n))
    denom_rows = float(max(1, m))

    # 0..3: size & density
    f[0] = math.log1p(n)
    f[1] = math.log1p(m)
    f[2] = nnz / max(1.0, float(n) * float(m))
    f[3] = math.log1p(nnz / denom_rows)

    # 4..5: presolve reduction ratios
    f[4] = _clamp(1.0 - (float(n) / max(1, n_orig)), 0.0, 1.0)
    f[5] = _clamp(1.0 - (float(m) / max(1, m_orig)), 0.0, 1.0)

    # 6..7: discrete variable mix
    f[6] = n_bin / denom_vars
    f[7] = n_int / denom_vars

    # 8..9: constraint structure
    f[8] = n_eq_rows / denom_rows
    f[9] = n_set_rows / denom_rows

    # 10: coefficient dynamic range (Big-M / flow proxy)
    if max_abs_a > 0.0 and min_abs_a > 0.0 and math.isfinite(min_abs_a) and math.isfinite(max_abs_a):
        f[10] = _clamp(math.log10(max_abs_a / min_abs_a), 0.0, 12.0)
    else:
        f[10] = 0.0

    # 11..12: VUB & conflict graph densities
    f[11] = (float(len(vub_map)) if vub_map else 0.0) / denom_vars
    conflict_edges = float(conflict_graph.edge_count) if conflict_graph is not None else 0.0
    f[12] = math.log1p(conflict_edges / max(1.0, float(n_bin)))

    # 13..16: Root LP fractionality, iteration effort, and dual degeneracy
    n_discrete = n_bin + n_int
    int_tol = float(config.int_tol) if config is not None else 1e-8
    n_frac = 0
    sum_min_frac = 0.0

    if presolved_root is not None and presolved_root.primal_values is not None and len(presolved_root.primal_values) >= n:
        x = presolved_root.primal_values
        for j in range(n):
            if vt[j] == VAR_CONTINUOUS:
                continue
            v = float(x[j])
            if not math.isfinite(v):
                continue
            frac = v - math.floor(v)
            if int_tol < frac < 1.0 - int_tol:
                n_frac += 1
                sum_min_frac += frac if frac < 1.0 - frac else (1.0 - frac)

    f[13] = float(n_frac) / max(1, n_discrete)
    f[14] = (sum_min_frac / n_frac) if n_frac > 0 else 0.0

    lp_iters = max(0, int(presolved_root.iterations)) if presolved_root is not None else 0
    f[15] = math.log1p(lp_iters / denom_rows)

    dual_deg = 0.0
    if (
        presolved_root is not None
        and presolved_root.basis is not None
        and presolved_root.basis.var_status is not None
        and presolved_root.reduced_costs is not None
    ):
        status = presolved_root.basis.var_status
        rc = presolved_root.reduced_costs
        limit = min(n, len(status), len(rc))
        non_basic = 0
        deg_cnt = 0
        for j in range(limit):
            st = int(status[j])
            if st == BasisStatus.AT_LOWER or st == BasisStatus.AT_UPPER or st == BasisStatus.FREE:
                non_basic += 1
                if abs(float(rc[j])) <= _DUAL_DEG_TOL:
                    deg_cnt += 1
        if non_basic > 0:
            dual_deg = float(deg_cnt) / non_basic
    f[16] = dual_deg

    # 17: pure integer objective indicator
    f[17] = 1.0 if presolved_model.has_pure_integer_objective() else 0.0

    for i in range(NUM_FEATURES):
        if not math.isfinite(float(f[i])):
            f[i] = 0.0
    return f


@dataclass(frozen=True)
class SelectionResult:
    profile: StrategyProfile
    confidence: float
    fell_back_to_balanced: bool


class BayesianStrategySelector:
    """Zero-dependency Gaussian Naive Bayes strategy selector matching Java weights exactly."""

    MODEL_TRAINED: bool = True
    CONFIDENCE_THRESHOLD: float = 0.6200

    CLASSES: tuple[StrategyProfile, ...] = (
        StrategyProfile.BALANCED,
        StrategyProfile.CUTS_HEAVY,
        StrategyProfile.PRIMAL_HEURISTIC,
        StrategyProfile.FAST_BRANCH,
        StrategyProfile.STRONG_BRANCH_DEEP,
    )

    FEATURE_MEANS: tuple[float, ...] = (
        5.99983965, 5.10302019, 0.14768124, 2.67646817, 0.04005029, 0.08464895,
        0.58121164, 0.11702908, 0.33701936, 0.26524100, 2.64809822, 0.08955646,
        0.67121605, 0.27156698, 0.25449355, 0.81889069, 0.21259247, 0.45098039,
    )
    FEATURE_STDS: tuple[float, ...] = (
        1.33969017, 1.27314789, 0.26738225, 1.30976045, 0.08217606, 0.17495089,
        0.36153886, 0.26521672, 0.37953207, 0.38586546, 1.88013641, 0.17578511,
        0.98392850, 0.26474692, 0.09058236, 0.43538559, 0.28892045, 0.49759128,
    )
    CLASS_LOG_PRIORS: tuple[float, ...] = (
        -1.64235258, -1.56600121, -1.59331504, -1.66610623, -1.58296735,
    )
    CLASS_MEANS: tuple[tuple[float, ...], ...] = (
        (
            -0.02427469, -0.04864507, 0.20749520, 0.14340807, -0.15394980, 0.14348327,
            -0.12804954, 0.21077707, -0.23885269, -0.23170672, 0.01444746, 0.00561428,
            -0.13024588, 0.31614203, -0.18871927, 0.19167577, -0.19755547, -0.17755379,
        ),
        (
            -0.05309722, -0.18577819, 0.28477787, 0.40147115, -0.18808801, 0.69667418,
            -0.07295117, 0.39875684, -0.33188239, -0.30010823, 0.11788595, -0.07911301,
            -0.30593479, 0.16556776, -0.16803519, 0.20847804, -0.31180896, -0.24879850,
        ),
        (
            0.08644300, 0.20697508, -0.18732742, -0.25398666, -0.08470388, -0.09525975,
            -0.23400926, 0.18561360, 0.22594786, -0.16239071, 0.18065848, 0.17201561,
            -0.13524692, 0.34856332, 0.01290947, -0.04155847, 0.27198177, -0.17238028,
        ),
        (
            0.01371341, 0.26762772, -0.22452531, -0.23996296, 0.37792734, -0.13429843,
            -0.05777592, 0.08680349, -0.00218934, 0.05733458, 0.13704380, -0.13989620,
            -0.02252555, 0.05097920, -0.18265483, -0.12579323, 0.63952958, 0.16699179,
        ),
        (
            -0.06185315, 0.08585133, -0.07558269, -0.14818746, -0.17679808, 0.08743452,
            -0.09588784, 0.21238178, -0.03484013, -0.16737889, -0.19455531, -0.06805046,
            -0.17201823, 0.29684941, 0.23448177, -0.17350229, 0.24493932, -0.03477577,
        ),
    )
    CLASS_VARS: tuple[tuple[float, ...], ...] = (
        (
            1.15110223, 1.17763438, 1.61054460, 1.40506967, 0.83471881, 1.74223505,
            1.29234486, 1.73424782, 0.96434292, 0.99158887, 0.92080203, 1.14696842,
            1.19840518, 1.78733110, 1.05793747, 1.45421422, 0.98836493, 1.23349166,
        ),
        (
            0.84764161, 1.06165271, 1.31903279, 1.45275784, 0.84089355, 2.76938165,
            1.09230123, 1.57831871, 1.00040454, 0.87038105, 0.78126321, 1.07329027,
            0.91159594, 1.37875563, 1.12194348, 1.18881890, 1.04382385, 1.18907914,
        ),
        (
            0.93526256, 1.04993268, 0.99181517, 1.16907512, 1.04679832, 1.03438549,
            1.10232064, 1.47470678, 1.13826050, 1.08564593, 1.14353085, 1.21085868,
            1.05170738, 1.80799356, 1.28661386, 1.12996848, 1.67426924, 1.23632136,
        ),
        (
            1.08643520, 1.15211198, 0.91422543, 0.91584684, 1.62395750, 0.86388806,
            1.36691034, 1.44934502, 1.21195285, 1.15985842, 1.50282938, 1.00321011,
            1.18588341, 1.09279200, 1.13068838, 1.10718395, 1.94629822, 1.30501573,
        ),
        (
            0.96360476, 1.07617421, 1.03173775, 1.30931217, 0.76443412, 1.55179226,
            1.00739480, 1.24762706, 1.31971874, 0.96856174, 1.16425308, 1.08530129,
            0.95659737, 1.58664271, 1.37789382, 1.35986896, 1.62721971, 1.29193886,
        ),
    )

    @classmethod
    def select(cls, features: np.ndarray | None) -> SelectionResult:
        if not cls.MODEL_TRAINED or features is None or len(features) != NUM_FEATURES:
            return SelectionResult(StrategyProfile.BALANCED, 1.0, True)

        z = [0.0] * NUM_FEATURES
        for j in range(NUM_FEATURES):
            std = cls.FEATURE_STDS[j]
            if not math.isfinite(std) or std <= 1e-12:
                std = 1.0
            val = (float(features[j]) - cls.FEATURE_MEANS[j]) / std
            if not math.isfinite(val):
                val = 0.0
            elif val > 8.0:
                val = 8.0
            elif val < -8.0:
                val = -8.0
            z[j] = val

        num_classes = len(cls.CLASSES)
        log_post = [0.0] * num_classes
        max_lp = -math.inf
        for c in range(num_classes):
            lp = cls.CLASS_LOG_PRIORS[c]
            means = cls.CLASS_MEANS[c]
            vars_ = cls.CLASS_VARS[c]
            for j in range(NUM_FEATURES):
                var = vars_[j] if vars_[j] > _MIN_VARIANCE else _MIN_VARIANCE
                diff = z[j] - means[j]
                lp -= _HALF_LOG_2PI + 0.5 * math.log(var) + 0.5 * (diff * diff) / var
            if not math.isfinite(lp):
                lp = -1e12
            log_post[c] = lp
            if lp > max_lp:
                max_lp = lp

        sum_exp = 0.0
        best_idx = 0
        for c in range(num_classes):
            sum_exp += math.exp(log_post[c] - max_lp)
            if log_post[c] > log_post[best_idx]:
                best_idx = c

        log_norm = max_lp + math.log(max(sum_exp, 1e-300))
        best_prob = math.exp(log_post[best_idx] - log_norm)
        if not math.isfinite(best_prob):
            return SelectionResult(StrategyProfile.BALANCED, 0.0, True)
        if best_prob < cls.CONFIDENCE_THRESHOLD:
            return SelectionResult(StrategyProfile.BALANCED, best_prob, True)
        return SelectionResult(cls.CLASSES[best_idx], best_prob, False)
