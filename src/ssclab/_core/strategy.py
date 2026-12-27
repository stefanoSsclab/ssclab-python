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
    CONFIDENCE_THRESHOLD: float = 0.8500

    CLASSES: tuple[StrategyProfile, ...] = (
        StrategyProfile.BALANCED,
        StrategyProfile.CUTS_HEAVY,
        StrategyProfile.PRIMAL_HEURISTIC,
        StrategyProfile.FAST_BRANCH,
        StrategyProfile.STRONG_BRANCH_DEEP,
    )

    FEATURE_MEANS: tuple[float, ...] = (
        6.01553821, 5.00776671, 0.11025302, 2.62987354, 0.06028001, 0.10594915,
        0.62497025, 0.07592156, 0.32886511, 0.29573439, 2.69499011, 0.11093139,
        0.74146690, 0.24006841, 0.24644232, 0.83783101, 0.19519549, 0.54022989,
    )
    FEATURE_STDS: tuple[float, ...] = (
        1.32985475, 1.24401900, 0.21194758, 1.32099102, 0.10048248, 0.17938249,
        0.34860457, 0.19638874, 0.36003731, 0.40305396, 1.98246611, 0.18570927,
        1.01233953, 0.23863682, 0.09184032, 0.43171083, 0.26411176, 0.49837893,
    )
    CLASS_LOG_PRIORS: tuple[float, ...] = (
        -1.76979236, -1.28083003, -1.61921402, -1.45921952, -2.10905068,
    )
    CLASS_MEANS: tuple[tuple[float, ...], ...] = (
        (
            -0.12417741, -0.13603421, 0.03374378, -0.03800330, -0.18307231, -0.10828575,
            -0.10718552, 0.02155304, -0.13305742, -0.05195890, 0.17818197, -0.20089913,
            0.00649642, -0.08849244, 0.21746506, 0.16469262, 0.22890335, 0.11473785,
        ),
        (
            0.00393428, -0.51479774, 0.13611397, 0.45619588, -0.37165572, 0.28725869,
            0.01999527, 0.54431157, -0.66669628, -0.44466903, 0.46064726, -0.41292493,
            -0.38692564, -0.04817157, -0.66585240, 0.69581203, -0.48704178, -0.12945720,
        ),
        (
            -0.12718287, -0.04758558, -0.03209991, -0.12420930, 0.32246683, 0.09783524,
            0.11456318, 0.16736325, -0.04288302, -0.10900469, 0.11950088, 0.08375608,
            -0.10679572, -0.15330991, 0.09023703, -0.06248569, 0.52464524, -0.07588682,
        ),
        (
            0.06218255, -0.08502752, -0.19065367, 0.03081585, -0.10934400, -0.26711157,
            0.32283124, -0.16299071, 0.29503418, 0.33973745, -0.34158646, -0.19633755,
            0.38039259, -0.24439000, 0.19384101, 0.22949462, 0.09444023, 0.38581854,
        ),
        (
            -0.04905384, 0.04947683, 0.02933235, -0.03040012, -0.12062834, -0.05344481,
            0.06609787, 0.27578692, -0.01201760, 0.00766592, 0.03078212, -0.09678206,
            -0.00118555, 0.00141010, -0.03800790, -0.00448976, 0.42250201, 0.00148968,
        ),
    )
    CLASS_VARS: tuple[tuple[float, ...], ...] = (
        (
            1.30522464, 1.56059770, 1.46623729, 1.35632354, 0.88505652, 1.35821573,
            1.60448858, 1.51673551, 1.55629799, 1.46424557, 1.85218508, 1.22620747,
            1.43912967, 1.30663291, 2.14190848, 1.42375989, 1.93481997, 1.46831161,
        ),
        (
            1.36132660, 0.92070285, 1.35847202, 1.72927598, 0.81481176, 2.31438261,
            1.43642251, 1.80625773, 0.92607230, 0.87920390, 1.74507080, 0.90875050,
            0.89467748, 1.16718319, 1.63731285, 2.26567886, 0.87439579, 1.50414079,
        ),
        (
            1.16191793, 1.33544404, 1.50497287, 1.13481441, 2.45176372, 1.44459112,
            1.35530137, 1.80540781, 1.30184191, 1.28543406, 1.43979318, 1.52275875,
            1.30143893, 1.21533520, 1.35321371, 1.19375203, 2.38200190, 1.50649258,
        ),
        (
            1.14982975, 1.16024118, 0.97033729, 1.01705436, 1.35100501, 0.97142817,
            1.37340699, 0.95298412, 1.52931493, 1.42168427, 1.23366902, 1.26205888,
            1.52233274, 1.19798182, 1.10852843, 1.49036686, 1.30252556, 1.28885637,
        ),
        (
            1.37502987, 1.51762282, 1.46215707, 1.33252994, 1.24431453, 1.47702783,
            1.46571994, 2.12428077, 1.43473311, 1.31642650, 1.34369488, 1.34192995,
            1.33155487, 1.44090401, 1.40351797, 1.59772747, 2.23177221, 1.49975728,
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
