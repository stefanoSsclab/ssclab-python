# SSC-LP for Python (`ssclab`)

High-performance open-source **Linear Programming (LP)** and **Mixed-Integer Linear Programming (MILP)** optimization library for Python, powered by compiled **Cython (`nogil`)** native kernels.

- **Website & User Guide**: https://www.ssclab.org/python/index.html
- **Documentation**: https://www.ssclab.org/python/doc.html
- **Code Examples**: https://www.ssclab.org/python/esempi.html
- **Online LP Solver**: https://online.ssclab.org/SscOnline/SolverWorld
- **PyPI**: https://pypi.org/project/ssc-lp/

## Installation

Prebuilt binary wheels are available on PyPI for **Windows, Linux, and macOS** (Python 3.11, 3.12, 3.13, 64-bit) — no C compiler required:

```bash
pip install ssc-lp
```

*(Package name on PyPI: `ssc-lp` &bull; Python import name: `ssclab`)*

## Key Features

- **Compiled Cython (`nogil`) Core**: Sparse CSR/CSC matrix engine, Sparse Markowitz LU factorization, Revised Dual Simplex, Cutting Plane separation, and Branch-and-Cut hot-path kernels compiled to native C machine code with only `numpy` as a runtime dependency.
- **LP & Exact Dual Solutions**: Presolve, automatic scaling, and original-space dual recovery (shadow prices, reduced costs, dual constraints, and strong duality).
- **Full MILP Branch-and-Cut**: Integer, binary, semi-continuous (`sec`), semi-integer, and all 8 **Special Ordered Sets (`SOS1` / `SOS2`)** variants, with cutting planes, primal heuristics, LP relaxation access, true multi-core parallelism (`MILPThreadsNumber`), **automatic Bayesian strategy selection (`StrategyProfile.AUTO` by default)**, and **online dynamic Branch-and-Cut adaptation** in native C++17 `nogil` (adaptive rounding, EMA-throttled tree cuts, and gap-aware Best-Bound/Best-Estimate balance, with zero extra runtime dependencies and untouched numerical tolerances).
- **4 Input Formats**:
  - **Text** (algebraic syntax with double constraints `a <= expr <= b`, bracketed math expressions `[...]`, inline bounds, and wildcards `x*` / `ALL`)
  - **JSON** (`JsonProblem` / Python `dict` / `.json` file)
  - **Matrix** (`LinearObjectiveFunction`, `Constraint`, `ListConstraints`)
  - **MPS** (fixed & free-field, `OBJSENSE`, `RANGES`, `BOUNDS`, `INTORG/INTEND`, `SOS`)
- **Structured JSON Output**: Export primal, dual (`INCLUDE_DUAL_SOLUTION`), and relaxed (`INCLUDE_RELAXED`) solutions via `JsonSolution`.

## Quick Examples

### 1. Linear Programming (`LP`) with Dual Solution and JSON Output

```python
from ssclab import LP, SolutionDetail, SolutionType

problem = """
max:  5 x1 + 4 x2
c1:   6 x1 + 4 x2 <= 24
c2:     x1 + 2 x2 <= 6
c3:   - x1 +   x2 <= 1
               x2 <= 2
"""

lp = LP.from_text(problem)  # equivalent to LP(problem)
status = lp.resolve()       # alias: lp.solve()

if status == SolutionType.OPTIMAL:
    sol = lp.get_solution()
    dual = lp.get_dual_solution()
    print("Optimal value:", sol.optimum_value, sol.as_dict())
    print("Shadow prices:", dual.shadow_prices)
    print("Reduced costs:", dual.reduced_costs)
    print(
        lp.get_solution_as_json(
            SolutionDetail.INCLUDE_META,
            SolutionDetail.INCLUDE_CONSTRAINT,
            SolutionDetail.INCLUDE_DUAL_SOLUTION,
        ).formatted(True)
    )
```

### 2. Multi-Threaded Mixed-Integer Linear Programming (`MILP`) with `StrategyProfile`

```python
from pathlib import Path
from ssclab import MILP, MILPThreadsNumber, SolutionType, StrategyProfile

# StrategyProfile.AUTO and online dynamic adaptation are enabled by default
milp = (
    MILP.from_mps_file(Path("problem.mps"))
    .set_threads_number(MILPThreadsNumber.N_4)
    # Optional manual override: BALANCED, CUTS_HEAVY, PRIMAL_HEURISTIC, FAST_BRANCH, STRONG_BRANCH_DEEP
    # .set_strategy_profile(StrategyProfile.CUTS_HEAVY)
    # .set_dynamic_adaptation(True)
)
status = milp.resolve()

if status == SolutionType.OPTIMAL:
    print("Integer optimum :", milp.solution.value)
    print("LP relaxation   :", milp.relaxed_solution.value)
    print("Resolved profile:", milp.last_resolved_profile)
    print("Solver stats    :", milp.stats)
```

### 3. Programmatic Matrix Format with Custom-Ordered `SOS2`

```python
import math
from ssclab import (
    MILP,
    Constraint,
    ConsType,
    GoalType,
    LinearObjectiveFunction,
    ListConstraints,
)

fo = LinearObjectiveFunction([10, 1, 10], GoalType.MAX)
lc = ListConstraints()
lc.add(Constraint([1, 1, 1], ConsType.LE, 10))
lc.add(Constraint([5, 5, 5], ConsType.UPPER, math.nan))
lc.add(Constraint([3, 1, 2], ConsType.SOS2, math.nan))  # custom adjacency order: X2, X3, X1

milp = MILP.from_constraints(fo, lc)
milp.resolve()
print("Optimal value:", milp.solution.value)  # 100.0
```

## Building from Source (Development)

Requirements: Python >= 3.11 (64-bit) and a C compiler (MSVC 2022 on Windows, GCC on Linux, Clang on macOS).

```bash
git clone https://github.com/stefanoSsclab/ssclab-python.git
cd ssclab-python
pip install -e ".[dev]"
python setup.py build_ext --inplace
pytest -v
```

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for details.
