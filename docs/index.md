# SSC-LP for Python (`ssclab`)

High-performance open-source **Linear Programming (LP)** and **Mixed-Integer Linear Programming (MILP)** optimization library for Python, powered by compiled **Cython (`nogil`)** native kernels.

- **Website & User Guide**: [ssclab.org/python](https://www.ssclab.org/python/index.html)
- **User Documentation**: [ssclab.org/python/doc.html](https://www.ssclab.org/python/doc.html)
- **Code Examples**: [ssclab.org/python/esempi.html](https://www.ssclab.org/python/esempi.html)
- **Online LP Solver**: [online.ssclab.org](https://online.ssclab.org/SscOnline/SolverWorld)
- **PyPI**: [pypi.org/project/ssc-lp](https://pypi.org/project/ssc-lp/)
- **Source Code**: [github.com/stefanoSsclab/ssclab-python](https://github.com/stefanoSsclab/ssclab-python)

## Installation

Prebuilt binary wheels are available on PyPI for **Windows, Linux, and macOS** (Python 3.11, 3.12, 3.13, 64-bit) — no C compiler required:

```bash
pip install ssc-lp
```

*(Package name on PyPI: `ssc-lp` &bull; Python import name: `ssclab`)*

## Quick Start

### Linear Programming (`LP`)

```python
from ssclab import LP, SolutionType

problem = """
max:  5 x1 + 4 x2
c1:   6 x1 + 4 x2 <= 24
c2:     x1 + 2 x2 <= 6
c3:   - x1 +   x2 <= 1
               x2 <= 2
"""

lp = LP.from_text(problem)
status = lp.resolve()

if status == SolutionType.OPTIMAL:
    sol = lp.get_solution()
    dual = lp.get_dual_solution()
    print("Optimal value:", sol.optimum_value, sol.as_dict())
    print("Shadow prices:", dual.shadow_prices)
    print("Reduced costs:", dual.reduced_costs)
```

### Mixed-Integer Linear Programming (`MILP`)

```python
from pathlib import Path
from ssclab import MILP, MILPThreadsNumber, SolutionType

milp = MILP.from_mps_file(Path("problem.mps")).set_threads_number(
    MILPThreadsNumber.N_4
)
status = milp.resolve()

if status == SolutionType.OPTIMAL:
    print("Integer optimum :", milp.solution.value)
    print("LP relaxation   :", milp.relaxed_solution.value)
    print("Resolved profile:", milp.last_resolved_profile)
    print("Solver stats    :", milp.stats)
```

## Browse the API

Go to the [API Reference](api/index.md) for the complete documentation of all public classes, methods, enumerations, and exceptions exported by `ssclab`.
