# ssclab (Python + Cython)

Porting nativo in **Python + Cython (`nogil`)** del motore di ottimizzazione **LP** e **MILP** della libreria Java `ssclab`.

## Architettura

- **Kernel Cython compilati (`src/ssclab/_core/`, `nogil`)**:
  - `sparse_matrix.pyx`: matrice sparsa CSR+CSC dinamica per aggiunta/troncamento tagli.
  - `sparse_lu.pyx`: fattorizzazione LU sparsa (Markowitz, singleton peeling, threshold pivoting, aggiornamenti PFI eta, `ftran`/`btran`).
  - `dual_simplex.pyx`: Revised Dual Simplex a variabili limitate (DSE Forrest-Goldfarb, Harris two-pass, BFRT, Dual Phase 1 Maros, perturbazione anti-degenerazione, warm-start, hot-LU, strong-branch probe).
  - `cut_manager.pyx`: tagli GMI, MIR, Lifted Knapsack Cover (DP lifting), Clique e Flow Cover con normalizzazione L2 e filtro di parallelismo.
  - `_milp_kernels.pyx`: verifica ammissibilità CSR, rounding (nearest + lock-guided), unmapping, snapping e raccolta/scoring candidati branching in C `nogil`.
- **Livello solver Python**:
  - `presolver.py`: FBBT, fissaggio duale, rimozione righe ridondanti, conflict graph e VUB.
  - `lp_solver.py`: presolve, equilibratura Ruiz, recupero soluzione duale nello spazio originale.
  - `branch_and_cut.py`, `branching.py`, `heuristics.py`, `node_queue.py`: Branch-and-Cut single e multi-thread (`ThreadPoolExecutor` con rilascio GIL), SOS1/SOS2, variabili semicontinue, euristiche (Rounding, Diving, Feasibility Pump), polishing LP.
- **Parser & Facade pubblica**:
  - Formati supportati: **Text** (inclusi doppi vincoli ed espressioni `[expr]`), **MPS** (inclusi `OBJSENSE`, `RANGES`, `BOUNDS`, `INTORG/INTEND`, `SOS`), **JSON** (`JsonProblem`) e **Matrice/Vincoli** (`LinearObjectiveFunction` + `Constraint` / `ListConstraints`).
  - Classi principali: `LP`, `MILP`, `MILPThreadsNumber`, `Solution`, `DualSolution`, `JsonSolution`.

## Installazione

```bash
pip install ssc-lp
```

## Build e installazione locale (sviluppo)

Requisiti: Python >= 3.11 (64-bit) e compilatore C (su Windows: Visual Studio 2022 MSVC x64).

```powershell
# Compilazione estensioni Cython in-place (sviluppo)
.\.venv\Scripts\python.exe setup.py build_ext --inplace

# Esecuzione suite di test completa
.\.venv\Scripts\pytest.exe -v

# Creazione pacchetto wheel (.whl)
.\.venv\Scripts\python.exe setup.py bdist_wheel
```

## Esempi rapidi

### 1. Programmazione Lineare (`LP`) con soluzione duale e JSON

```python
from ssclab import LP, SolutionDetail, SolutionType

problem = """
max: 5 x1 + 4 x2
     6 x1 + 4 x2 <= 24
       x1 + 2 x2 <= 6
     - x1 +   x2 <= 1
              x2 <= 2
"""

lp = LP.from_text(problem)  # equivalente a LP(problem)
status = lp.resolve()       # alias: lp.solve()

if status == SolutionType.OPTIMAL:
    sol = lp.get_solution()
    dual = lp.get_dual_solution()
    print("Ottimo:", sol.optimum_value, sol.as_dict())
    print("Prezzi ombra:", dual.shadow_prices)
    print("Costi ridotti:", dual.reduced_costs)
    print(lp.get_solution_as_json(
        SolutionDetail.INCLUDE_META,
        SolutionDetail.INCLUDE_CONSTRAINT,
        SolutionDetail.INCLUDE_DUAL_SOLUTION,
    ).formatted(True))
```

### 2. Programmazione Lineare Mista Intera (`MILP`) multi-thread da file MPS

```python
from pathlib import Path
from ssclab import MILP, FormatType, MILPThreadsNumber, SolutionType

milp = (
    MILP.from_mps_file(Path("problema.mps"))  # equivalente a MILP(Path("problema.mps"), FormatType.MPS)
    .set_threads_number(MILPThreadsNumber.N_4)
)
status = milp.resolve()

if status == SolutionType.OPTIMAL:
    print("Ottimo intero:", milp.solution.value)
    print("Ottimo rilassato:", milp.relaxed_solution.value)
    print("Statistiche:", milp.stats)
```

### 3. Costruzione programmatica (Matrice / Vincoli) con SOS2

```python
import math
from ssclab import Constraint, ConsType, GoalType, LinearObjectiveFunction, ListConstraints, MILP

fo = LinearObjectiveFunction([10, 1, 10], GoalType.MAX)
lc = ListConstraints()
lc.add(Constraint([1, 1, 1], ConsType.LE, 10))
lc.add(Constraint([5, 5, 5], ConsType.UPPER, math.nan))
lc.add(Constraint([3, 1, 2], ConsType.SOS2, math.nan))  # ordine personalizzato (X2, X3, X1)

milp = MILP.from_constraints(fo, lc)
milp.resolve()
print("Ottimo:", milp.solution.value)  # 100.0
```
