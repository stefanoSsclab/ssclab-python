# API Reference

All public symbols can be imported directly from the top-level `ssclab` package:

```python
from ssclab import LP, MILP, Solution, SolutionType, ...
```

## Package Modules

| Section | Main Classes & Symbols |
| --- | --- |
| [LP Solver](lp.md) | `LP` |
| [MILP Solver](milp.md) | `MILP`, `MILPThreadsNumber` |
| [Model & Constraints](model.md) | `LinearObjectiveFunction`, `Constraint`, `ListConstraints`, `Variable`, `SosConstraint`, `SosGroup`, `InternalConstraint`, `PLProblem`, `MipModel` |
| [Solutions](solution.md) | `Solution`, `DualSolution`, `SolutionConstraint`, `JsonSolution` |
| [Configuration & Stats](config.md) | `Epsilons`, `SolverConfig`, `SolverStats`, `BasisSnapshot`, `BasisStatus` |
| [Types & Enums](types.md) | `GoalType`, `ConsType`, `VarType`, `SosType`, `FormatType`, `SolutionType`, `SolutionDetail`, `StrategyProfile`, `Epsilon` |
| [JSON Input](io.md) | `JsonProblem` |
| [Exceptions](exceptions.md) | `LPException`, `ParseException`, `SimplexException`, `SolutionNotAvailableException` |
