"""Primal, dual, and JSON solution representations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence
import numpy as np

from .exceptions import SimplexException
from .model import PLProblem, Variable
from .types import ConsType, GoalType, SolutionDetail, SolutionType, VarType


@dataclass
class SolutionConstraint:
    """Evaluated LHS vs RHS of a constraint in a primal or dual solution."""

    name: str
    value: float
    rel: ConsType
    rhs: float

    @property
    def lhs(self) -> float:
        return self.value


class Solution:
    """Primal solution returned by LP or MILP."""

    def __init__(
        self,
        solution_type: SolutionType,
        original_problem: PLProblem,
        values: Sequence[float] | np.ndarray | None,
        is_feasible_solution: bool = False,
    ) -> None:
        self.solution_type: SolutionType = solution_type
        self._original_problem: PLProblem = original_problem
        self.is_feasible_solution: bool = bool(is_feasible_solution)
        self._variables: list[Variable] = original_problem.clone_variables()

        if values is not None:
            limit = min(len(self._variables), len(values))
            for i in range(limit):
                v = float(values[i])
                self._variables[i].value = 0.0 if v == 0.0 else v

    @property
    def variables(self) -> list[Variable]:
        return self._variables

    @property
    def values(self) -> np.ndarray:
        return np.array([v.value for v in self._variables], dtype=np.float64)

    @property
    def value(self) -> float:
        z = float(np.dot(self.values, self._original_problem.c))
        return 0.0 if z == 0.0 else z

    @property
    def optimum_value(self) -> float:
        return self.value

    @property
    def constraints(self) -> list[SolutionConstraint]:
        vals = self.values
        result: list[SolutionConstraint] = []
        for idx, ic in enumerate(self._original_problem.constraints):
            lhs = float(np.dot(ic.ai, vals))
            name = ic.name if ic.name is not None else f"constraint{idx + 1}"
            result.append(SolutionConstraint(name=name, value=lhs, rel=ic.rel, rhs=ic.bi))
        return result

    def get_variable(self, name: str) -> Variable:
        for v in self._variables:
            if v.name == name:
                return v
        raise SimplexException(f"Variable not found in solution: {name}")

    def as_dict(self) -> dict[str, float]:
        return {v.name: v.value for v in self._variables}


class DualSolution:
    """Dual solution in the coordinate space of the original primal LP."""

    def __init__(
        self,
        solution_type: SolutionType,
        original_problem: PLProblem,
        primal_values: Sequence[float] | np.ndarray | None,
        shadow_prices: Sequence[float] | np.ndarray | None,
        reduced_costs: Sequence[float] | np.ndarray | None,
    ) -> None:
        self.solution_type: SolutionType = solution_type
        self._original_problem: PLProblem = original_problem

        list_cons = original_problem.constraints
        m = len(list_cons)
        orig_vars = original_problem.variables
        n = len(orig_vars)
        maximize = original_problem.goal_type == GoalType.MAX

        self._shadow_prices = np.zeros(m, dtype=np.float64)
        self._dual_variables: list[Variable] = []
        b_dot_y = 0.0

        for i, ic in enumerate(list_cons):
            yi = (
                float(shadow_prices[i])
                if (shadow_prices is not None and i < len(shadow_prices))
                else 0.0
            )
            if yi == 0.0:
                yi = 0.0
            self._shadow_prices[i] = yi
            b_dot_y += ic.bi * yi

            name = ic.name if (ic.name is not None and ic.name != "") else f"constraint{i + 1}"
            dv = Variable(name=name, var_type=VarType.REAL, value=yi)
            if ic.rel == ConsType.LE:
                if maximize:
                    dv.set_lower(0.0)
                    dv.set_upper(math.inf)
                else:
                    dv.set_lower(-math.inf)
                    dv.set_upper(0.0)
            elif ic.rel == ConsType.GE:
                if maximize:
                    dv.set_lower(-math.inf)
                    dv.set_upper(0.0)
                else:
                    dv.set_lower(0.0)
                    dv.set_upper(math.inf)
            else:
                dv.set_lower(-math.inf)
                dv.set_upper(math.inf)
            dv.configure_free()
            self._dual_variables.append(dv)

        self._reduced_costs = np.zeros(n, dtype=np.float64)
        self._primal_var_names = [v.name for v in orig_vars]
        r_dot_x = 0.0
        for j in range(n):
            rj = (
                float(reduced_costs[j])
                if (reduced_costs is not None and j < len(reduced_costs))
                else 0.0
            )
            if rj == 0.0:
                rj = 0.0
            self._reduced_costs[j] = rj
            xj = (
                float(primal_values[j])
                if (primal_values is not None and j < len(primal_values))
                else 0.0
            )
            r_dot_x += rj * xj

        total_dual_obj = b_dot_y + r_dot_x
        self._dual_optimum_value = 0.0 if total_dual_obj == 0.0 else total_dual_obj

    @property
    def variables(self) -> list[Variable]:
        return self._dual_variables

    @property
    def values(self) -> np.ndarray:
        return self._shadow_prices.copy()

    @property
    def shadow_prices(self) -> np.ndarray:
        return self._shadow_prices.copy()

    @property
    def reduced_costs(self) -> np.ndarray:
        return self._reduced_costs.copy()

    @property
    def value(self) -> float:
        return self._dual_optimum_value

    @property
    def optimum_value(self) -> float:
        return self._dual_optimum_value

    @property
    def primal_variable_names(self) -> list[str]:
        return list(self._primal_var_names)

    def get_shadow_price(self, constraint_name: str) -> float:
        for i, dv in enumerate(self._dual_variables):
            if dv.name == constraint_name:
                return float(self._shadow_prices[i])
        raise SimplexException(f"Constraint not found in dual solution: {constraint_name}")

    def get_reduced_cost(self, var_name: str) -> float:
        for j, name in enumerate(self._primal_var_names):
            if name == var_name:
                return float(self._reduced_costs[j])
        raise SimplexException(f"Variable not found in dual solution: {var_name}")

    @property
    def constraints(self) -> list[SolutionConstraint]:
        orig_vars = self._original_problem.variables
        list_cons = self._original_problem.constraints
        maximize = self._original_problem.goal_type == GoalType.MAX
        dual_cons: list[SolutionConstraint] = []

        for j, pv in enumerate(orig_vars):
            lhs = 0.0
            for i, ic in enumerate(list_cons):
                if j < len(ic.ai):
                    lhs += float(ic.ai[j]) * float(self._shadow_prices[i])
            cj = float(self._original_problem.c[j])
            fin_lb = not math.isinf(pv.lower)
            fin_ub = not math.isinf(pv.upper)

            if not fin_lb and not fin_ub:
                rel = ConsType.EQ
            elif fin_lb and not fin_ub:
                rel = ConsType.GE if maximize else ConsType.LE
            elif not fin_lb and fin_ub:
                rel = ConsType.LE if maximize else ConsType.GE
            else:
                rel = ConsType.EQ

            dual_cons.append(SolutionConstraint(name=pv.name, value=lhs, rel=rel, rhs=cj))
        return dual_cons


_STATUS_TO_JSON = {
    SolutionType.FEASIBLE: "feasible",
    SolutionType.VUOTUM: "infeasible",
    SolutionType.ILLIMITATUM: "unbounded",
    SolutionType.OPTIMUM: "optimal",
    SolutionType.MAX_ITERATIUM: "max_iterations",
    SolutionType.MAX_NUM_SIMPLEX: "max_iterations_B&B",
}


class JsonSolution:
    """JSON representation of an LP or MILP solution (matching Java JsonSolution)."""

    def __init__(
        self,
        meta: dict[str, Any],
        target: GoalType,
        solution_type: SolutionType,
        solutions: Sequence[Solution | None],
        dual_solution: DualSolution | None = None,
        details: Iterable[SolutionDetail] = (),
    ) -> None:
        self._details = set(details)
        self._solution_type = solution_type
        self._is_formatted = False

        target_str = "max" if target == GoalType.MAX else "min"
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        data: dict[str, Any] = {}
        if SolutionDetail.INCLUDE_META in self._details:
            meta_obj: dict[str, Any] = {
                "executionTimestamp": now_utc,
                "problemTitle": meta.get("title"),
            }
            ceps = meta.get("cepsilon")
            if ceps is None:
                meta_obj["cepsilon"] = None
            else:
                meta_obj["epsilon_c"] = str(ceps)

            if len(solutions) == 2:
                meta_obj.update(
                    {
                        "problemDescription": "MILP problem",
                        "library": "SSC Python",
                        "threads": meta.get("threads", 1),
                        "numberOfSimplices": meta.get("numberOfSimplices", 0),
                        "optimizationDuration": str(meta.get("optimizationDuration", "")),
                    }
                )
            else:
                meta_obj.update(
                    {
                        "problemDescription": "LP problem",
                        "library": "SSC Python",
                        "threads": meta.get("threads", 1),
                        "iterations": meta.get("iterationsLP", 0),
                        "optimizationDuration": str(meta.get("optimizationDuration", "")),
                        "averageError": meta.get("averageError", 0.0),
                        "maxError": meta.get("maxError", 0.0),
                    }
                )
            data["meta"] = meta_obj

        data["objectiveType"] = target_str
        data["status"] = _STATUS_TO_JSON.get(solution_type, "Unknown")
        data["solution"] = self._build_primal_section(
            is_relaxed=False, solution=solutions[0] if len(solutions) > 0 else None
        )

        if len(solutions) == 2 and SolutionDetail.INCLUDE_RELAXED in self._details:
            data["relaxedSolution"] = self._build_primal_section(
                is_relaxed=True, solution=solutions[1]
            )

        if SolutionDetail.INCLUDE_DUAL_SOLUTION in self._details:
            dual_target = "min" if target == GoalType.MAX else "max"
            data["dualSolution"] = self._build_dual_section(
                dual_target,
                dual_solution,
                solutions[0] if len(solutions) > 0 else None,
            )

        self._model = data

    def _build_primal_section(self, is_relaxed: bool, solution: Solution | None) -> dict[str, Any]:
        if solution is None or self._solution_type not in (
            SolutionType.OPTIMAL,
            SolutionType.FEASIBLE,
        ):
            return {}

        vars_dict: dict[str, Any] = {}
        for var in solution.variables:
            entry: dict[str, Any] = {"value": var.value}
            if SolutionDetail.INCLUDE_TYPEVAR in self._details:
                entry["type"] = (
                    str(VarType.REAL) if is_relaxed else str(var.var_type)
                )
            if SolutionDetail.INCLUDE_BOUNDS in self._details:
                entry["lower"] = None if math.isinf(var.lower) else var.lower
                entry["upper"] = None if math.isinf(var.upper) else var.upper
            vars_dict[var.name] = entry

        section: dict[str, Any] = {
            "objectiveValue": solution.value,
            "variables": vars_dict,
        }
        if SolutionDetail.INCLUDE_CONSTRAINT in self._details:
            section["constraints"] = [
                {
                    "name": c.name,
                    "lhs": c.value,
                    "rel": str(c.rel),
                    "rhs": c.rhs,
                }
                for c in solution.constraints
            ]
        return section

    def _build_dual_section(
        self,
        dual_target: str,
        dual_solution: DualSolution | None,
        primal_solution: Solution | None,
    ) -> dict[str, Any]:
        if dual_solution is None or self._solution_type != SolutionType.OPTIMAL:
            return {}

        dual_vars: dict[str, Any] = {}
        for var in dual_solution.variables:
            entry: dict[str, Any] = {"value": var.value}
            if SolutionDetail.INCLUDE_TYPEVAR in self._details:
                entry["type"] = str(var.var_type)
            if SolutionDetail.INCLUDE_BOUNDS in self._details:
                entry["lower"] = None if math.isinf(var.lower) else var.lower
                entry["upper"] = None if math.isinf(var.upper) else var.upper
            dual_vars[var.name] = entry

        red_costs = dual_solution.reduced_costs
        names = dual_solution.primal_variable_names
        if not names and primal_solution is not None:
            names = [v.name for v in primal_solution.variables]

        reduced_costs_dict = {
            names[j]: float(red_costs[j]) for j in range(min(len(names), len(red_costs)))
        }

        section: dict[str, Any] = {
            "objectiveType": dual_target,
            "objectiveValue": dual_solution.value,
            "variables": dual_vars,
            "reducedCosts": reduced_costs_dict,
        }
        if SolutionDetail.INCLUDE_CONSTRAINT in self._details:
            section["constraints"] = [
                {
                    "name": c.name,
                    "lhs": c.value,
                    "rel": str(c.rel),
                    "rhs": c.rhs,
                }
                for c in dual_solution.constraints
            ]
        return section

    def formatted(self, is_formatted: bool = True) -> JsonSolution:
        self._is_formatted = bool(is_formatted)
        return self

    def to_dict(self) -> dict[str, Any]:
        return self._model

    def to_json(self) -> str:
        if self._is_formatted:
            return json.dumps(self._model, indent=4)
        return json.dumps(self._model, separators=(",", ":"))

    def save_to_file(self, path: str | Path) -> JsonSolution:
        Path(path).write_text(self.to_json(), encoding="utf-8")
        return self

    def __str__(self) -> str:
        return self.to_json()
