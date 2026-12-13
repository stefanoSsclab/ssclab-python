import json
import math
import numpy as np
import pytest

from ssclab import (
    ConsType,
    DualSolution,
    Epsilon,
    Epsilons,
    GoalType,
    InternalConstraint,
    JsonSolution,
    LPException,
    PLProblem,
    SimplexException,
    Solution,
    SolutionDetail,
    SolutionType,
    SolverConfig,
    SosGroup,
    SosType,
    VarType,
)


def test_solution_type_aliases():
    assert SolutionType.OPTIMAL is SolutionType.OPTIMUM
    assert SolutionType.INFEASIBLE is SolutionType.VUOTUM
    assert SolutionType.UNBOUNDED is SolutionType.ILLIMITATUM
    assert SolutionType.UNLIMITED is SolutionType.ILLIMITATUM
    assert SolutionType.MAX_ITERATIONS is SolutionType.MAX_ITERATIUM


def test_solver_config_from_epsilons():
    eps = Epsilons(epsilon=Epsilon._1E_M10, iepsilon=Epsilon._1E_M8, cepsilon=Epsilon._1E_M8)
    cfg = SolverConfig.from_epsilons(eps, num_threads=4, max_lp_iterations=5000)
    assert cfg.primal_tol == pytest.approx(1e-9)
    assert cfg.dual_tol == pytest.approx(1e-9)
    assert cfg.int_tol == pytest.approx(1e-8)
    assert cfg.feas_check_tol == pytest.approx(1e-6)
    assert cfg.num_threads == 4
    assert cfg.max_lp_iterations == 5000


def test_pl_problem_and_mip_model_conversion():
    pl = PLProblem(num_vars=3, goal_type=GoalType.MAX)
    pl.set_var_name(0, "x1")
    pl.set_var_name(1, "x2")
    pl.set_var_name(2, "x3")
    pl.set_obj_coeff(0, 3.0)
    pl.set_obj_coeff(1, 5.0)
    pl.set_obj_coeff(2, 2.0)

    pl.variables[1].var_type = VarType.BINARY
    pl.variables[2].is_semicont = True
    pl.variables[2].set_lower(2.0)
    pl.variables[2].set_upper(10.0)

    pl.add_constraint(InternalConstraint([1.0, 2.0, 1.0], 10.0, ConsType.LE, name="c1"))
    pl.add_constraint(InternalConstraint([1.0, 0.0, 1.0], 1.0, ConsType.GE, name="c2"))

    pl.configure_free()
    pl.configure_binary()
    pl.configure_semicont()

    mip = pl.to_mip_model(is_milp=True)
    assert mip.maximize is True
    assert np.allclose(mip.obj, [-3.0, -5.0, -2.0])
    assert mip.lb[1] == 0.0 and mip.ub[1] == 1.0
    assert mip.is_semicont[2]
    assert mip.semi_lower[2] == 2.0 and mip.semi_upper[2] == 10.0
    assert mip.lb[2] == 0.0 and mip.ub[2] == 10.0

    cfg = SolverConfig.from_epsilons()
    # Feasible: x1=2, x2=1, x3=0 (semicont at 0) -> c1=4<=10, c2=2>=1
    assert mip.verify_feasibility(np.array([2.0, 1.0, 0.0]), cfg)
    # Feasible: x1=2, x2=1, x3=3 (semicont in [2,10]) -> c1=7<=10, c2=5>=1
    assert mip.verify_feasibility(np.array([2.0, 1.0, 3.0]), cfg)
    # Infeasible semicont: x3=1.0 is in (0, 2)
    assert not mip.verify_feasibility(np.array([2.0, 1.0, 1.0]), cfg)
    # Infeasible binary: x2=0.5
    assert not mip.verify_feasibility(np.array([2.0, 0.5, 0.0]), cfg)
    # Objective evaluation in original MAX sense
    assert mip.evaluate_original_objective(np.array([2.0, 1.0, 3.0])) == pytest.approx(17.0)


def test_sos_verification():
    pl = PLProblem(num_vars=3, goal_type=GoalType.MAX)
    sg = SosGroup(SosType.SOS2_BIN_FORCE)
    for j in range(3):
        pl.set_var_name(j, f"y{j}")
        pl.set_obj_coeff(j, float(j + 1))
        sg.add_var(f"y{j}", j)
    pl.sos_groups.append(sg)

    mip = pl.to_mip_model(is_milp=True)
    cfg = SolverConfig.from_epsilons()
    # Adjacent pair summing to 2.0 -> valid SOS2_BIN_FORCE
    assert mip.verify_feasibility(np.array([1.0, 1.0, 0.0]), cfg)
    assert mip.verify_feasibility(np.array([0.0, 1.0, 1.0]), cfg)
    # Non-adjacent pair -> invalid SOS2
    assert not mip.verify_feasibility(np.array([1.0, 0.0, 1.0]), cfg)
    # Sum != 2 -> invalid forced SOS2
    assert not mip.verify_feasibility(np.array([1.0, 0.0, 0.0]), cfg)


def test_semicont_zero_bound_raises():
    pl = PLProblem(num_vars=1)
    pl.variables[0].is_semicont = True
    pl.variables[0].set_lower(0.0)
    pl.variables[0].set_upper(5.0)
    with pytest.raises(LPException):
        pl.configure_semicont()


def test_solution_dual_and_json():
    pl = PLProblem(num_vars=2, goal_type=GoalType.MAX)
    pl.set_var_name(0, "x1")
    pl.set_var_name(1, "x2")
    pl.set_obj_coeff(0, 3.0)
    pl.set_obj_coeff(1, 2.0)
    pl.add_constraint(InternalConstraint([1.0, 1.0], 4.0, ConsType.LE, name="cap"))
    pl.add_constraint(InternalConstraint([2.0, 1.0], 6.0, ConsType.LE, name="labor"))

    # Optimal primal: x1=2, x2=2, z=10; shadow prices: y_cap=1, y_labor=1; reduced costs: 0, 0
    sol = Solution(SolutionType.OPTIMAL, pl, [2.0, 2.0])
    assert sol.optimum_value == pytest.approx(10.0)
    assert sol.get_variable("x1").value == pytest.approx(2.0)
    assert sol.constraints[0].lhs == pytest.approx(4.0)

    dsol = DualSolution(SolutionType.OPTIMAL, pl, [2.0, 2.0], [1.0, 1.0], [0.0, 0.0])
    assert dsol.optimum_value == pytest.approx(10.0)
    assert dsol.get_shadow_price("cap") == pytest.approx(1.0)
    assert dsol.get_reduced_cost("x2") == pytest.approx(0.0)
    with pytest.raises(SimplexException):
        dsol.get_shadow_price("missing")

    js = JsonSolution(
        meta={"title": "demo", "threads": 1, "iterationsLP": 2, "optimizationDuration": "0.001s"},
        target=GoalType.MAX,
        solution_type=SolutionType.OPTIMAL,
        solutions=[sol],
        dual_solution=dsol,
        details=[
            SolutionDetail.INCLUDE_META,
            SolutionDetail.INCLUDE_BOUNDS,
            SolutionDetail.INCLUDE_CONSTRAINT,
            SolutionDetail.INCLUDE_TYPEVAR,
            SolutionDetail.INCLUDE_DUAL_SOLUTION,
        ],
    ).formatted(True)
    parsed = json.loads(str(js))
    assert parsed["status"] == "optimal"
    assert parsed["objectiveType"] == "max"
    assert parsed["solution"]["objectiveValue"] == pytest.approx(10.0)
    assert parsed["dualSolution"]["objectiveType"] == "min"
    assert parsed["dualSolution"]["objectiveValue"] == pytest.approx(10.0)
