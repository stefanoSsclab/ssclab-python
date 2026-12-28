"""Comprehensive API, input-format, tolerance, edge-case, and parallel determinism tests for MILP."""

from __future__ import annotations

import math
from pathlib import Path
import pytest

from ssclab import (
    MILP,
    Constraint,
    ConsType,
    Epsilon,
    FormatType,
    GoalType,
    JsonProblem,
    LinearObjectiveFunction,
    ListConstraints,
    LPException,
    MILPThreadsNumber,
    SimplexException,
    SolutionDetail,
    SolutionNotAvailableException,
    SolutionType,
)

TOL = 1e-6


def test_all_supported_input_formats_and_constructors(tmp_path: Path) -> None:
    """Port of TestMILP2Comprehensive.testAllSixInputFormatsAndConstructors
    (excluding COEFF/SPARSE per scope), covering both hybrid __init__ and from_* factories.
    """
    # max 5*X1 + 8*X2
    # s.t. X1 + X2 <= 6
    #      5*X1 + 9*X2 <= 45
    #      X1, X2 integer >= 0
    # Optimal integer: X1 = 0, X2 = 5 => Obj = 40.0
    expected_obj = 40.0

    # 1. Text String
    text = (
        "max: 5 X1 + 8 X2\n"
        "     X1 + X2 <= 6\n"
        "     5 X1 + 9 X2 <= 45\n"
        "     int X1, X2\n"
    )
    m_text = MILP(text)
    assert m_text.resolve() == SolutionType.OPTIMAL
    assert m_text.get_solution().optimum_value == pytest.approx(expected_obj, abs=TOL)
    assert m_text.goal_type == GoalType.MAX

    m_text_factory = MILP.from_text(text)
    assert m_text_factory.solve() == SolutionType.OPTIMAL
    assert m_text_factory.solution.value == pytest.approx(expected_obj, abs=TOL)

    # 2. Text list[str]
    lines = text.splitlines()
    m_list = MILP(lines)
    assert m_list.resolve() == SolutionType.OPTIMAL
    assert m_list.get_solution().optimum_value == pytest.approx(expected_obj, abs=TOL)

    # 3. Text Path
    tmp_text = tmp_path / "milp_text.lp"
    tmp_text.write_text(text, encoding="utf-8")
    m_path = MILP(tmp_text)
    assert m_path.resolve() == SolutionType.OPTIMAL
    assert m_path.get_solution().optimum_value == pytest.approx(expected_obj, abs=TOL)

    m_file_factory = MILP.from_file(tmp_text)
    assert m_file_factory.resolve() == SolutionType.OPTIMAL
    assert m_file_factory.solution.value == pytest.approx(expected_obj, abs=TOL)

    # 4. Matrix (list[Constraint] and ListConstraints)
    fo = LinearObjectiveFunction([5.0, 8.0], GoalType.MAX)
    cons = [
        Constraint([1.0, 1.0], ConsType.LE, 6.0),
        Constraint([5.0, 9.0], ConsType.LE, 45.0),
        Constraint([1.0, 1.0], ConsType.INT, 0.0),
    ]
    m_mat = MILP(fo, cons)
    assert m_mat.resolve() == SolutionType.OPTIMAL
    assert m_mat.get_solution().optimum_value == pytest.approx(expected_obj, abs=TOL)

    list_cons = ListConstraints()
    for c in cons:
        list_cons.add(c)
    m_list_cons = MILP(fo, list_cons)
    assert m_list_cons.resolve() == SolutionType.OPTIMAL
    assert m_list_cons.get_solution().optimum_value == pytest.approx(expected_obj, abs=TOL)

    m_cons_factory = MILP.from_constraints(fo, list_cons)
    assert m_cons_factory.resolve() == SolutionType.OPTIMAL
    assert m_cons_factory.solution.value == pytest.approx(expected_obj, abs=TOL)

    # 5. JSON
    json_str = """{
      "objective": { "type": "max", "coefficients": { "X1": 5.0, "X2": 8.0 } },
      "constraints": [
        { "coefficients": { "X1": 1.0, "X2": 1.0 }, "relation": "le", "rhs": 6.0 },
        { "coefficients": { "X1": 5.0, "X2": 9.0 }, "relation": "le", "rhs": 45.0 }
      ],
      "variables": { "X1": "integer", "X2": "integer" }
    }"""
    m_json = MILP(JsonProblem(json_str))
    assert m_json.resolve() == SolutionType.OPTIMAL
    assert m_json.get_solution().optimum_value == pytest.approx(expected_obj, abs=TOL)

    m_json_factory = MILP.from_json(json_str)
    assert m_json_factory.resolve() == SolutionType.OPTIMAL
    assert m_json_factory.solution.value == pytest.approx(expected_obj, abs=TOL)

    # 6. MPS (str and Path)
    mps = (
        "NAME          ALL6\n"
        "OBJSENSE\n"
        " MAX\n"
        "ROWS\n"
        " N  OBJ\n"
        " L  C1\n"
        " L  C2\n"
        "COLUMNS\n"
        "    MARK0000  'MARKER'                 'INTORG'\n"
        "    X1        OBJ       5.0       C1        1.0\n"
        "    X1        C2        5.0\n"
        "    X2        OBJ       8.0       C1        1.0\n"
        "    X2        C2        9.0\n"
        "    MARK0001  'MARKER'                 'INTEND'\n"
        "RHS\n"
        "    RHS1      C1        6.0       C2       45.0\n"
        "BOUNDS\n"
        " UI BND       X1       10.0\n"
        " UI BND       X2       10.0\n"
        "ENDATA\n"
    )
    m_mps1 = MILP(mps, FormatType.MPS)
    assert m_mps1.resolve() == SolutionType.OPTIMAL
    assert m_mps1.get_solution().optimum_value == pytest.approx(expected_obj, abs=TOL)

    m_mps_factory = MILP.from_mps(mps)
    assert m_mps_factory.resolve() == SolutionType.OPTIMAL
    assert m_mps_factory.solution.value == pytest.approx(expected_obj, abs=TOL)

    tmp_mps = tmp_path / "milp_mps.mps"
    tmp_mps.write_text(mps, encoding="utf-8")
    m_mps2 = MILP(tmp_mps, FormatType.MPS)
    assert m_mps2.resolve() == SolutionType.OPTIMAL
    assert m_mps2.get_solution().optimum_value == pytest.approx(expected_obj, abs=TOL)

    m_mps_file_factory = MILP.from_mps_file(tmp_mps)
    assert m_mps_file_factory.resolve() == SolutionType.OPTIMAL
    assert m_mps_file_factory.solution.value == pytest.approx(expected_obj, abs=TOL)


def test_json_solution_chaining_and_options() -> None:
    text = (
        "min: 3 X1 + 2 X2\n"
        "     2 X1 + X2 >= 7\n"
        "     X1 + 3 X2 >= 8\n"
        "     int X1\n"
    )

    milp = (
        MILP(text)
        .set_title("Chained MILP")
        .set_epsilon(Epsilon._1E_M10)
        .set_c_epsilon(Epsilon._1E_M8)
        .set_i_epsilon(Epsilon._1E_M8)
        .set_threads_number(MILPThreadsNumber.N_2)
        .set_num_max_iteration_for_single_simplex(500_000)
    )
    status = milp.resolve()
    assert status == SolutionType.OPTIMAL

    assert milp.goal_type == GoalType.MIN
    assert milp.epsilon == Epsilon._1E_M10
    assert milp.c_epsilon == Epsilon._1E_M8
    assert milp.i_epsilon == Epsilon._1E_M8
    assert milp.threads_number == 2
    assert milp.num_max_iteration_for_single_simplex == 500_000

    vals = milp.get_values_solution()
    assert vals[0] == pytest.approx(2.0, abs=TOL)
    assert vals[1] == pytest.approx(3.0, abs=TOL)
    assert milp.get_solution().optimum_value == pytest.approx(12.0, abs=TOL)
    rel = milp.get_relaxed_solution()
    assert rel is not None
    assert rel.optimum_value == pytest.approx(11.4, abs=TOL)

    js = milp.get_solution_as_json(
        SolutionDetail.INCLUDE_META,
        SolutionDetail.INCLUDE_BOUNDS,
        SolutionDetail.INCLUDE_RELAXED,
        SolutionDetail.INCLUDE_CONSTRAINT,
        SolutionDetail.INCLUDE_TYPEVAR,
    ).formatted(True)
    json_str = str(js)
    assert '"status": "optimal"' in json_str
    assert '"relaxedSolution"' in json_str
    assert '"constraints"' in json_str
    assert "Chained MILP" in json_str


def test_feasible_only_and_limits_and_errors() -> None:
    text = (
        "max: 10 X1 + 40 X2 + 30 X3 + 50 X4\n"
        "     5 X1 + 4 X2 + 6 X3 + 3 X4 <= 10\n"
        "     bin X1, X2, X3, X4\n"
    )

    feas_only = MILP(text).set_just_take_feasible_solution(True)
    assert feas_only.just_take_feasible_solution is True
    assert feas_only.resolve() == SolutionType.FEASIBLE
    assert feas_only.get_solution() is not None

    max_simplex_limited = MILP(text).set_num_max_simplex(1)
    assert max_simplex_limited.num_max_simplex == 1
    assert max_simplex_limited.resolve() == SolutionType.MAX_NUM_SIMPLEX

    with pytest.raises(SimplexException):
        MILP(text).set_num_max_iteration_for_single_simplex(0)

    # Pure continuous problem passed to MILP must throw LPException
    pure_lp = "max: X1 + X2\n X1 + X2 <= 5\n"
    with pytest.raises(LPException):
        MILP(pure_lp).resolve()

    # Infeasible MILP
    inf = "max: X1 + X2\n X1 + X2 <= 1\n X1 + X2 >= 3\n bin X1, X2\n"
    m_inf = MILP(inf)
    assert m_inf.resolve() == SolutionType.VUOTUM
    with pytest.raises(SolutionNotAvailableException):
        m_inf.get_solution()

    # Unbounded MILP
    unb = "max: X1 + X2\n X1 - X2 <= 1\n int X1\n"
    m_unb = MILP(unb)
    assert m_unb.resolve() == SolutionType.ILLIMITATUM


def test_free_negative_and_integer_semicontinuous_vars() -> None:
    # Free negative integer variable
    free_neg = (
        "max: X1 + 2 X2\n"
        "     X1 + X2 <= 5\n"
        "     X1 <= -2\n"
        "     X2 <= 4\n"
        "     int X1\n"
    )
    m_free = MILP(free_neg)
    assert m_free.resolve() == SolutionType.OPTIMAL
    assert m_free.get_solution().optimum_value == pytest.approx(6.0, abs=TOL)

    # Integer AND semicontinuous variable: X1 in {0} U [3, 6]
    semi_int = (
        "max: 5 X1 + 4 X2\n"
        "     2 X1 + 3 X2 <= 11\n"
        "     X1 <= 6\n"
        "     3 <= X1\n"
        "     int X1, X2\n"
        "     sec X1\n"
    )
    m_semi_int = MILP(semi_int)
    assert m_semi_int.resolve() == SolutionType.OPTIMAL
    sol = m_semi_int.get_solution()
    x1 = sol.variables[0].value
    x2 = sol.variables[1].value
    assert abs(x1) <= TOL or x1 >= 3.0 - TOL
    assert sol.optimum_value == pytest.approx(25.0, abs=TOL)
    assert 5.0 * x1 + 4.0 * x2 == pytest.approx(sol.optimum_value, abs=TOL)


def test_parallel_determinism() -> None:
    text = (
        "max: 10 X1 + 12 X2 + 7 X3 + 9 X4 + 11 X5 + 6 X6\n"
        "     4 X1 + 5 X2 + 3 X3 + 4 X4 + 5 X5 + 2 X6 <= 14\n"
        "     2 X1 + 3 X2 + 4 X3 + 2 X4 + 3 X5 + 5 X6 <= 11\n"
        "     X1 + X2 + X3 + X4 + X5 + X6 <= 4\n"
        "     int X1, X2, X3, X4, X5, X6\n"
        "     X1 <= 3\n X2 <= 3\n X3 <= 3\n X4 <= 3\n X5 <= 3\n X6 <= 3\n"
    )

    m1 = MILP(text).set_threads_number(MILPThreadsNumber.N_1)
    assert m1.resolve() == SolutionType.OPTIMAL
    opt1 = m1.get_solution().optimum_value

    for tn in (MILPThreadsNumber.N_2, MILPThreadsNumber.N_4, MILPThreadsNumber.N_8):
        mp = MILP(text).set_threads_number(tn)
        assert mp.resolve() == SolutionType.OPTIMAL
        assert mp.get_solution().optimum_value == pytest.approx(opt1, abs=TOL)


def test_best_estimate_cutoff_does_not_wipe_open_tree() -> None:
    """Regression test: popping a cut-off node from Best-Estimate heap must NOT clear bb_heap_."""
    from ssclab._core.branch_and_cut import BranchAndCutSolver
    from ssclab.config import SolverConfig

    # 18-binary multi-knapsack solved with cuts disabled so B&B explores many nodes
    # and repeatedly hits Best-Estimate pops whose parent_bound >= cutoff while better nodes remain open.
    text = (
        "max: 42 X1 + 37 X2 + 51 X3 + 29 X4 + 44 X5 + 33 X6 + 48 X7 + 31 X8 + 39 X9 "
        "+ 46 X10 + 27 X11 + 53 X12 + 35 X13 + 41 X14 + 38 X15 + 45 X16 + 32 X17 + 49 X18\n"
        "     13 X1 + 11 X2 + 17 X3 + 9 X4 + 14 X5 + 10 X6 + 16 X7 + 10 X8 + 12 X9 "
        "+ 15 X10 + 8 X11 + 18 X12 + 11 X13 + 13 X14 + 12 X15 + 15 X16 + 10 X17 + 16 X18 <= 82\n"
        "     9 X1 + 14 X2 + 12 X3 + 11 X4 + 13 X5 + 15 X6 + 10 X7 + 12 X8 + 14 X9 "
        "+ 11 X10 + 13 X11 + 9 X12 + 15 X13 + 12 X14 + 14 X15 + 10 X16 + 13 X17 + 11 X18 <= 78\n"
        "     11 X1 + 10 X2 + 13 X3 + 14 X4 + 9 X5 + 12 X6 + 15 X7 + 13 X8 + 10 X9 "
        "+ 14 X10 + 11 X11 + 12 X12 + 10 X13 + 15 X14 + 11 X15 + 13 X16 + 14 X17 + 9 X18 <= 75\n"
        "     bin X1, X2, X3, X4, X5, X6, X7, X8, X9, X10, X11, X12, X13, X14, X15, X16, X17, X18\n"
    )
    ref_milp = MILP(text).set_threads_number(MILPThreadsNumber.N_1)
    assert ref_milp.resolve() == SolutionType.OPTIMAL
    expected_opt = ref_milp.get_solution().optimum_value

    model = ref_milp._original_problem.to_mip_model(is_milp=True)
    for threads in (1, 4):
        cfg = SolverConfig()
        cfg.num_threads = threads
        cfg.enable_cuts = False
        cfg.enable_dynamic_adaptation = False
        cfg.base_estimate_period = 2  # maximize Best-Estimate pops
        out = BranchAndCutSolver(model, cfg).solve()
        assert out.status == SolutionType.OPTIMUM
        assert out.incumbent_values is not None
        got_opt = model.evaluate_original_objective(out.incumbent_values)
        assert got_opt == pytest.approx(expected_opt, abs=TOL)

