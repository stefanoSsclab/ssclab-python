"""Port of TestDualSolution.java (original-space dual recovery, shadow prices, reduced costs, JSON)."""

import json
import math
import numpy as np
import pytest

from ssclab import (
    ConsType,
    FormatType,
    LP,
    SimplexException,
    SolutionDetail,
    SolutionType,
)

TOL = 1e-6


def test_max_standard_lp_dual_and_shadow_prices():
    lp_text = (
        "max: 3 X1 + 2 X2 + 1 X3\n"
        "resA: X1 + X2 + X3 <= 4\n"
        "resB: 2 X1 + X2 + X3 <= 6\n"
    )
    lp = LP(lp_text)
    assert lp.resolve() == SolutionType.OPTIMUM

    primal = lp.get_solution()
    dual = lp.get_dual_solution()

    assert primal.optimum_value == pytest.approx(10.0, abs=TOL)
    assert dual.optimum_value == pytest.approx(10.0, abs=TOL)
    assert dual.value == pytest.approx(10.0, abs=TOL)
    assert dual.solution_type == SolutionType.OPTIMUM

    y = dual.shadow_prices
    assert np.allclose(y, [1.0, 1.0], atol=TOL)
    assert np.allclose(y, dual.values, atol=TOL)
    assert dual.get_shadow_price("resA") == pytest.approx(1.0, abs=TOL)
    assert dual.get_shadow_price("resB") == pytest.approx(1.0, abs=TOL)

    r = dual.reduced_costs
    assert np.allclose(r, [0.0, 0.0, -1.0], atol=TOL)
    assert dual.get_reduced_cost("X1") == pytest.approx(0.0, abs=TOL)
    assert dual.get_reduced_cost("X2") == pytest.approx(0.0, abs=TOL)
    assert dual.get_reduced_cost("X3") == pytest.approx(-1.0, abs=TOL)

    dual_vars = dual.variables
    assert len(dual_vars) == 2
    assert dual_vars[0].name == "resA"
    assert dual_vars[0].lower == pytest.approx(0.0, abs=TOL)
    assert math.isinf(dual_vars[0].upper) and dual_vars[0].upper > 0
    assert dual_vars[0].value == pytest.approx(1.0, abs=TOL)
    assert dual_vars[1].name == "resB"
    assert dual_vars[1].value == pytest.approx(1.0, abs=TOL)

    dual_cons = dual.constraints
    assert len(dual_cons) == 3
    assert dual_cons[0].name == "X1"
    assert dual_cons[0].value == pytest.approx(3.0, abs=TOL)
    assert dual_cons[0].rhs == pytest.approx(3.0, abs=TOL)
    assert dual_cons[0].rel == ConsType.GE

    assert dual_cons[2].name == "X3"
    assert dual_cons[2].value == pytest.approx(2.0, abs=TOL)
    assert dual_cons[2].rhs == pytest.approx(1.0, abs=TOL)
    assert dual_cons[2].rel == ConsType.GE

    # Sensitivity check: perturb resA RHS by +0.5
    lp_pert = LP(
        "max: 3 X1 + 2 X2 + 1 X3\n"
        "resA: X1 + X2 + X3 <= 4.5\n"
        "resB: 2 X1 + X2 + X3 <= 6\n"
    )
    assert lp_pert.resolve() == SolutionType.OPTIMUM
    assert lp_pert.solution.optimum_value == pytest.approx(
        10.0 + 0.5 * dual.get_shadow_price("resA"), abs=TOL
    )

    with pytest.raises(SimplexException):
        dual.get_shadow_price("nonexistent")
    with pytest.raises(SimplexException):
        dual.get_reduced_cost("nonexistent")


def test_min_mixed_constraints_dual_signs_and_strong_duality():
    lp_text = (
        "min: 4 X1 + 5 X2 + 6 X3\n"
        "c_ge: X1 + X2 >= 5\n"
        "c_le: 2 X1 + X3 <= 10\n"
        "c_eq: X2 + X3 = 4\n"
    )
    lp = LP(lp_text)
    assert lp.resolve() == SolutionType.OPTIMUM

    primal = lp.solution
    dual = lp.dual_solution

    assert primal.optimum_value == pytest.approx(24.0, abs=TOL)
    assert dual.optimum_value == pytest.approx(24.0, abs=TOL)

    assert dual.get_shadow_price("c_ge") == pytest.approx(4.0, abs=TOL)
    assert dual.get_shadow_price("c_le") == pytest.approx(0.0, abs=TOL)
    assert dual.get_shadow_price("c_eq") == pytest.approx(1.0, abs=TOL)

    assert dual.get_reduced_cost("X1") == pytest.approx(0.0, abs=TOL)
    assert dual.get_reduced_cost("X2") == pytest.approx(0.0, abs=TOL)
    assert dual.get_reduced_cost("X3") == pytest.approx(5.0, abs=TOL)

    d_vars = dual.variables
    assert d_vars[0].lower == pytest.approx(0.0, abs=TOL)
    assert math.isinf(d_vars[0].upper)
    assert math.isinf(d_vars[1].lower)
    assert d_vars[1].upper == pytest.approx(0.0, abs=TOL)
    assert math.isinf(d_vars[2].lower) and math.isinf(d_vars[2].upper)


def test_min_active_le_constraint_negative_shadow_price():
    lp = LP(
        "min: 1 X1 + 10 X2\n"
        "c_ge: X1 + X2 >= 5\n"
        "c_le: 2 X1 <= 4\n"
    )
    assert lp.resolve() == SolutionType.OPTIMUM
    assert lp.solution.optimum_value == pytest.approx(32.0, abs=TOL)
    dual = lp.dual_solution
    assert dual.optimum_value == pytest.approx(32.0, abs=TOL)
    assert dual.get_shadow_price("c_ge") == pytest.approx(10.0, abs=TOL)
    assert dual.get_shadow_price("c_le") == pytest.approx(-4.5, abs=TOL)
    assert dual.get_reduced_cost("X1") == pytest.approx(0.0, abs=TOL)
    assert dual.get_reduced_cost("X2") == pytest.approx(0.0, abs=TOL)


def test_bounded_and_free_variables_dual_and_reduced_costs():
    mps = (
        "NAME          BOUNDED_DUAL\n"
        "OBJSENSE\n"
        " MAX\n"
        "ROWS\n"
        " N  OBJ\n"
        " L  C1\n"
        " L  C2\n"
        "COLUMNS\n"
        "    X1        OBJ       5.0       C1        1.0\n"
        "    X1        C2        1.0\n"
        "    X2        OBJ      -3.0       C1        1.0\n"
        "    X3        OBJ       2.0       C1        1.0\n"
        "    X3        C2       -1.0\n"
        "RHS\n"
        "    RHS1      C1        4.0       C2        1.0\n"
        "BOUNDS\n"
        " UP BND       X1        1.0\n"
        " LO BND       X2       -2.0\n"
        " UP BND       X2        5.0\n"
        " FR BND       X3\n"
        "ENDATA\n"
    )
    lp = LP(mps, FormatType.MPS)
    assert lp.resolve() == SolutionType.OPTIMUM

    assert lp.solution.optimum_value == pytest.approx(21.0, abs=TOL)
    dual = lp.dual_solution
    assert dual.optimum_value == pytest.approx(21.0, abs=TOL)
    assert dual.get_shadow_price("C1") == pytest.approx(2.0, abs=TOL)
    assert dual.get_shadow_price("C2") == pytest.approx(0.0, abs=TOL)
    assert dual.get_reduced_cost("X1") == pytest.approx(3.0, abs=TOL)
    assert dual.get_reduced_cost("X2") == pytest.approx(-5.0, abs=TOL)
    assert dual.get_reduced_cost("X3") == pytest.approx(0.0, abs=TOL)


def test_presolve_redundant_and_singleton_rows_original_space_dual():
    lp_text = (
        "max: 10 X1 + 3 X2\n"
        "r_red: X1 + X2 <= 1000\n"
        "r_sing: 2 X1 <= 4\n"
        "r_main: X1 + X2 <= 5\n"
    )
    lp = LP(lp_text)
    assert lp.resolve() == SolutionType.OPTIMUM
    assert lp.solution.optimum_value == pytest.approx(29.0, abs=TOL)

    dual = lp.dual_solution
    assert dual.optimum_value == pytest.approx(29.0, abs=TOL)
    assert dual.get_shadow_price("r_red") == pytest.approx(0.0, abs=TOL)
    assert dual.get_shadow_price("r_sing") == pytest.approx(3.5, abs=TOL)
    assert dual.get_shadow_price("r_main") == pytest.approx(3.0, abs=TOL)
    assert dual.get_reduced_cost("X1") == pytest.approx(0.0, abs=TOL)
    assert dual.get_reduced_cost("X2") == pytest.approx(0.0, abs=TOL)


def test_ill_conditioned_ruiz_scaled_lp_original_space_dual():
    lp_text = (
        "max: 3 X1 + 2 X2\n"
        "c1: 0.0001 X1 + 0.0001 X2 <= 0.0004\n"
        "c2: 10000 X1 + 5000 X2 <= 30000\n"
    )
    lp = LP(lp_text)
    assert lp.resolve() == SolutionType.OPTIMUM
    assert lp.solution.optimum_value == pytest.approx(10.0, abs=1e-5)

    dual = lp.dual_solution
    assert dual.optimum_value == pytest.approx(10.0, abs=1e-5)
    assert dual.get_shadow_price("c1") == pytest.approx(10000.0, abs=1e-2)
    assert dual.get_shadow_price("c2") == pytest.approx(0.0002, abs=1e-8)
    assert dual.get_reduced_cost("X1") == pytest.approx(0.0, abs=1e-5)
    assert dual.get_reduced_cost("X2") == pytest.approx(0.0, abs=1e-5)


def test_non_optimal_states_throw_simplex_exception():
    lp_infeas = LP("min: X1 + X2\nX1 + X2 >= 10\nX1 + X2 <= 5\n")
    assert lp_infeas.resolve() == SolutionType.VUOTUM
    with pytest.raises(SimplexException):
        lp_infeas.get_dual_solution()

    lp_unb = LP("max: X1 + X2\nX1 - X2 <= 5\n")
    assert lp_unb.resolve() == SolutionType.ILLIMITATUM
    with pytest.raises(SimplexException):
        lp_unb.get_dual_solution()

    lp_feas = LP("max: 3 X1 + 2 X2\nX1 + X2 <= 4\n2 X1 + X2 <= 6\n").set_just_take_feasible_solution(True)
    assert lp_feas.resolve() == SolutionType.FEASIBLE
    with pytest.raises(SimplexException):
        lp_feas.get_dual_solution()


def test_json_output_with_include_dual_solution_and_backward_compatibility():
    lp_text = (
        "max: 3 X1 + 2 X2 + 1 X3\n"
        "resA: X1 + X2 + X3 <= 4\n"
        "resB: 2 X1 + X2 + X3 <= 6\n"
    )
    lp = LP(lp_text).set_title("Dual JSON Test")
    assert lp.resolve() == SolutionType.OPTIMUM

    # 1. Without INCLUDE_DUAL_SOLUTION
    obj_default = lp.get_solution_as_json(SolutionDetail.INCLUDE_BOUNDS).to_dict()
    assert "dualSolution" not in obj_default

    # 2. With INCLUDE_DUAL_SOLUTION only
    obj_dual_only = lp.get_solution_as_json(SolutionDetail.INCLUDE_DUAL_SOLUTION).to_dict()
    assert "dualSolution" in obj_dual_only
    dual_obj = obj_dual_only["dualSolution"]
    assert dual_obj["objectiveType"] == "min"
    assert dual_obj["objectiveValue"] == pytest.approx(10.0, abs=TOL)
    assert dual_obj["variables"]["resA"]["value"] == pytest.approx(1.0, abs=TOL)
    assert dual_obj["variables"]["resB"]["value"] == pytest.approx(1.0, abs=TOL)
    assert "lower" not in dual_obj["variables"]["resA"]
    assert "constraints" not in dual_obj
    assert dual_obj["reducedCosts"]["X1"] == pytest.approx(0.0, abs=TOL)
    assert dual_obj["reducedCosts"]["X2"] == pytest.approx(0.0, abs=TOL)
    assert dual_obj["reducedCosts"]["X3"] == pytest.approx(-1.0, abs=TOL)

    # 3. With ALL details
    js_full = lp.get_solution_as_json(
        SolutionDetail.INCLUDE_META,
        SolutionDetail.INCLUDE_BOUNDS,
        SolutionDetail.INCLUDE_TYPEVAR,
        SolutionDetail.INCLUDE_CONSTRAINT,
        SolutionDetail.INCLUDE_DUAL_SOLUTION,
    ).formatted(True)
    parsed = json.loads(str(js_full))
    assert parsed["objectiveType"] == "max"
    assert parsed["status"] == "optimal"
    assert "meta" in parsed
    d_obj = parsed["dualSolution"]
    assert d_obj["objectiveType"] == "min"
    assert d_obj["objectiveValue"] == pytest.approx(10.0, abs=TOL)
    res_a = d_obj["variables"]["resA"]
    assert res_a["value"] == pytest.approx(1.0, abs=TOL)
    assert res_a["type"] == "continuous"
    assert res_a["lower"] == pytest.approx(0.0, abs=TOL)
    assert res_a["upper"] is None
    assert len(d_obj["constraints"]) == 3
    assert d_obj["constraints"][0]["name"] == "X1"
    assert d_obj["constraints"][0]["lhs"] == pytest.approx(3.0, abs=TOL)
    assert d_obj["constraints"][0]["rel"] == "ge"
    assert d_obj["constraints"][0]["rhs"] == pytest.approx(3.0, abs=TOL)

    # 4. MIN problem JSON
    lp_min = LP("min: 1 X1 + 10 X2\nc_ge: X1 + X2 >= 5\nc_le: 2 X1 <= 4\n")
    assert lp_min.resolve() == SolutionType.OPTIMUM
    min_root = lp_min.get_solution_as_json(
        SolutionDetail.INCLUDE_DUAL_SOLUTION, SolutionDetail.INCLUDE_BOUNDS
    ).to_dict()
    assert min_root["objectiveType"] == "min"
    assert min_root["dualSolution"]["objectiveType"] == "max"
    assert min_root["dualSolution"]["objectiveValue"] == pytest.approx(32.0, abs=TOL)
    c_le_var = min_root["dualSolution"]["variables"]["c_le"]
    assert c_le_var["value"] == pytest.approx(-4.5, abs=TOL)
    assert c_le_var["lower"] is None
    assert c_le_var["upper"] == pytest.approx(0.0, abs=TOL)

    # 5. Infeasible problem JSON
    lp_inf = LP("min: X1 + X2\nX1 + X2 >= 10\nX1 + X2 <= 5\n")
    assert lp_inf.resolve() == SolutionType.VUOTUM
    inf_root = lp_inf.get_solution_as_json(SolutionDetail.INCLUDE_DUAL_SOLUTION).to_dict()
    assert inf_root["status"] == "infeasible"
    assert inf_root["dualSolution"] == {}
