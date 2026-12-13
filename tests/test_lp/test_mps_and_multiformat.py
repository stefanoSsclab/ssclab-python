"""Port of TestMPSValidation.java, TestMPSAdvancedFeatures.java, TestMultiFormatEquivalence.java."""

import pytest

from ssclab import (
    ConsType,
    Constraint,
    FormatType,
    GoalType,
    JsonProblem,
    LP,
    LPException,
    LinearObjectiveFunction,
    SolutionDetail,
    SolutionType,
)

TOL = 1e-6


def test_mps_continuous_and_maximize():
    mps_min = (
        "NAME          SIMPLE_LP\n"
        "ROWS\n"
        " N  COST\n"
        " G  C1\n"
        " L  C2\n"
        "COLUMNS\n"
        "    X1        COST      2.0       C1        1.0\n"
        "    X1        C2        1.0\n"
        "    X2        COST      3.0       C1        2.0\n"
        "    X2        C2        1.0\n"
        "RHS\n"
        "    RHS1      C1        4.0       C2        6.0\n"
        "BOUNDS\n"
        " UP BND       X1        5.0\n"
        " UP BND       X2        5.0\n"
        "ENDATA\n"
    )
    lp = LP(mps_min, FormatType.MPS)
    assert lp.resolve() == SolutionType.OPTIMAL
    assert lp.solution.optimum_value == pytest.approx(6.0, abs=TOL)

    mps_max = (
        "NAME          MAX_LP\n"
        "OBJSENSE\n"
        " MAX\n"
        "ROWS\n"
        " N  PROFIT\n"
        " L  LIMIT\n"
        "COLUMNS\n"
        "    X1        PROFIT    5.0       LIMIT     1.0\n"
        "    X2        PROFIT    4.0       LIMIT     2.0\n"
        "RHS\n"
        "    RHS1      LIMIT     10.0\n"
        "BOUNDS\n"
        " UP BND       X1        8.0\n"
        " UP BND       X2        8.0\n"
        "ENDATA\n"
    )
    lp2 = LP(mps_max, FormatType.MPS)
    assert lp2.resolve() == SolutionType.OPTIMAL
    assert lp2.solution.optimum_value == pytest.approx(44.0, abs=TOL)


def test_mps_validation_errors():
    # Binary var in LP
    mps_bv = (
        "NAME MILP_IN_LP\nROWS\n N OBJ\n L C1\nCOLUMNS\n    X1 OBJ 1.0 C1 1.0\n"
        "RHS\n    RHS1 C1 5.0\nBOUNDS\n BV BND X1\nENDATA\n"
    )
    with pytest.raises(LPException):
        LP(mps_bv, FormatType.MPS)

    # Missing row in COLUMNS
    mps_bad_row = (
        "NAME BAD_ROW\nROWS\n N OBJ\n L C1\nCOLUMNS\n    X1 OBJ 1.0 NON_EXISTENT 1.0\n"
        "RHS\n    RHS1 C1 5.0\nENDATA\n"
    )
    with pytest.raises(LPException, match="NON_EXISTENT"):
        LP(mps_bad_row, FormatType.MPS)

    # Invalid row type
    mps_bad_type = (
        "NAME BAD_TYPE\nROWS\n X C1\nCOLUMNS\n    X1 C1 1.0\nRHS\n    RHS1 C1 5.0\nENDATA\n"
    )
    with pytest.raises(LPException, match="X"):
        LP(mps_bad_type, FormatType.MPS)

    # Misspelled RHS / BOUNDS
    mps_bad_rhs = (
        "NAME BAD_RHS\nROWS\n N OBJ\n L C1\nCOLUMNS\n    X1 OBJ 1.0 C1 1.0\n"
        "RHSF\n    RHS1 C1 5.0\nENDATA\n"
    )
    with pytest.raises(LPException, match="RHSF"):
        LP(mps_bad_rhs, FormatType.MPS)

    mps_bad_bnd = (
        "NAME BAD_BOUNDS\nROWS\n N OBJ\n L C1\nCOLUMNS\n    X1 OBJ 1.0 C1 1.0\n"
        "RHS\n    RHS1 C1 5.0\nBoOUNDS\n UP BND X1 10.0\nENDATA\n"
    )
    with pytest.raises(LPException, match="BoOUNDS"):
        LP(mps_bad_bnd, FormatType.MPS)

    # Missing ENDATA
    mps_no_end = (
        "NAME NO_ENDATA\nROWS\n N OBJ\n L C1\nCOLUMNS\n    X1 OBJ 1.0 C1 1.0\n"
        "RHS\n    RHS1 C1 5.0\n"
    )
    with pytest.raises(LPException):
        LP(mps_no_end, FormatType.MPS)

    # Duplicate ROWS section
    mps_dup = (
        "NAME DUP_ROWS\nROWS\n N OBJ\nROWS\n L C1\nCOLUMNS\n    X1 OBJ 1.0 C1 1.0\n"
        "RHS\n    RHS1 C1 5.0\nENDATA\n"
    )
    with pytest.raises(LPException):
        LP(mps_dup, FormatType.MPS)


def test_mps_advanced_features():
    # Fortran scientific notation (D+01)
    mps_fortran = (
        "NAME          FORTRAN_NUM\n"
        "ROWS\n"
        " N  COST\n"
        " G  C1\n"
        "COLUMNS\n"
        "    X1        COST      1.0D+01   C1        2.0D+00\n"
        "    X2        COST      5.0D+00   C1        1.0D+00\n"
        "RHS\n"
        "    RHS1      C1        1.0D+01\n"
        "BOUNDS\n"
        " UP BND       X1        1.0D+02\n"
        " UP BND       X2        1.0D+02\n"
        "ENDATA\n"
    )
    lp = LP(mps_fortran, FormatType.MPS)
    assert lp.resolve() == SolutionType.OPTIMAL
    assert lp.solution.optimum_value == pytest.approx(50.0, abs=TOL)

    # RANGES on equality constraint
    mps_range = (
        "NAME          RANGES_EQ\n"
        "ROWS\n"
        " N  COST\n"
        " E  C1\n"
        "COLUMNS\n"
        "    X1        COST      2.0       C1        1.0\n"
        "    X2        COST      3.0       C1        1.0\n"
        "RHS\n"
        "    RHS1      C1        10.0\n"
        "RANGES\n"
        "    RNG1      C1        4.0\n"
        "ENDATA\n"
    )
    lp_r = LP(mps_range, FormatType.MPS)
    assert lp_r.resolve() == SolutionType.OPTIMAL
    assert lp_r.solution.optimum_value == pytest.approx(20.0, abs=TOL)

    # Multiple RHS / BOUNDS sets -> selects first only
    mps_multi = (
        "NAME          MULTI_SETS\n"
        "ROWS\n"
        " N  COST\n"
        " G  C1\n"
        "COLUMNS\n"
        "    X1        COST      1.0       C1        1.0\n"
        "RHS\n"
        "    SET_A     C1        10.0\n"
        "    SET_B     C1        99.0\n"
        "BOUNDS\n"
        " UP BND_A     X1        50.0\n"
        " UP BND_B     X1        5.0\n"
        "ENDATA\n"
    )
    lp_m = LP(mps_multi, FormatType.MPS)
    assert lp_m.resolve() == SolutionType.OPTIMAL
    assert lp_m.solution.optimum_value == pytest.approx(10.0, abs=TOL)
    assert lp_m.solution.get_variable("X1").value == pytest.approx(10.0, abs=TOL)

    # JSON export
    js = lp_m.set_title("Test Export JSON").get_solution_as_json(
        SolutionDetail.INCLUDE_BOUNDS,
        SolutionDetail.INCLUDE_CONSTRAINT,
        SolutionDetail.INCLUDE_META,
        SolutionDetail.INCLUDE_TYPEVAR,
    )
    s = str(js)
    assert "status" in s and "optimal" in s.lower() and "X1" in s


def test_multiformat_equivalence_text_matrix_json_mps():
    pl_text = (
        "max:  X1 + 3X2\n"
        "      X1 + X2   >= 1\n"
        "      X1 + 1.4X2 <= 6\n"
        "     -5X1 + 3X2   =  5\n"
    )
    lp_text = LP(pl_text)
    assert lp_text.resolve() == SolutionType.OPTIMAL
    opt_text = lp_text.solution.optimum_value

    fo = LinearObjectiveFunction([1.0, 3.0], GoalType.MAX)
    cons = [
        Constraint([1.0, 1.0], ConsType.GE, 1.0),
        Constraint([1.0, 1.4], ConsType.LE, 6.0),
        Constraint([-5.0, 3.0], ConsType.EQ, 5.0),
    ]
    lp_mat = LP(fo, cons)
    assert lp_mat.resolve() == SolutionType.OPTIMAL
    opt_mat = lp_mat.solution.optimum_value

    lp_json_str = """{
      "objective": { "type": "max", "coefficients": { "X1": 1.0, "X2": 3.0 } },
      "constraints": [
        { "coefficients": { "X1": 1.0, "X2": 1.0 }, "relation": "ge", "rhs": 1.0 },
        { "coefficients": { "X1": 1.0, "X2": 1.4 }, "relation": "le", "rhs": 6.0 },
        { "coefficients": { "X1": -5.0, "X2": 3.0 }, "relation": "eq", "rhs": 5.0 }
      ]
    }"""
    lp_json = LP(JsonProblem(lp_json_str))
    assert lp_json.resolve() == SolutionType.OPTIMAL
    opt_json = lp_json.solution.optimum_value

    lp_mps_str = (
        "NAME          CROSS_LP\n"
        "OBJSENSE\n"
        " MAX\n"
        "ROWS\n"
        " N  PROFIT\n"
        " G  ROW1\n"
        " L  ROW2\n"
        " E  ROW3\n"
        "COLUMNS\n"
        "    X1        PROFIT    1.0       ROW1      1.0\n"
        "    X1        ROW2      1.0       ROW3     -5.0\n"
        "    X2        PROFIT    3.0       ROW1      1.0\n"
        "    X2        ROW2      1.4       ROW3      3.0\n"
        "RHS\n"
        "    RHS1      ROW1      1.0       ROW2      6.0\n"
        "    RHS1      ROW3      5.0\n"
        "ENDATA\n"
    )
    lp_mps = LP(lp_mps_str, FormatType.MPS)
    assert lp_mps.resolve() == SolutionType.OPTIMAL
    opt_mps = lp_mps.solution.optimum_value

    assert opt_text == pytest.approx(11.6, abs=TOL)
    assert opt_mat == pytest.approx(opt_text, abs=TOL)
    assert opt_json == pytest.approx(opt_text, abs=TOL)
    assert opt_mps == pytest.approx(opt_text, abs=TOL)
