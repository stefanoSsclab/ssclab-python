"""Port of TestLPEdgeCases.java + Test1, Test17, Test18, Test19, Test33."""

import math
import pytest

from ssclab import (
    ConsType,
    Constraint,
    FormatType,
    GoalType,
    LP,
    LinearObjectiveFunction,
    ListConstraints,
    SolutionType,
)

TOL = 1e-6


def _find_var(sol, name: str):
    for v in sol.variables:
        if v.name.lower() == name.lower():
            return v
    return None


def test_infeasible_text_and_mps():
    text = "max: x1 + x2\n x1 + x2 <= 2\n x1 + x2 >= 5\n"
    assert LP(text).resolve() == SolutionType.INFEASIBLE

    mps = (
        "NAME          INFEAS\n"
        "ROWS\n"
        " N  OBJ\n"
        " L  C1\n"
        " G  C2\n"
        "COLUMNS\n"
        "    X1        OBJ       1.0       C1        1.0\n"
        "    X1        C2        1.0\n"
        "    X2        OBJ       1.0       C1        1.0\n"
        "    X2        C2        1.0\n"
        "RHS\n"
        "    RHS1      C1        2.0       C2        5.0\n"
        "ENDATA\n"
    )
    assert LP(mps, FormatType.MPS).resolve() == SolutionType.INFEASIBLE


def test_unbounded_problem():
    mps = (
        "NAME          UNBOUNDED\n"
        "OBJSENSE\n"
        " MAX\n"
        "ROWS\n"
        " N  OBJ\n"
        " L  C1\n"
        "COLUMNS\n"
        "    X1        OBJ       2.0       C1        1.0\n"
        "    X2        OBJ       1.0       C1       -1.0\n"
        "RHS\n"
        "    RHS1      C1        5.0\n"
        "ENDATA\n"
    )
    assert LP(mps, FormatType.MPS).resolve() == SolutionType.UNBOUNDED


def test_free_variable_with_negative_value_in_mps():
    mps = (
        "NAME          FREE_VAR\n"
        "ROWS\n"
        " N  COST\n"
        " G  C1\n"
        " G  C2\n"
        "COLUMNS\n"
        "    X1        COST      3.0       C1        1.0\n"
        "    X1        C2        1.0\n"
        "    X2        COST      2.0       C1        1.0\n"
        "RHS\n"
        "    RHS1      C1        10.0      C2       -5.0\n"
        "BOUNDS\n"
        " FR BND       X1\n"
        " UP BND       X2        20.0\n"
        "ENDATA\n"
    )
    lp = LP(mps, FormatType.MPS)
    assert lp.resolve() == SolutionType.OPTIMAL
    assert lp.solution.optimum_value == pytest.approx(15.0, abs=TOL)
    vx1 = _find_var(lp.solution, "X1")
    assert vx1.is_free is True
    assert vx1.value == pytest.approx(-5.0, abs=TOL)


def test_explicit_negative_lower_bound():
    mps = (
        "NAME          NEG_LOWER\n"
        "ROWS\n"
        " N  COST\n"
        " G  C1\n"
        "COLUMNS\n"
        "    X1        COST      2.0       C1        1.0\n"
        "    X2        COST      5.0       C1        1.0\n"
        "RHS\n"
        "    RHS1      C1        0.0\n"
        "BOUNDS\n"
        " LO BND       X1       -10.0\n"
        " UP BND       X1        10.0\n"
        " UP BND       X2        20.0\n"
        "ENDATA\n"
    )
    lp = LP(mps, FormatType.MPS)
    assert lp.resolve() == SolutionType.OPTIMAL
    assert lp.solution.optimum_value == pytest.approx(0.0, abs=TOL)
    assert _find_var(lp.solution, "X1").value == pytest.approx(0.0, abs=TOL)
    assert _find_var(lp.solution, "X2").value == pytest.approx(0.0, abs=TOL)


def test_degenerate_simplex_problem():
    text = (
        "max: 3X1 + 3X2\n"
        "     X1 + X2 <= 4\n"
        "     2X1 + 2X2 <= 8\n"
        "     3X1 + 3X2 <= 12\n"
    )
    lp = LP(text)
    assert lp.resolve() == SolutionType.OPTIMAL
    assert lp.solution.optimum_value == pytest.approx(12.0, abs=TOL)


def test_java_test1_and_test19():
    for text in (
        "    min:  3Y  +2x2 +4x3 +7x4 +8X5            \n"
        "          5Y  +2x2                >= 9  -3X4 \n"
        "          3Y +  X2 +X3        + 5+ X5  = 12      \n"
        "          6Y+3.0x2 +4X3           <= 124-5X4 \n"
        "           y + 3x2           +6X5 <= 854-3X4 \n",
        "    min:  3 Y  +2 x2 +4 x3 +7x4 +8X5            \n"
        "          5Y  +2x2                >= 9  -3 X4 \n"
        "          3Y +  X2 +X3        + 5+ X5  = 12      \n"
        "          6 Y+3.0 x2 +4X3           <= 124-5 X4 \n"
        "           y + 3x2           +6X5 <= 854-3X4 \n",
    ):
        lp = LP(text)
        assert lp.resolve() == SolutionType.OPTIMAL
        expected = [0.0, 0.0, 0.0, 0.0, 2.333333333]
        for v, exp in zip(lp.solution.variables, expected):
            assert v.value == pytest.approx(exp, abs=TOL)
        assert lp.solution.optimum_value == pytest.approx(7.0, abs=TOL)


def test_java_test17():
    text = (
        " min:   +12Y +Z   \n"
        " 5.5Y + 2Z   >= 9          \n"
        "  3Y +  Z + X3  + 3X4  + X5 >= 9  \n"
        "  6Y + 3.7Z + 3X3 + 5X4 <= 124  \n"
        "  4.5Y + 3Z + 3X4  +6X5  <= 54    \n"
        "  1<= Y<= 3 , 0<=Z<=3 , x3>=0\n"
        "  18 >= +12Y +Z >= 14.3   \n"
    )
    lp = LP(text)
    assert lp.resolve() == SolutionType.OPTIMAL
    assert lp.solution.optimum_value == pytest.approx(14.3, abs=TOL)


def test_java_test18():
    text = (
        "min:  3Y +2x2   +4Z +7x4 +8X5       \n"
        "      5Y +2x2       +3X4      >= 9  \n"
        "      3Y + X2   + Z      +5X5  = 12 \n"
        "      6Y +3.0x2 +4Z +5X4      <= 124\n"
        "23 <=  Y +3x2       +3X4 +6X5 <= 854\n"
        "-1<=  x2 <= 6 , . <=  z  <= . ,  Y >=1"
    )
    lp = LP(text)
    assert lp.resolve() == SolutionType.OPTIMAL
    expected = [-1.0, 0.0, 0.0, 857.0, -2558.0]
    for v, exp in zip(lp.solution.variables, expected):
        if v.name == "X2":
            assert v.lower == pytest.approx(-1.0, abs=TOL)
            assert v.upper == pytest.approx(6.0, abs=TOL)
        if v.name == "Z":
            assert math.isinf(v.lower) and v.lower < 0
            assert math.isinf(v.upper) and v.upper > 0
        assert v.value == pytest.approx(exp, abs=TOL)
    assert lp.solution.optimum_value == pytest.approx(-7663.0, abs=TOL)


def test_java_test33():
    A = [[1.0, 1.0], [1.0, 1.4], [-5.0, 3.0]]
    b = [-1.0, 6.0, 5.0]
    c = [1.0, 3.0]
    rel = [ConsType.GE, ConsType.LE, ConsType.EQ]

    fo = LinearObjectiveFunction(c, GoalType.MAX)
    lc = ListConstraints()
    for ai, ri, bi in zip(A, rel, b):
        lc.add(Constraint(ai, ri, bi))

    lp = LP(fo, lc)
    assert lp.resolve() == SolutionType.OPTIMAL
    assert lp.solution.optimum_value == pytest.approx(11.6, abs=1e-5)
