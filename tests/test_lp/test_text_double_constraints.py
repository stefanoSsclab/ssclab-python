"""Port of TestTextDoubleConstraints.java and TestExceptionValidation.java (LP cases)."""

from pathlib import Path
import pytest

from ssclab import (
    FormatType,
    LP,
    LPException,
    ParseException,
    SimplexException,
    SolutionNotAvailableException,
    SolutionType,
)

TOL = 1e-6


def _find_var(sol, name: str):
    for v in sol.variables:
        if v.name.lower() == name.lower():
            return v
    return None


def test_constant_var_var_le():
    lp = LP("min: x + 2t\n 3 <= x <= t\n t <= 10\n")
    assert lp.resolve() == SolutionType.OPTIMAL
    assert lp.solution.optimum_value == pytest.approx(9.0, abs=TOL)
    assert _find_var(lp.solution, "x").value == pytest.approx(3.0, abs=TOL)
    assert _find_var(lp.solution, "t").value == pytest.approx(3.0, abs=TOL)


def test_var_var_constant_le():
    lp = LP("max: 2x + t\n t <= x <= 8\n t >= 2\n")
    assert lp.resolve() == SolutionType.OPTIMAL
    assert lp.solution.optimum_value == pytest.approx(24.0, abs=TOL)
    assert _find_var(lp.solution, "x").value == pytest.approx(8.0, abs=TOL)
    assert _find_var(lp.solution, "t").value == pytest.approx(8.0, abs=TOL)


def test_var_var_var_le():
    lp = LP("min: x + t + 3v\n t <= x <= v\n t >= 4\n")
    assert lp.resolve() == SolutionType.OPTIMAL
    assert lp.solution.optimum_value == pytest.approx(20.0, abs=TOL)
    for name in ("t", "x", "v"):
        assert _find_var(lp.solution, name).value == pytest.approx(4.0, abs=TOL)


def test_reversed_inequalities_ge():
    lp1 = LP("max: x + t\n t >= x >= 3\n t <= 10\n")
    assert lp1.resolve() == SolutionType.OPTIMAL
    assert lp1.solution.optimum_value == pytest.approx(20.0, abs=TOL)

    lp2 = LP("max: x + 2t\n 7 >= x >= t\n t >= 1\n")
    assert lp2.resolve() == SolutionType.OPTIMAL
    assert lp2.solution.optimum_value == pytest.approx(21.0, abs=TOL)

    lp3 = LP("min: t + x + 2v\n v >= x >= t\n t >= 5\n")
    assert lp3.resolve() == SolutionType.OPTIMAL
    assert lp3.solution.optimum_value == pytest.approx(20.0, abs=TOL)


def test_no_spaces_and_extra_spaces():
    lp = LP("min: x + t + v\n 2<=x<=t\n v > = +x > = 4\n v <= 10\n")
    assert lp.resolve() == SolutionType.OPTIMAL
    assert lp.solution.optimum_value == pytest.approx(12.0, abs=TOL)
    for name in ("x", "t", "v"):
        assert _find_var(lp.solution, name).value == pytest.approx(4.0, abs=TOL)


def test_labels_and_bounds_interaction():
    lp = LP("min: x + t\n bnd_rel: 2 <= x <= t\n t <= 9\n")
    assert lp.resolve() == SolutionType.OPTIMAL
    assert lp.solution.optimum_value == pytest.approx(4.0, abs=TOL)

    lp2 = LP(
        "min: x + t\n"
        " 0 <= x <= 10, 0 <= t <= 10\n"
        " -5 <= +x <= t\n"
        " t <= +x <= 8\n"
    )
    assert lp2.resolve() == SolutionType.OPTIMAL
    assert _find_var(lp2.solution, "x").value == pytest.approx(0.0, abs=TOL)
    assert _find_var(lp2.solution, "t").value == pytest.approx(0.0, abs=TOL)
    assert lp2.solution.optimum_value == pytest.approx(0.0, abs=TOL)


def test_negative_constant_with_free_variable():
    lp = LP("min: x + t\n . <= x <= ., . <= t <= .\n -3 <= +x <= t\n")
    assert lp.resolve() == SolutionType.OPTIMAL
    assert _find_var(lp.solution, "x").value == pytest.approx(-3.0, abs=TOL)
    assert _find_var(lp.solution, "t").value == pytest.approx(-3.0, abs=TOL)
    assert lp.solution.optimum_value == pytest.approx(-6.0, abs=TOL)


def test_coefficients_signs_and_bracket_expressions():
    lp = LP(
        "min: x + t + y\n"
        " [2+2] <= 2x <= t\n"
        " -10 <= -y <= -3\n"
        " t <= 20\n"
    )
    assert lp.resolve() == SolutionType.OPTIMAL
    assert _find_var(lp.solution, "x").value == pytest.approx(2.0, abs=TOL)
    assert _find_var(lp.solution, "t").value == pytest.approx(4.0, abs=TOL)
    assert _find_var(lp.solution, "y").value == pytest.approx(3.0, abs=TOL)
    assert lp.solution.optimum_value == pytest.approx(9.0, abs=TOL)


def test_variable_only_in_double_constraint_and_path(tmp_path: Path):
    lp = LP("min: x + t\n 3 <= x <= t\n t <= x <= v\n v <= 5\n")
    assert lp.resolve() == SolutionType.OPTIMAL
    assert lp.solution.optimum_value == pytest.approx(6.0, abs=TOL)

    f = tmp_path / "double_var.txt"
    f.write_text("min: x + t + v\n 2 <= x <= t\n t <= x <= v\n v <= 10\n", encoding="utf-8")
    lp2 = LP(f)
    assert lp2.resolve() == SolutionType.OPTIMAL
    assert lp2.solution.optimum_value == pytest.approx(6.0, abs=TOL)


@pytest.mark.parametrize(
    "bad",
    [
        "min: x + t\n 2 <= x >= t\n",
        "min: x + t\n 2 >= x <= t\n",
        "min: x + t\n 2 <= x = t\n",
        "min: x + t + v\n 2 <= x <= t <= v\n",
        "min: x + t\n 2 <= <= t\n",
        "min: x + t\n . <= x <= t\n",
        "min: x + t\n 2 <= x <= t, t >= 0\n",
    ],
)
def test_invalid_double_constraints_rejected(bad: str):
    with pytest.raises(ParseException):
        LP(bad)


def test_exception_hierarchy_and_validation():
    assert issubclass(ParseException, LPException)
    assert issubclass(SolutionNotAvailableException, SimplexException)

    # Malformed MPS -> ParseException (subclass of LPException)
    bad_mps = "NAME BAD\nROWS\n N OBJ\n L C1\nCOLUMNS\n    X1 OBJ 1.0 C1 1.0\nRHS\n    RHS1 C1 5.0\n"
    with pytest.raises(ParseException):
        LP(bad_mps, FormatType.MPS)

    # Malformed text -> ParseException
    with pytest.raises(ParseException):
        LP("max: 3 X1 + 2 X2\nX1 ++ X2 <= 5\n")

    # SolutionNotAvailableException before resolve()
    lp = LP("max: 3 X1 + 2 X2\nX1 + X2 <= 4\n")
    with pytest.raises(SolutionNotAvailableException):
        lp.get_solution()
    with pytest.raises(SolutionNotAvailableException):
        lp.get_dual_solution()
    with pytest.raises(SolutionNotAvailableException):
        lp.get_values_solution()

    # None checks
    with pytest.raises(LPException):
        lp.set_epsilon(None)
    with pytest.raises(LPException):
        lp.set_c_epsilon(None)
    with pytest.raises(LPException):
        LP(None)
