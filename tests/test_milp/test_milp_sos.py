"""SOS1 and SOS2 regression tests across MPS, Text, JSON, and Matrix formats."""

from __future__ import annotations

import math
import pytest

from ssclab import (
    LP,
    MILP,
    Constraint,
    ConsType,
    FormatType,
    GoalType,
    JsonProblem,
    LinearObjectiveFunction,
    ListConstraints,
    LPException,
    ParseException,
    SolutionType,
)

TOL = 1e-6


def _find_var(sol, name: str):
    for v in sol.variables:
        if v.name.lower() == name.lower():
            return v
    raise KeyError(name)


def test_mps_continuous_sos1() -> None:
    mps = (
        "NAME          TEST_SOS1\n"
        "OBJSENSE\n"
        " MAX\n"
        "ROWS\n"
        " N  OBJ\n"
        " L  C1\n"
        " L  C2\n"
        " L  C3\n"
        "COLUMNS\n"
        "    X1        OBJ       3.0       C1        5.0\n"
        "    X1        C2        3.0       C3        6.0\n"
        "    X2        OBJ       9.0       C2        1.0\n"
        "    X2        C3        3.1\n"
        "    X3        OBJ      -4.0       C2        1.0\n"
        "    X3        C3        4.0\n"
        "    X4        OBJ       7.0       C1        3.0\n"
        "    X4        C3        5.0\n"
        "    X5        OBJ       8.0       C2        5.0\n"
        "RHS\n"
        "    RHS1      C1        9.0       C2        12.5\n"
        "    RHS1      C3        24.0\n"
        "BOUNDS\n"
        " LO BND       X1       -1.0\n"
        " UP BND       X2        6.0\n"
        "SOS\n"
        " S1 SET1\n"
        "    X1        1.0\n"
        "    X2        2.0\n"
        "    X3        3.0\n"
        "    X4        4.0\n"
        "    X5        5.0\n"
        "ENDATA\n"
    )
    milp = MILP(mps, FormatType.MPS)
    assert milp.resolve() == SolutionType.OPTIMAL
    sol = milp.get_solution()
    assert sol.optimum_value == pytest.approx(54.0, abs=TOL)
    assert _find_var(sol, "X1").value == pytest.approx(0.0, abs=TOL)
    assert _find_var(sol, "X2").value == pytest.approx(6.0, abs=TOL)
    assert _find_var(sol, "X3").value == pytest.approx(0.0, abs=TOL)
    assert _find_var(sol, "X4").value == pytest.approx(0.0, abs=TOL)
    assert _find_var(sol, "X5").value == pytest.approx(0.0, abs=TOL)


def test_mps_continuous_sos2() -> None:
    mps = (
        "NAME          TEST_SOS2\n"
        "OBJSENSE\n"
        " MAX\n"
        "ROWS\n"
        " N  OBJ\n"
        " L  C1\n"
        " L  C2\n"
        " L  C3\n"
        "COLUMNS\n"
        "    X1        OBJ       3.0       C1        5.0\n"
        "    X1        C2        3.0       C3        6.0\n"
        "    X2        OBJ       9.0       C2        1.0\n"
        "    X2        C3        3.1\n"
        "    X3        OBJ      -4.0       C2        1.0\n"
        "    X3        C3        4.0\n"
        "    X4        OBJ       7.0       C1        3.0\n"
        "    X4        C3        5.0\n"
        "    X5        OBJ       8.0       C2        5.0\n"
        "RHS\n"
        "    RHS1      C1        9.0       C2        12.5\n"
        "    RHS1      C3        24.0\n"
        "BOUNDS\n"
        " LO BND       X1       -1.0\n"
        " UP BND       X2        6.0\n"
        "SOS\n"
        " S2 SET1\n"
        "    X1        1.0\n"
        "    X2        2.0\n"
        "    X3        3.0\n"
        "    X4        4.0\n"
        "    X5        5.0\n"
        "ENDATA\n"
    )
    milp = MILP(mps, FormatType.MPS)
    assert milp.resolve() == SolutionType.OPTIMAL
    sol = milp.get_solution()
    assert sol.optimum_value == pytest.approx(56.7, abs=TOL)
    assert _find_var(sol, "X1").value == pytest.approx(0.9, abs=TOL)
    assert _find_var(sol, "X2").value == pytest.approx(6.0, abs=TOL)
    assert _find_var(sol, "X3").value == pytest.approx(0.0, abs=TOL)
    assert _find_var(sol, "X4").value == pytest.approx(0.0, abs=TOL)
    assert _find_var(sol, "X5").value == pytest.approx(0.0, abs=TOL)


def test_mps_sos2_sorted_by_weights() -> None:
    mps = (
        "NAME          TEST_SOS2_WEIGHTS\n"
        "OBJSENSE\n"
        " MAX\n"
        "ROWS\n"
        " N  OBJ\n"
        " L  C1\n"
        " L  C2\n"
        " L  C3\n"
        "COLUMNS\n"
        "    X1        OBJ       3.0       C1        5.0\n"
        "    X1        C2        3.0       C3        6.0\n"
        "    X2        OBJ       9.0       C2        1.0\n"
        "    X2        C3        3.1\n"
        "    X3        OBJ      -4.0       C2        1.0\n"
        "    X3        C3        4.0\n"
        "    X4        OBJ       7.0       C1        3.0\n"
        "    X4        C3        5.0\n"
        "    X5        OBJ       8.0       C2        5.0\n"
        "RHS\n"
        "    RHS1      C1        9.0       C2        12.5\n"
        "    RHS1      C3        24.0\n"
        "BOUNDS\n"
        " LO BND       X1       -1.0\n"
        " UP BND       X2        6.0\n"
        "SOS\n"
        " S2 SET_UNSORTED\n"
        "    X5        50.0\n"
        "    X3        30.0\n"
        "    X1        10.0\n"
        "    X4        40.0\n"
        "    X2        20.0\n"
        "ENDATA\n"
    )
    milp = MILP(mps, FormatType.MPS)
    assert milp.resolve() == SolutionType.OPTIMAL
    sol = milp.get_solution()
    assert sol.optimum_value == pytest.approx(56.7, abs=TOL)
    assert _find_var(sol, "X1").value == pytest.approx(0.9, abs=TOL)
    assert _find_var(sol, "X2").value == pytest.approx(6.0, abs=TOL)


def test_mps_mixed_integer_sos2() -> None:
    mps = (
        "NAME          TEST_SOS2_MIP\n"
        "OBJSENSE\n"
        " MAX\n"
        "ROWS\n"
        " N  OBJ\n"
        " L  C1\n"
        " L  C2\n"
        " L  C3\n"
        "COLUMNS\n"
        "    X1        OBJ       3.0       C1        5.0\n"
        "    X1        C2        3.0       C3        6.0\n"
        "    X2        OBJ       9.0       C2        1.0\n"
        "    X2        C3        3.1\n"
        "    X3        OBJ      -4.0       C2        1.0\n"
        "    X3        C3        4.0\n"
        "    X4        OBJ       7.0       C1        3.0\n"
        "    X4        C3        5.0\n"
        "    X5        OBJ       8.0       C2        5.0\n"
        "RHS\n"
        "    RHS1      C1        9.0       C2        12.5\n"
        "    RHS1      C3        24.0\n"
        "BOUNDS\n"
        " BV BND       X1\n"
        " UI BND       X2        3.0\n"
        " UI BND       X3        10.0\n"
        " UI BND       X4        10.0\n"
        " BV BND       X5\n"
        "SOS\n"
        " S2 SET1\n"
        "    X1        1.0\n"
        "    X2        2.0\n"
        "    X3        3.0\n"
        "    X4        4.0\n"
        "    X5        5.0\n"
        "ENDATA\n"
    )
    milp = MILP(mps, FormatType.MPS)
    assert milp.resolve() == SolutionType.OPTIMAL
    sol = milp.get_solution()
    assert sol.optimum_value == pytest.approx(30.0, abs=TOL)
    assert _find_var(sol, "X1").value == pytest.approx(1.0, abs=TOL)
    assert _find_var(sol, "X2").value == pytest.approx(3.0, abs=TOL)


def test_mps_sos_errors() -> None:
    mps_in_lp = (
        "NAME          SOS_IN_LP\n"
        "ROWS\n"
        " N  OBJ\n"
        " L  C1\n"
        "COLUMNS\n"
        "    X1        OBJ       1.0       C1        1.0\n"
        "    X2        OBJ       1.0       C1        1.0\n"
        "RHS\n"
        "    RHS1      C1        5.0\n"
        "SOS\n"
        " S1 SET1\n"
        "    X1        1.0\n"
        "    X2        2.0\n"
        "ENDATA\n"
    )
    with pytest.raises(LPException):
        LP(mps_in_lp, FormatType.MPS)

    mps_bad_s1 = mps_in_lp.replace("    X2        2.0\n", "")
    with pytest.raises(LPException):
        MILP(mps_bad_s1, FormatType.MPS)

    mps_bad_s2 = mps_in_lp.replace(" S1 SET1\n", " S2 SET1\n")
    with pytest.raises(LPException):
        MILP(mps_bad_s2, FormatType.MPS)

    mps_unknown = mps_in_lp.replace("    X2        2.0\n", "    UNKNOWN   2.0\n")
    with pytest.raises(LPException):
        MILP(mps_unknown, FormatType.MPS)


def test_multiformat_sos1_json_and_matrix() -> None:
    json_str = """{
      "objective": { "type": "max", "coefficients": { "X1": 3, "X2": 9, "X3": -4, "X4": 7, "X5": 8 } },
      "constraints": [
        { "coefficients": { "X1": 5, "X4": 3 }, "relation": "le", "rhs": 9 },
        { "coefficients": { "X1": 3, "X2": 1, "X3": 1, "X5": 5 }, "relation": "le", "rhs": 12.5 },
        { "coefficients": { "X1": 6, "X2": 3.1, "X3": 4, "X4": 5 }, "relation": "le", "rhs": 24 }
      ],
      "bounds": {
        "X1": { "lower": -1 },
        "X2": { "upper": 6 }
      },
      "sos": [
        { "name": "set1", "type": "sos1", "variables": ["X1", "X2", "X3", "X4", "X5"] }
      ]
    }"""
    m_json = MILP(JsonProblem(json_str))
    assert m_json.resolve() == SolutionType.OPTIMAL
    assert m_json.get_solution().optimum_value == pytest.approx(54.0, abs=TOL)
    assert _find_var(m_json.get_solution(), "X2").value == pytest.approx(6.0, abs=TOL)

    fo = LinearObjectiveFunction([3, 9, -4, 7, 8], GoalType.MAX)
    lc = ListConstraints()
    lc.add(Constraint([5, 0, 0, 3, 0], ConsType.LE, 9))
    lc.add(Constraint([3, 1, 1, 0, 5], ConsType.LE, 12.5))
    lc.add(Constraint([6, 3.1, 4, 5, 0], ConsType.LE, 24))
    lc.add(Constraint([-1, 0, 0, 0, 0], ConsType.LOWER, math.nan))
    lc.add(Constraint([math.nan, 6, math.nan, math.nan, math.nan], ConsType.UPPER, math.nan))
    lc.add(Constraint([1, 1, 1, 1, 1], ConsType.SOS1, math.nan))
    m_mat = MILP(fo, lc)
    assert m_mat.resolve() == SolutionType.OPTIMAL
    assert m_mat.get_solution().optimum_value == pytest.approx(54.0, abs=TOL)
    assert _find_var(m_mat.get_solution(), "X2").value == pytest.approx(6.0, abs=TOL)


def test_multiformat_sos2_natural_and_custom_ordering() -> None:
    json_nat = """{
      "objective": { "type": "max", "coefficients": { "X1": 10, "X2": 1, "X3": 10 } },
      "constraints": [ { "coefficients": { "X1": 1, "X2": 1, "X3": 1 }, "relation": "le", "rhs": 10 } ],
      "bounds": { "X1": { "upper": 5 }, "X2": { "upper": 5 }, "X3": { "upper": 5 } },
      "sos": [ { "type": "sos2", "variables": ["X1", "X2", "X3"] } ]
    }"""
    m_jnat = MILP(JsonProblem(json_nat))
    assert m_jnat.resolve() == SolutionType.OPTIMAL
    assert m_jnat.get_solution().optimum_value == pytest.approx(55.0, abs=TOL)

    json_cust = json_nat.replace('["X1", "X2", "X3"]', '["X2", "X3", "X1"]')
    m_jcust = MILP(JsonProblem(json_cust))
    assert m_jcust.resolve() == SolutionType.OPTIMAL
    assert m_jcust.get_solution().optimum_value == pytest.approx(100.0, abs=TOL)

    fo = LinearObjectiveFunction([10, 1, 10], GoalType.MAX)
    lc_nat = ListConstraints()
    lc_nat.add(Constraint([1, 1, 1], ConsType.LE, 10))
    lc_nat.add(Constraint([5, 5, 5], ConsType.UPPER, math.nan))
    lc_nat.add(Constraint([1, 1, 1], ConsType.SOS2, math.nan))
    m_mnat = MILP(fo, lc_nat)
    assert m_mnat.resolve() == SolutionType.OPTIMAL
    assert m_mnat.get_solution().optimum_value == pytest.approx(55.0, abs=TOL)

    lc_cust = ListConstraints()
    lc_cust.add(Constraint([1, 1, 1], ConsType.LE, 10))
    lc_cust.add(Constraint([5, 5, 5], ConsType.UPPER, math.nan))
    lc_cust.add(Constraint([3, 1, 2], ConsType.SOS2, math.nan))
    m_mcust = MILP(fo, lc_cust)
    assert m_mcust.resolve() == SolutionType.OPTIMAL
    assert m_mcust.get_solution().optimum_value == pytest.approx(100.0, abs=TOL)


def test_all_binary_integer_and_forced_sos_variants() -> None:
    # 1. SOS1:BIN (JSON)
    j1 = (
        '{"objective":{"type":"max","coefficients":{"X1":4,"X2":7,"X3":6}},'
        '"constraints":[{"coefficients":{"X1":1,"X2":1,"X3":1},"relation":"le","rhs":2}],'
        '"sos":[{"type":"sos1:bin","variables":["X1","X2","X3"]}]}'
    )
    m1 = MILP.from_json(j1)
    assert m1.resolve() == SolutionType.OPTIMAL
    assert m1.solution.value == pytest.approx(7.0, abs=TOL)

    # 2. SOS1:BIN:FORCE (Matrix)
    fo2 = LinearObjectiveFunction([5, 2, 8], GoalType.MIN)
    lc2 = ListConstraints()
    lc2.add(Constraint([1, 1, 1], ConsType.LE, 2))
    lc2.add(Constraint([1, 1, 1], ConsType.SOS1_BIN_FORCE, math.nan))
    m2 = MILP(fo2, lc2)
    assert m2.resolve() == SolutionType.OPTIMAL
    assert m2.solution.value == pytest.approx(2.0, abs=TOL)

    # 3. SOS1:INT (JSON)
    j3 = (
        '{"objective":{"type":"max","coefficients":{"X1":3,"X2":5,"X3":2}},'
        '"constraints":[{"coefficients":{"X1":2,"X2":3,"X3":4},"relation":"le","rhs":7}],'
        '"sos":[{"type":"sos1:int","variables":["X1","X2","X3"]}]}'
    )
    m3 = MILP.from_json(j3)
    assert m3.resolve() == SolutionType.OPTIMAL
    assert m3.solution.value == pytest.approx(10.0, abs=TOL)

    # 4. SOS2:BIN (JSON)
    j4 = (
        '{"objective":{"type":"max","coefficients":{"X1":5,"X2":4,"X3":6}},'
        '"constraints":[{"coefficients":{"X1":1,"X2":1,"X3":1},"relation":"le","rhs":3}],'
        '"sos":[{"type":"sos2:bin","variables":["X1","X2","X3"]}]}'
    )
    m4 = MILP.from_json(j4)
    assert m4.resolve() == SolutionType.OPTIMAL
    assert m4.solution.value == pytest.approx(10.0, abs=TOL)

    # 5. SOS2:BIN:FORCE (JSON)
    j5 = (
        '{"objective":{"type":"min","coefficients":{"X1":10,"X2":3,"X3":4,"X4":9}},'
        '"constraints":[{"coefficients":{"X1":1,"X2":1,"X3":1,"X4":1},"relation":"le","rhs":4}],'
        '"sos":[{"type":"sos2:bin:force","variables":["X1","X2","X3","X4"]}]}'
    )
    m5 = MILP.from_json(j5)
    assert m5.resolve() == SolutionType.OPTIMAL
    assert m5.solution.value == pytest.approx(7.0, abs=TOL)

    # 6. SOS2:INT (Matrix)
    fo6 = LinearObjectiveFunction([5, 1, 5], GoalType.MAX)
    lc6 = ListConstraints()
    lc6.add(Constraint([2, 2, 2], ConsType.LE, 7))
    lc6.add(Constraint([1, 2, 3], ConsType.SOS2_INT, math.nan))
    m6 = MILP(fo6, lc6)
    assert m6.resolve() == SolutionType.OPTIMAL
    assert m6.solution.value == pytest.approx(15.0, abs=TOL)


def test_multiple_sos_groups_json_and_matrix() -> None:
    json_str = """{
      "objective": { "type": "min", "coefficients": { "X1": 3, "X2": 1, "Y1": 10, "Y2": 2, "Y3": 4 } },
      "constraints": [ { "coefficients": { "X1": 1, "X2": 1, "Y1": 1, "Y2": 1, "Y3": 1 }, "relation": "le", "rhs": 5 } ],
      "sos": [
        { "type": "sos1:bin:force", "variables": ["X1", "X2"] },
        { "type": "sos2:bin:force", "variables": ["Y1", "Y2", "Y3"] }
      ]
    }"""
    m_json = MILP(JsonProblem(json_str))
    assert m_json.resolve() == SolutionType.OPTIMAL
    assert m_json.solution.value == pytest.approx(7.0, abs=TOL)

    fo = LinearObjectiveFunction([3, 1, 10, 2, 4], GoalType.MIN)
    cons = [
        Constraint([1, 1, 1, 1, 1], ConsType.LE, 5),
        Constraint([1, 1, 0, 0, 0], ConsType.SOS1_BIN_FORCE, math.nan),
        Constraint([0, 0, 1, 2, 3], ConsType.SOS2_BIN_FORCE, math.nan),
    ]
    m_mat = MILP(fo, cons)
    assert m_mat.resolve() == SolutionType.OPTIMAL
    assert m_mat.solution.value == pytest.approx(7.0, abs=TOL)


def test_sos_validation_and_error_cases() -> None:
    # 1. SOS in LP must raise LPException (JSON & Matrix)
    json_sos = (
        '{"objective":{"type":"max","coefficients":{"X1":1,"X2":2}},'
        '"constraints":[{"coefficients":{"X1":1,"X2":1},"relation":"le","rhs":5}],'
        '"sos":[{"type":"sos1","variables":["X1","X2"]}]}'
    )
    with pytest.raises(LPException):
        LP(JsonProblem(json_sos))

    fo = LinearObjectiveFunction([1, 2], GoalType.MAX)
    lc = ListConstraints()
    lc.add(Constraint([1, 1], ConsType.LE, 5))
    lc.add(Constraint([1, 1], ConsType.SOS1, math.nan))
    with pytest.raises(LPException):
        LP(fo, lc)

    # 2. Hyphenated SOS syntax rejected in JSON
    json_hyphen = (
        '{"objective":{"type":"max","coefficients":{"X1":1,"X2":2}},'
        '"constraints":[{"coefficients":{"X1":1,"X2":1},"relation":"le","rhs":5}],'
        '"sos":[{"type":"sos1-bin-force","variables":["X1","X2"]}]}'
    )
    with pytest.raises(ParseException):
        MILP(JsonProblem(json_hyphen))

    # 3. SOS2 with < 3 variables
    lc_small_sos2 = ListConstraints()
    lc_small_sos2.add(Constraint([1, 1], ConsType.LE, 5))
    lc_small_sos2.add(Constraint([1, 2], ConsType.SOS2, math.nan))
    with pytest.raises(LPException):
        MILP(fo, lc_small_sos2)

    # 4. Duplicate variable across two SOS groups
    fo3 = LinearObjectiveFunction([1, 2, 3], GoalType.MAX)
    lc_dup = ListConstraints()
    lc_dup.add(Constraint([1, 1, 1], ConsType.LE, 5))
    lc_dup.add(Constraint([1, 1, 0], ConsType.SOS1, math.nan))
    lc_dup.add(Constraint([0, 1, 1], ConsType.SOS1, math.nan))
    with pytest.raises(LPException):
        MILP(fo3, lc_dup)

    # 5. Negative SOS weight in Matrix
    lc_neg = ListConstraints()
    lc_neg.add(Constraint([1, 1], ConsType.LE, 5))
    lc_neg.add(Constraint([-1, 1], ConsType.SOS1, math.nan))
    with pytest.raises(LPException):
        MILP(fo, lc_neg)

    # 6. Conflict between INTEGER and SOS1:BIN
    lc_conflict = ListConstraints()
    lc_conflict.add(Constraint([1, 1], ConsType.LE, 5))
    lc_conflict.add(Constraint([1, 0], ConsType.INT, math.nan))
    lc_conflict.add(Constraint([1, 1], ConsType.SOS1_BIN, math.nan))
    with pytest.raises(LPException):
        MILP(fo, lc_conflict)
