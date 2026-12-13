"""Advanced and classic regression tests for MILP (Knapsack, mixed vars, routing, RANGES, EXMIP2)."""

from __future__ import annotations

import pytest

from ssclab import (
    MILP,
    ConsType,
    FormatType,
    SolutionType,
    VarType,
)

TOL = 1e-6


def _find_var(sol, name: str):
    for v in sol.variables:
        if v.name.lower() == name.lower():
            return v
    raise KeyError(name)


def test_knapsack_01_mps() -> None:
    mps = (
        "NAME          KNAPSACK01\n"
        "OBJSENSE\n"
        " MAX\n"
        "ROWS\n"
        " N  VALUE\n"
        " L  CAPACITY\n"
        "COLUMNS\n"
        "    X1        VALUE    10.0       CAPACITY  5.0\n"
        "    X2        VALUE    40.0       CAPACITY  4.0\n"
        "    X3        VALUE    30.0       CAPACITY  6.0\n"
        "    X4        VALUE    50.0       CAPACITY  3.0\n"
        "RHS\n"
        "    RHS1      CAPACITY 10.0\n"
        "BOUNDS\n"
        " BV BND       X1\n"
        " BV BND       X2\n"
        " BV BND       X3\n"
        " BV BND       X4\n"
        "ENDATA\n"
    )
    milp = MILP(mps, FormatType.MPS)
    assert milp.resolve() == SolutionType.OPTIMAL
    sol = milp.get_solution()
    assert sol.optimum_value == pytest.approx(90.0, abs=TOL)
    assert _find_var(sol, "X1").value == pytest.approx(0.0, abs=TOL)
    assert _find_var(sol, "X2").value == pytest.approx(1.0, abs=TOL)
    assert _find_var(sol, "X3").value == pytest.approx(0.0, abs=TOL)
    assert _find_var(sol, "X4").value == pytest.approx(1.0, abs=TOL)


def test_mixed_variables_continuous_integer_binary() -> None:
    mps = (
        "NAME          MIXED_VARS\n"
        "OBJSENSE\n"
        " MAX\n"
        "ROWS\n"
        " N  PROFIT\n"
        " L  LIMIT\n"
        "COLUMNS\n"
        "    X1        PROFIT    3.0       LIMIT     1.0\n"
        "    X2        PROFIT    5.0       LIMIT     2.0\n"
        "    X3        PROFIT    2.0       LIMIT     1.0\n"
        "RHS\n"
        "    RHS1      LIMIT     7.5\n"
        "BOUNDS\n"
        " UP BND       X1        3.2\n"
        " UI BND       X2        3.0\n"
        " BV BND       X3\n"
        "ENDATA\n"
    )
    milp = MILP(mps, FormatType.MPS)
    assert milp.resolve() == SolutionType.OPTIMAL
    sol = milp.get_solution()

    assert sol.optimum_value == pytest.approx(19.6, abs=TOL)
    assert _find_var(sol, "X1").value == pytest.approx(3.2, abs=TOL)
    assert _find_var(sol, "X2").value == pytest.approx(2.0, abs=TOL)
    assert _find_var(sol, "X3").value == pytest.approx(0.0, abs=TOL)

    assert _find_var(sol, "X1").var_type == VarType.REAL
    assert _find_var(sol, "X2").var_type == VarType.INTEGER
    assert _find_var(sol, "X3").var_type == VarType.BINARY


def test_relaxed_vs_integer_bound() -> None:
    mps = (
        "NAME          RELAX_TEST\n"
        "OBJSENSE\n"
        " MAX\n"
        "ROWS\n"
        " N  OBJ\n"
        " L  C1\n"
        "COLUMNS\n"
        "    X1        OBJ       8.0       C1        3.0\n"
        "    X2        OBJ      11.0       C1        4.0\n"
        "RHS\n"
        "    RHS1      C1       13.0\n"
        "BOUNDS\n"
        " UI BND       X1       10.0\n"
        " UI BND       X2       10.0\n"
        "ENDATA\n"
    )
    milp = MILP(mps, FormatType.MPS)
    assert milp.resolve() == SolutionType.OPTIMAL

    int_sol = milp.get_solution()
    rel_sol = milp.get_relaxed_solution()
    assert rel_sol is not None

    assert rel_sol.optimum_value >= int_sol.optimum_value - TOL
    assert rel_sol.optimum_value == pytest.approx(35.75, abs=TOL)
    assert int_sol.optimum_value == pytest.approx(35.0, abs=TOL)


def test_classic_test3_inspector_routing_bin_all() -> None:
    """Port of Test3.java: 2-inspector 5-leg routing problem with `bin ALL`."""
    cij = [
        [0, 10, 11, 15, 23, 0, 0, 33, 5, 0],
        [11, 0, 10, 0, 17, 18, 0, 29, 3, 0],
        [13, 10, 0, 8, 12, 0, 0, 18, 0, 0],
        [15, 0, 12, 0, 0, 0, 0, 15, 0, 0],
        [25, 17, 12, 0, 0, 5, 5, 15, 0, 5],
        [0, 18, 0, 0, 5, 0, 6, 0, 20, 0],
        [0, 0, 0, 0, 5, 6, 0, 20, 0, 6],
        [33, 29, 18, 15, 15, 0, 20, 0, 0, 9],
        [8, 3, 0, 0, 0, 20, 0, 0, 0, 0],
        [0, 0, 0, 0, 5, 0, 6, 7, 0, 0],
    ]
    ispettori = ["A", "B"]
    numero_tratte = 5
    n_cities = len(cij)

    fo = "min:"
    for d in ispettori:
        for t in range(numero_tratte):
            for i in range(n_cities):
                for j in range(n_cities):
                    if cij[i][j] != 0:
                        fo += f"+{cij[i][j]}X{d}{i + 1}{j + 1}{t + 1}"

    v1 = "\n" + "".join(f" +XA1{j + 1}1" for j in range(n_cities) if cij[0][j] != 0) + " =1\n"
    v2 = "".join(f" +XA{i + 1}15" for i in range(n_cities) if cij[i][0] != 0) + " =1\n"
    v3 = "".join(f" +XB5{j + 1}1" for j in range(n_cities) if cij[4][j] != 0) + " =1\n"
    v4 = "".join(f" +XB{i + 1}55" for i in range(n_cities) if cij[i][4] != 0) + " =1\n"

    v5_lines = []
    for j in range(n_cities):
        terms = "".join(
            f" +X{d}{i + 1}{j + 1}{t + 1}"
            for d in ispettori
            for t in range(numero_tratte)
            for i in range(n_cities)
            if cij[i][j] != 0
        )
        v5_lines.append(terms + " =1\n")
    v5 = "".join(v5_lines)

    v6_lines = []
    for d in ispettori:
        for t in range(numero_tratte):
            terms = "".join(
                f" +X{d}{i + 1}{j + 1}{t + 1}"
                for i in range(n_cities)
                for j in range(n_cities)
                if cij[i][j] != 0
            )
            v6_lines.append(terms + " =1\n")
    v6 = "".join(v6_lines)

    v7_lines = []
    for d in ispettori:
        for t in range(numero_tratte - 1):
            for k in range(n_cities):
                lhs = "".join(
                    f" +X{d}{i + 1}{k + 1}{t + 1}" for i in range(n_cities) if cij[i][k] != 0
                )
                rhs = "".join(
                    f" +X{d}{k + 1}{j + 1}{t + 2}" for j in range(n_cities) if cij[k][j] != 0
                )
                v7_lines.append(f"{lhs} ={rhs}\n")
            v7_lines.append("\n")
    v7 = "".join(v7_lines)

    problem = fo + v1 + v2 + v3 + v4 + v5 + v6 + v7 + "\n bin ALL"
    milp = MILP(problem)
    assert milp.resolve() == SolutionType.OPTIMAL
    sol = milp.get_solution()
    assert sol.optimum_value == pytest.approx(80.0, abs=TOL)

    nonzero = [v.name for v in sol.variables if abs(v.value) > TOL]
    expected_vars = [
        "XA191", "XA233", "XA344", "XA415", "XA922",
        "XB1084", "XB561", "XB672", "XB7103", "XB855",
    ]
    assert nonzero == expected_vars


def test_classic_test11_mixed_sos2_int_bin() -> None:
    """Port of Test11.java: text format mixed sos2 + int + bin + double bound."""
    text = (
        " max:  3x1 +9X2 -4x3 +7x4 +8X5  \n"
        " 5x1    +3X4       <= 9      \n"
        " 3x1 + X2 +X3 +5X5   <= 12.5    \n"
        " 6X1+3.1x2 +4X3 +5X4 <= 24    \n"
        " x1 >= -1                      \n"
        "0 <= x2 <= 3                  \n"
        "sOs2 x1,x2,x3,x4,x5 \n"
        "int x3,x2,x4 \n"
        "bin x1,x5 \n"
    )
    milp = MILP(text)
    assert milp.resolve() == SolutionType.OPTIMAL
    sol = milp.get_solution()
    assert sol.optimum_value == pytest.approx(30.0, abs=TOL)
    expected = [1.0, 3.0, 0.0, 0.0, 0.0]
    for var, exp in zip(sol.variables, expected):
        assert var.value == pytest.approx(exp, abs=TOL)


def test_classic_test26_mps_ranges_intorg() -> None:
    """Port of Test26.java: MPS with INTORG/INTEND and RANGES section."""
    mps = (
        "NAME          LPSolver\n"
        "ROWS\n"
        " N  R0      \n"
        " G  R1      \n"
        " G  R2      \n"
        " L  R3      \n"
        " L  R4      \n"
        " L  R5      \n"
        "COLUMNS\n"
        "    MARK0000  'MARKER'                 'INTORG'\n"
        "    Y         R0        12.000000000   R1        5.5000000000\n"
        "    Y         R2        3.0000000000   R3        6.0000000000\n"
        "    Y         R4        4.5000000000   R5        12.000000000\n"
        "    Z         R0        1.0000000000   R1        2.0000000000\n"
        "    Z         R2        1.0000000000   R3        3.7000000000\n"
        "    Z         R4        3.0000000000   R5        1.0000000000\n"
        "    MARK0001  'MARKER'                 'INTEND'\n"
        "    X3        R2        1.0000000000   R3        3.0000000000\n"
        "    X4        R2        3.0000000000   R3        5.0000000000\n"
        "    X4        R4        3.0000000000\n"
        "    X5        R2        1.0000000000   R4        6.0000000000\n"
        "RHS\n"
        "    RHS       R1        9.0000000000   R2        9.0000000000\n"
        "    RHS       R3        124.00000000   R4        54.000000000\n"
        "    RHS       R5        18.000000000\n"
        "RANGES\n"
        "    RGS       R5        3.7000000000\n"
        "BOUNDS\n"
        " LO BND       Y         1.0000000000\n"
        " UP BND       Y         3.0000000000\n"
        " LO BND       Z         0.0000000000\n"
        " UP BND       Z         3.0000000000\n"
        "ENDATA\n"
    )
    milp = MILP(mps, FormatType.MPS)
    assert milp.resolve() == SolutionType.OPTIMAL
    sol = milp.get_solution()
    assert sol.optimum_value == pytest.approx(15.0, abs=TOL)
    assert _find_var(sol, "Y").value == pytest.approx(1.0, abs=TOL)
    assert _find_var(sol, "Z").value == pytest.approx(3.0, abs=TOL)

    for sc in sol.constraints:
        if sc.rel == ConsType.LE:
            assert sc.value <= sc.rhs + TOL
        elif sc.rel == ConsType.GE:
            assert sc.value >= sc.rhs - TOL
        else:
            assert sc.value == pytest.approx(sc.rhs, abs=TOL)


def test_classic_test27_exmip2() -> None:
    """Port of Test27.java: EXMIP2 20-variable integer MPS facility problem."""
    mps = """NAME          EXMIP2
ROWS
 N  OBJECTRW
 E  R0000001
 E  R0000002
 E  R0000003
 E  R0000004
 G  R0000005
 G  R0000006
 G  R0000007
 G  R0000008
COLUMNS
    INT1      'MARKER'                 'INTORG'
    C0000001  OBJECTRW     28.000000   R0000001      1.000000
    C0000001  R0000005     -1.000000
    C0000002  OBJECTRW     84.000000   R0000001      1.000000
    C0000002  R0000006     -1.000000
    C0000003  OBJECTRW    112.000000   R0000001      1.000000
    C0000003  R0000007     -1.000000
    C0000004  OBJECTRW    112.000000   R0000001      1.000000
    C0000004  R0000008     -1.000000
    C0000005  OBJECTRW     60.000000   R0000002      1.000000
    C0000005  R0000005     -1.000000
    C0000006  OBJECTRW     20.000000   R0000002      1.000000
    C0000006  R0000006     -1.000000
    C0000007  OBJECTRW     50.000000   R0000002      1.000000
    C0000007  R0000007     -1.000000
    C0000008  OBJECTRW     50.000000   R0000002      1.000000
    C0000008  R0000008     -1.000000
    C0000009  OBJECTRW     96.000000   R0000003      1.000000
    C0000009  R0000005     -1.000000
    C0000010  OBJECTRW     60.000000   R0000003      1.000000
    C0000010  R0000006     -1.000000
    C0000011  OBJECTRW     24.000000   R0000003      1.000000
    C0000011  R0000007     -1.000000
    C0000012  OBJECTRW     60.000000   R0000003      1.000000
    C0000012  R0000008     -1.000000
    C0000013  OBJECTRW     64.000000   R0000004      1.000000
    C0000013  R0000005     -1.000000
    C0000014  OBJECTRW     40.000000   R0000004      1.000000
    C0000014  R0000006     -1.000000
    C0000015  OBJECTRW     40.000000   R0000004      1.000000
    C0000015  R0000007     -1.000000
    C0000016  OBJECTRW     16.000000   R0000004      1.000000
    C0000016  R0000008     -1.000000
    C0000017  OBJECTRW     50.000000   R0000005      4.000000
    C0000018  OBJECTRW     50.000000   R0000006      4.000000
    C0000019  OBJECTRW     50.000000   R0000007      4.000000
    C0000020  OBJECTRW     50.000000   R0000008      4.000000
    INT1END   'MARKER'                 'INTEND'
RHS
    RHS1      R0000001      1.000000   R0000002      1.000000
    RHS1      R0000003      1.000000   R0000004      1.000000
ENDATA
"""
    milp = MILP(mps, FormatType.MPS)
    assert milp.resolve() == SolutionType.OPTIMAL
    sol = milp.get_solution()
    assert sol.optimum_value == pytest.approx(242.0, abs=TOL)
    expected = [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0]
    for var, exp in zip(sol.variables, expected):
        assert var.value == pytest.approx(float(exp), abs=TOL)
