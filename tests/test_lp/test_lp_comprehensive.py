"""Port of TestLP2Comprehensive.java (constructors, feasible-only, API, scaling, benchmarks)."""

from pathlib import Path
import json
import pytest

from ssclab import (
    ConsType,
    Constraint,
    Epsilon,
    FormatType,
    GoalType,
    JsonProblem,
    LP,
    LPException,
    LinearObjectiveFunction,
    ListConstraints,
    SimplexException,
    SolutionDetail,
    SolutionType,
)

TOL = 1e-6


def test_all_constructors_hybrid_and_factories(tmp_path: Path):
    # max 5*X1 + 8*X2 s.t. X1 + X2 <= 6, 5*X1 + 9*X2 <= 45 -> opt = 41.25
    expected_obj = 41.25

    text = (
        "max: 5 X1 + 8 X2\n"
        "     X1 + X2 <= 6\n"
        "     5 X1 + 9 X2 <= 45\n"
    )
    # 1. Text str (hybrid + factory)
    lp_text = LP(text)
    assert lp_text.resolve() == SolutionType.OPTIMAL
    assert lp_text.get_solution().optimum_value == pytest.approx(expected_obj, abs=TOL)
    assert lp_text.goal_type == GoalType.MAX

    lp_text_f = LP.from_text(text)
    assert lp_text_f.solve() == SolutionType.OPTIMAL
    assert lp_text_f.solution.optimum_value == pytest.approx(expected_obj, abs=TOL)

    # 2. Text list[str]
    lines = text.splitlines()
    lp_list = LP(lines)
    assert lp_list.resolve() == SolutionType.OPTIMAL
    assert lp_list.solution.optimum_value == pytest.approx(expected_obj, abs=TOL)

    # 3. Text Path (hybrid + factory)
    tmp_text = tmp_path / "lp_text.lp"
    tmp_text.write_text(text, encoding="utf-8")
    lp_path = LP(tmp_text)
    assert lp_path.resolve() == SolutionType.OPTIMAL
    assert lp_path.solution.optimum_value == pytest.approx(expected_obj, abs=TOL)

    lp_file = LP.from_file(str(tmp_text))
    assert lp_file.resolve() == SolutionType.OPTIMAL
    assert lp_file.solution.optimum_value == pytest.approx(expected_obj, abs=TOL)

    # 4 & 5. MPS str & Path (hybrid + factories)
    mps = (
        "NAME          LP2_TEST\n"
        "OBJSENSE\n"
        " MAX\n"
        "ROWS\n"
        " N  OBJ\n"
        " L  C1\n"
        " L  C2\n"
        "COLUMNS\n"
        "    X1        OBJ       5.0       C1        1.0\n"
        "    X1        C2        5.0\n"
        "    X2        OBJ       8.0       C1        1.0\n"
        "    X2        C2        9.0\n"
        "RHS\n"
        "    RHS1      C1        6.0       C2       45.0\n"
        "ENDATA\n"
    )
    lp_mps = LP(mps, FormatType.MPS)
    assert lp_mps.resolve() == SolutionType.OPTIMAL
    assert lp_mps.solution.optimum_value == pytest.approx(expected_obj, abs=TOL)

    lp_mps_f = LP.from_mps(mps)
    assert lp_mps_f.resolve() == SolutionType.OPTIMAL
    assert lp_mps_f.solution.optimum_value == pytest.approx(expected_obj, abs=TOL)

    tmp_mps = tmp_path / "lp_test.mps"
    tmp_mps.write_text(mps, encoding="utf-8")
    lp_mps_path = LP(tmp_mps, FormatType.MPS)
    assert lp_mps_path.resolve() == SolutionType.OPTIMAL
    assert lp_mps_path.solution.optimum_value == pytest.approx(expected_obj, abs=TOL)

    lp_mps_file = LP.from_mps_file(str(tmp_mps))
    assert lp_mps_file.resolve() == SolutionType.OPTIMAL
    assert lp_mps_file.solution.optimum_value == pytest.approx(expected_obj, abs=TOL)

    # 6 & 7. Matrix (list[Constraint] and ListConstraints)
    fo = LinearObjectiveFunction([5.0, 8.0], GoalType.MAX)
    cons = [
        Constraint([1.0, 1.0], ConsType.LE, 6.0),
        Constraint([5.0, 9.0], ConsType.LE, 45.0),
    ]
    lp_mat = LP(fo, cons)
    assert lp_mat.resolve() == SolutionType.OPTIMAL
    assert lp_mat.solution.optimum_value == pytest.approx(expected_obj, abs=TOL)

    list_cons = ListConstraints(cons)
    lp_lcons = LP.from_constraints(fo, list_cons)
    assert lp_lcons.resolve() == SolutionType.OPTIMAL
    assert lp_lcons.solution.optimum_value == pytest.approx(expected_obj, abs=TOL)

    # 8. JSON (JsonProblem, str, dict, file)
    json_str = json.dumps(
        {
            "objective": {"type": "max", "coefficients": {"X1": 5.0, "X2": 8.0}},
            "constraints": [
                {"coefficients": {"X1": 1.0, "X2": 1.0}, "relation": "le", "rhs": 6.0},
                {"coefficients": {"X1": 5.0, "X2": 9.0}, "relation": "le", "rhs": 45.0},
            ],
        }
    )
    lp_json = LP(JsonProblem(json_str))
    assert lp_json.goal_type == GoalType.MAX
    assert lp_json.resolve() == SolutionType.OPTIMAL
    assert lp_json.solution.optimum_value == pytest.approx(expected_obj, abs=TOL)

    lp_json_dict = LP.from_json(json.loads(json_str))
    assert lp_json_dict.resolve() == SolutionType.OPTIMAL
    assert lp_json_dict.solution.optimum_value == pytest.approx(expected_obj, abs=TOL)


def test_just_take_feasible_solution_zero_cost_strategy():
    # 1. Bounded LP in feasible-only mode
    text = (
        "min: 100 X1 + 200 X2\n"
        "     X1 + X2 >= 4\n"
        "     2 X1 + X2 <= 10\n"
        "     X1 >= 1, X2 >= 1\n"
    )
    lp = LP(text).set_just_take_feasible_solution(True)
    assert lp.just_take_feasible_solution is True
    assert lp.resolve() == SolutionType.FEASIBLE
    sol = lp.get_solution()
    assert sol.solution_type == SolutionType.FEASIBLE
    x1, x2 = sol.variables[0].value, sol.variables[1].value
    assert x1 >= 1.0 - TOL and x2 >= 1.0 - TOL
    assert x1 + x2 >= 4.0 - TOL
    assert 2.0 * x1 + x2 <= 10.0 + TOL
    assert sol.optimum_value == pytest.approx(100.0 * x1 + 200.0 * x2, abs=TOL)

    # 2. Unbounded-objective-but-feasible LP -> FEASIBLE under c=0, UNBOUNDED normally
    unbounded_obj_text = (
        "max: 2 X1 + X2\n"
        "     X1 - X2 <= 5\n"
        "     X1 >= 2, X2 >= 1\n"
    )
    lp_unb_feas = LP(unbounded_obj_text).set_just_take_feasible_solution(True)
    assert lp_unb_feas.resolve() == SolutionType.FEASIBLE
    ux1, ux2 = lp_unb_feas.solution.variables[0].value, lp_unb_feas.solution.variables[1].value
    assert ux1 >= 2.0 - TOL and ux2 >= 1.0 - TOL
    assert ux1 - ux2 <= 5.0 + TOL

    lp_unb = LP(unbounded_obj_text)
    assert lp_unb.resolve() == SolutionType.UNBOUNDED

    # 3. Infeasible LP -> still VUOTUM
    inf_text = (
        "min: X1 + X2\n"
        "     X1 + X2 <= 2\n"
        "     X1 + X2 >= 5\n"
    )
    assert LP(inf_text).set_just_take_feasible_solution(True).resolve() == SolutionType.VUOTUM


def test_api_chaining_tolerances_limits_and_errors():
    text = (
        "min: 3 X1 + 2 X2 + 4 X3 + 7 X4\n"
        "     5 X1 + 2 X2 + 3 X4 >= 9\n"
        "     3 X1 + X2 + X3 = 12\n"
        "     6 X1 + 3 X2 + 4 X3 <= 124\n"
    )
    lp = LP(text).set_epsilon(Epsilon._1E_M12).set_c_epsilon(Epsilon._1E_M10).set_title("LP2 Chain Test")
    assert lp.epsilon == Epsilon._1E_M12
    assert lp.c_epsilon == Epsilon._1E_M10
    assert lp.goal_type == GoalType.MIN

    with pytest.raises(SimplexException):
        lp.get_solution()
    with pytest.raises(SimplexException):
        lp.get_values_solution()

    assert lp.resolve() == SolutionType.OPTIMAL
    js = lp.get_solution_as_json(
        SolutionDetail.INCLUDE_BOUNDS,
        SolutionDetail.INCLUDE_CONSTRAINT,
        SolutionDetail.INCLUDE_META,
        SolutionDetail.INCLUDE_TYPEVAR,
    )
    json_str = str(js)
    assert "optimal" in json_str.lower()
    assert "LP2 Chain Test" in json_str

    vals = lp.get_values_solution()
    assert len(vals) == 4
    assert lp.solution.optimum_value == pytest.approx(
        3.0 * vals[0] + 2.0 * vals[1] + 4.0 * vals[2] + 7.0 * vals[3], abs=TOL
    )

    with pytest.raises(LPException):
        lp.set_num_max_iteration(0)

    lp_iter_lim = LP(text).set_num_max_iteration(1)
    assert lp_iter_lim.num_max_iteration == 1
    assert lp_iter_lim.resolve() == SolutionType.MAX_ITERATIUM


def test_ill_conditioned_ruiz_scaling_and_edge_cases():
    # 1. High dynamic range LP triggering Ruiz equilibration scaling
    ill_cond = (
        "min: 100000 X1 + 0.001 X2\n"
        "     100000 X1 + 0.0001 X2 >= 1000\n"
        "     0.0001 X1 + 1000 X2 >= 100\n"
        "     X1 <= 100, X2 <= 1000\n"
    )
    lp_scaled = LP(ill_cond)
    assert lp_scaled.resolve() == SolutionType.OPTIMAL
    # X2 = 1000 -> 100000*X1 + 0.1 >= 1000 => X1 = 0.009999, obj = 999.9 + 1.0 = 1000.9
    # Wait: let's check analytically: reducing X1 by d saves 100000*d, costs 1e9*d of X2 -> 1e6*d > 1e5*d!
    # So at X2=0.1, X1=(1000 - 1e-5)/1e5 = 0.0099999999, obj ≈ 1000.00009
    assert lp_scaled.solution.optimum_value == pytest.approx(1000.00009, abs=1e-4)

    # 2. Presolve eliminates all variables cleanly (redundant row + dual fixing)
    pre_elim = (
        "min: 4 X1 + 7 X2\n"
        "     2 <= X1 <= 10, 3 <= X2 <= 8\n"
        "     X1 + X2 <= 100\n"
    )
    lp_pre = LP(pre_elim)
    assert lp_pre.resolve() == SolutionType.OPTIMAL
    assert lp_pre.solution.optimum_value == pytest.approx(4.0 * 2.0 + 7.0 * 3.0, abs=TOL)

    # 3. No constraints (box-bounded LP)
    box_only = (
        "max: 2 X1 - 5 X2\n"
        "     1 <= X1 <= 4, 2 <= X2 <= 6\n"
    )
    lp_box = LP(box_only)
    assert lp_box.resolve() == SolutionType.OPTIMAL
    assert lp_box.solution.optimum_value == pytest.approx(2.0 * 4.0 - 5.0 * 2.0, abs=TOL)

    # 4. Zero objective feasible LP
    zero_obj = (
        "min: 0 X1 + 0 X2\n"
        "     X1 + X2 = 10\n"
        "     X1 >= 3, X2 >= 2\n"
    )
    lp_zero = LP(zero_obj)
    assert lp_zero.resolve() == SolutionType.OPTIMAL
    assert lp_zero.solution.optimum_value == pytest.approx(0.0, abs=TOL)


def _strip_integrality_to_continuous_mps(mps_path: Path) -> str:
    out_lines = []
    section = ""
    for line in mps_path.read_text(encoding="utf-8").splitlines():
        if line and not line[0].isspace():
            section = line.strip().split()[0].upper()
            out_lines.append(line)
            continue
        trimmed = line.strip()
        if not trimmed or line.startswith("*"):
            out_lines.append(line)
            continue
        if section == "COLUMNS" and "'MARKER'" in line:
            continue
        if section == "BOUNDS":
            tok = trimmed.split()
            if len(tok) >= 3:
                bt = tok[0].upper()
                if bt == "BV":
                    out_lines.append(f" UP {tok[1]} {tok[2]} 1.0")
                    continue
                if bt == "UI":
                    val = tok[3] if len(tok) >= 4 else "1.0"
                    out_lines.append(f" UP {tok[1]} {tok[2]} {val}")
                    continue
                if bt == "LI":
                    val = tok[3] if len(tok) >= 4 else "0.0"
                    out_lines.append(f" LO {tok[1]} {tok[2]} {val}")
                    continue
        if section == "SOS":
            continue
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def test_relaxed_mps_benchmarks_if_present():
    # Known LP relaxation optima of classic MIPLIB instances
    benchmarks = [
        (Path(r"C:\Users\stefa\Desktop\test_mps\lib2.0\egout.mps"), 149.588766),
        (Path(r"C:\Users\stefa\Desktop\test_mps\lib2.0\khb05250.mps"), 95919464.0),
        (Path(r"C:\Users\stefa\Desktop\test_mps\lib2.0\p0282.mps"), 176867.5033),
        (Path(r"C:\Users\stefa\Desktop\test_mps\lib2.0\vpm1.mps"), 15.416667),
    ]
    found = [(p, exp) for p, exp in benchmarks if p.exists()]
    if not found:
        pytest.skip("Local MIPLIB MPS files not present")

    for path, expected_lp_opt in found:
        cont_mps = _strip_integrality_to_continuous_mps(path)
        lp = LP.from_mps(cont_mps)
        assert lp.resolve() == SolutionType.OPTIMAL, f"Failed on {path.name}"
        opt = lp.solution.optimum_value
        tol = max(1e-3, 1e-5 * abs(expected_lp_opt))
        assert opt == pytest.approx(expected_lp_opt, abs=tol), f"Optimum mismatch on {path.name}: {opt}"
        # Also verify strong duality on the real MIPLIB LP relaxation!
        dual = lp.dual_solution
        assert dual.optimum_value == pytest.approx(opt, abs=tol), f"Dual mismatch on {path.name}"
