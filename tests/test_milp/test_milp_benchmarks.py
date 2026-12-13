"""MIPLIB benchmark suite verifying optimality and multi-thread determinism of MILP."""

from __future__ import annotations

from pathlib import Path
import time
import pytest

from ssclab import MILP, FormatType, MILPThreadsNumber, SolutionType

MPS_BASE = Path(r"C:\Users\stefa\Desktop\test_mps")


def _run_benchmark(rel_path: str, expected_opt: float, tol: float, threads: MILPThreadsNumber) -> None:
    p = MPS_BASE / rel_path
    if not p.exists():
        pytest.skip(f"Benchmark file not found: {p}")

    t0 = time.perf_counter()
    milp = MILP(p, FormatType.MPS).set_threads_number(threads)
    status = milp.resolve()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert status == SolutionType.OPTIMAL, f"Status mismatch on {p.name}: {status}"
    opt = milp.get_solution().optimum_value
    stats = milp.stats
    nodes = stats.nodes_explored if stats else 0
    cuts = stats.cuts_added if stats else 0
    print(
        f"BENCHMARK {p.name:<20s} [threads={threads.name}] -> "
        f"opt={opt:.6f} (expected={expected_opt:.6f}) in {elapsed_ms:.2f} ms "
        f"(nodes={nodes}, cuts={cuts})"
    )
    assert opt == pytest.approx(expected_opt, abs=tol), f"Optimum mismatch on {p.name}"


def test_supportcase14() -> None:
    _run_benchmark(r"bench\supportcase14.mps", 288.0, 1e-6, MILPThreadsNumber.N_1)


def test_egout_n1_and_n4() -> None:
    _run_benchmark(r"lib2.0\egout.mps", 568.10070, 1e-4, MILPThreadsNumber.N_1)
    _run_benchmark(r"lib2.0\egout.mps", 568.10070, 1e-4, MILPThreadsNumber.N_4)


def test_khb05250_n1_and_n4() -> None:
    _run_benchmark(r"lib2.0\khb05250.mps", 1.06940226e8, 1.0, MILPThreadsNumber.N_1)
    _run_benchmark(r"lib2.0\khb05250.mps", 1.06940226e8, 1.0, MILPThreadsNumber.N_4)


def test_p0282_n1_and_n4() -> None:
    _run_benchmark(r"lib2.0\p0282.mps", 258411.0, 1e-4, MILPThreadsNumber.N_1)
    _run_benchmark(r"lib2.0\p0282.mps", 258411.0, 1e-4, MILPThreadsNumber.N_4)


def test_additional_miplib20() -> None:
    _run_benchmark(r"lib2.0\p0033.mps", 3089.0, 1e-5, MILPThreadsNumber.N_1)
    _run_benchmark(r"lib2.0\flugpl.mps", 1201500.0, 1e-2, MILPThreadsNumber.N_1)
    _run_benchmark(r"lib2.0\lseu.mps", 1120.0, 1e-5, MILPThreadsNumber.N_4)
    _run_benchmark(r"lib2.0\vpm1.mps", 20.0, 1e-5, MILPThreadsNumber.N_4)
