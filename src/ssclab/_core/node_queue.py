"""Thread-safe PseudoCostTable used at root branching and to seed C++17 NativePseudoCostTable."""

from __future__ import annotations

import threading
import numpy as np


class PseudoCostTable:
    """Thread-safe pseudo-cost tracker for reliability branching."""

    def __init__(self, num_vars: int) -> None:
        self._lock = threading.Lock()
        self.num_vars = int(num_vars)
        self._down_sum = np.zeros(self.num_vars, dtype=np.float64)
        self._up_sum = np.zeros(self.num_vars, dtype=np.float64)
        self._down_count = np.zeros(self.num_vars, dtype=np.int32)
        self._up_count = np.zeros(self.num_vars, dtype=np.int32)
        self._global_down_sum = 0.0
        self._global_up_sum = 0.0
        self._global_down_count = 0
        self._global_up_count = 0

    def record(self, var_idx: int, is_up: bool, frac: float, degradation: float) -> None:
        if var_idx < 0 or var_idx >= self.num_vars or frac <= 1e-6:
            return
        deg = max(0.0, float(degradation))
        unit = deg / float(frac)
        with self._lock:
            if is_up:
                self._up_sum[var_idx] += unit
                self._up_count[var_idx] += 1
                self._global_up_sum += unit
                self._global_up_count += 1
            else:
                self._down_sum[var_idx] += unit
                self._down_count[var_idx] += 1
                self._global_down_sum += unit
                self._global_down_count += 1

    def arrays_view(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, bool, bool]:
        """Zero-copy, lock-free view of pseudo-cost arrays for root branching."""
        g_dc = self._global_down_count
        g_uc = self._global_up_count
        g_d_avg = (self._global_down_sum / g_dc) if g_dc > 0 else 0.0
        g_u_avg = (self._global_up_sum / g_uc) if g_uc > 0 else 0.0
        return (
            self._down_sum,
            self._up_sum,
            self._down_count,
            self._up_count,
            g_d_avg,
            g_u_avg,
            g_dc > 0,
            g_uc > 0,
        )
