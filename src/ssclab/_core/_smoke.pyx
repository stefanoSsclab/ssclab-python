# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Minimal Cython kernel to verify MSVC 2022 + Cython + NumPy memoryviews."""

cimport cython


cpdef double dot_product(const double[::1] a, const double[::1] b) except? -1.0:
    cdef Py_ssize_t n = a.shape[0]
    if b.shape[0] != n:
        raise ValueError("Vectors must have the same length")
    cdef Py_ssize_t i
    cdef double acc = 0.0
    with nogil:
        for i in range(n):
            acc += a[i] * b[i]
    return acc
