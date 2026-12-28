from setuptools import Extension, find_packages, setup
from Cython.Build import cythonize
import numpy as np
import sys

sys.setrecursionlimit(max(sys.getrecursionlimit(), 5000))

extra_compile_args = ["/O2"] if sys.platform == "win32" else ["-O3"]
cpp17_compile_args = ["/O2", "/std:c++17", "/EHsc"] if sys.platform == "win32" else ["-O3", "-std=c++17"]
numpy_includes = [np.get_include()]
numpy_macros = [("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")]

extensions = [
    Extension(
        name="ssclab._core._smoke",
        sources=["src/ssclab/_core/_smoke.pyx"],
        extra_compile_args=extra_compile_args,
    ),
    Extension(
        name="ssclab._core.sparse_matrix",
        sources=["src/ssclab/_core/sparse_matrix.pyx"],
        extra_compile_args=extra_compile_args,
    ),
    Extension(
        name="ssclab._core.sparse_lu",
        sources=["src/ssclab/_core/sparse_lu.pyx"],
        extra_compile_args=extra_compile_args,
    ),
    Extension(
        name="ssclab._core.dual_simplex",
        sources=["src/ssclab/_core/dual_simplex.pyx"],
        extra_compile_args=extra_compile_args,
    ),
    Extension(
        name="ssclab._core.cut_manager",
        sources=["src/ssclab/_core/cut_manager.pyx"],
        extra_compile_args=extra_compile_args,
    ),
    Extension(
        name="ssclab._core._milp_kernels",
        sources=["src/ssclab/_core/_milp_kernels.pyx"],
        include_dirs=numpy_includes,
        define_macros=numpy_macros,
        extra_compile_args=extra_compile_args,
    ),
    Extension(
        name="ssclab._core._native_bc",
        sources=["src/ssclab/_core/_native_bc.pyx"],
        language="c++",
        include_dirs=numpy_includes + ["src/ssclab/_core"],
        define_macros=numpy_macros,
        extra_compile_args=cpp17_compile_args,
    ),
]

setup(
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=cythonize(
        extensions,
        include_path=["src"],
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
            "initializedcheck": False,
        },
    ),
)
