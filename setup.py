from setuptools import Extension, find_packages, setup
from Cython.Build import cythonize
import sys

extra_compile_args = ["/O2"] if sys.platform == "win32" else ["-O3"]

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
        },
    ),
)
