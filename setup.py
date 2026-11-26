"""Builds the C++ logistic regression extension module.

Run: .venv\\Scripts\\python.exe setup.py build_ext --inplace
"""
from setuptools import setup, Extension
import pybind11

ext_modules = [
    Extension(
        "logistic_regression_cpp",
        ["cpp/logistic_regression.cpp"],
        include_dirs=[pybind11.get_include()],
        language="c++",
        extra_compile_args=["/O2", "/std:c++17"] if __import__("sys").platform == "win32"
        else ["-O3", "-std=c++17"],
    ),
]

setup(
    name="logistic_regression_cpp",
    version="0.1.0",
    ext_modules=ext_modules,
)
