"""
setup.py

Custom setuptools build script for compiling nama_qml pure C++/CUDA engine with pybind11.

Capabilities:
1. Auto-detects GPU compute capability via `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`
   (falling back to sm_75 if unavailable, supporting T4, V100, A100, H100, RTX).
2. Custom build_ext subclass compiling csrc/engine.cu with:
   nvcc -O3 --compiler-options -fPIC -shared -arch=<detected_arch>
3. Seamless host fallback: If nvcc is not present (e.g. macOS / CPU environment), compiles
   csrc/engine.cu using the host C++ compiler (clang++ or g++) with -O3 -std=c++17 -fPIC -shared,
   ensuring the engine module compiles cleanly and runs all unit tests everywhere.
"""

import os
import sys
import shutil
import subprocess
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import pybind11


def get_cuda_arch() -> str:
    """
    Auto-detects NVIDIA GPU compute capability via nvidia-smi.
    Returns architecture flag format, e.g., 'sm_75' for T4, 'sm_80' for A100.
    Falls back to 'sm_75' (NVIDIA T4 architecture) if detection fails or GPU is absent.
    """
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True
        )
        lines = proc.stdout.strip().splitlines()
        if lines:
            # First GPU capability string, e.g. "7.5" or "8.0"
            cap_str = lines[0].strip().replace(".", "")
            if cap_str.isdigit():
                return f"sm_{cap_str}"
    except Exception:
        pass
    return "sm_75"


class CustomBuildExt(build_ext):
    """
    Custom build_ext subclass that compiles csrc/engine.cu using nvcc when available,
    or falls back to clang++/g++ in host-emulation mode.
    """
    def build_extension(self, ext):
        out_path = self.get_ext_fullpath(ext.name)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        pybind_include = pybind11.get_include()
        
        # Get Python header include path
        python_include = subprocess.check_output(
            [sys.executable, "-c", "import sysconfig; print(sysconfig.get_path('include'))"],
            text=True
        ).strip()

        # Locate nvcc binary
        nvcc = shutil.which("nvcc")
        if not nvcc and os.path.exists("/usr/local/cuda/bin/nvcc"):
            nvcc = "/usr/local/cuda/bin/nvcc"

        src = ext.sources[0]

        if nvcc:
            arch = get_cuda_arch()
            print(f"[nama_qml setup] Found nvcc at {nvcc}. Target GPU architecture: {arch}")
            compile_cmd = [
                nvcc,
                "-O3",
                "-std=c++17",
                "--compiler-options", "-fPIC",
                "-shared",
                f"-arch={arch}",
                f"-I{pybind_include}",
                f"-I{python_include}",
                src,
                "-o", out_path
            ]
        else:
            print("[nama_qml setup] nvcc not found. Compiling in CUDA-compatible host emulation mode...")
            cxx = os.environ.get("CXX", "clang++" if sys.platform == "darwin" else "g++")
            compile_cmd = [
                cxx,
                "-x", "c++",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                f"-I{pybind_include}",
                f"-I{python_include}",
            ]
            if sys.platform == "darwin":
                compile_cmd.extend(["-undefined", "dynamic_lookup"])
            compile_cmd.extend([src, "-o", out_path])

        print(f"[nama_qml setup] Executing command:\n{' '.join(compile_cmd)}")
        subprocess.check_call(compile_cmd)

        # If --inplace is specified, also copy output into the nama_qml package directory
        if self.inplace:
            # Determine destination in the source package directory
            rel_path = self.get_ext_filename(ext.name)
            src_dest = os.path.abspath(rel_path)
            if os.path.abspath(out_path) != src_dest:
                os.makedirs(os.path.dirname(src_dest), exist_ok=True)
                shutil.copyfile(out_path, src_dest)
                print(f"[nama_qml setup] Copied inplace extension to: {src_dest}")


setup(
    name="nama_qml",
    version="0.1.0",
    description="From-scratch C++/CUDA Quantum Machine Learning (QML) and Statevector Simulation Engine",
    keywords=[
        "quantum-computing",
        "quantum-machine-learning",
        "qml",
        "cuda",
        "cpp17",
        "statevector",
        "vqe",
        "parameter-shift",
        "gpu-acceleration",
        "pybind11",
    ],
    packages=["nama_qml"],
    install_requires=["pybind11"],
    ext_modules=[Extension("nama_qml.engine", sources=["csrc/engine.cu"])],
    cmdclass={"build_ext": CustomBuildExt},
    zip_safe=False,
)

