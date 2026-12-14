# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from setuptools import Distribution, setup
from distutils.command.install_data import install_data

os.environ.setdefault("CXX", "hipcc")

if os.environ.get("HCU_ARCH"):
    os.environ.setdefault(
        "PYTORCH_ROCM_ARCH",
        os.environ["HCU_ARCH"],
    )

import torch
from torch.utils import cpp_extension
from torch.utils.hipify.hipify_python import hipify


ROOT_DIR = Path(__file__).resolve().parent
CSRC_DIR = ROOT_DIR / "csrc"

ROCM_PATH = Path(
    os.environ.get("ROCM_PATH")
    or os.environ.get("DTK_HOME")
    or cpp_extension.ROCM_HOME
    or "/opt/rocm"
)

BUILD_WITH_HIP = os.environ.get("BUILD_WITH_HIP", "1") == "1"

NATIVE_SOURCES = (
    "pybind_hip.cpp",
    "mem_kernels.cu",
    "mp_mem_kernels.cu",
)

# Keep the HCU extension's native types separate from the baseline
# LMCache extension, while preserving the Python-facing type names.
ISOLATED_TYPES = (
    "TransferDirection",
    "EngineKVFormat",
    "PageBufferShapeDesc",
    "StagingCopy",
    "LaunchVar",
    "BatchStep",
    "KernelGroupSpec",
)


def native_macros():
    return [
        ("USE_ROCM", "1"),
        ("__HIP_PLATFORM_HCC__", "1"),
    ] + [
        (name, f"Hcu{name}")
        for name in ISOLATED_TYPES
    ]


def compile_args():
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)

    flags = [
        "-O3",
        "-std=c++17",
        "-fvisibility=hidden",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
    ]

    return {
        "cxx": flags.copy(),
        "nvcc": flags.copy(),
    }


class HcuBuildExt(cpp_extension.BuildExtension):

    def build_extensions(self):
        if not BUILD_WITH_HIP:
            raise RuntimeError(
                "LMCache-HCU requires BUILD_WITH_HIP=1"
            )

        if torch.version.hip is None:
            raise RuntimeError(
                "LMCache-HCU requires a HIP-enabled PyTorch build"
            )

        if not cpp_extension.IS_HIP_EXTENSION:
            raise RuntimeError(
                "PyTorch HIP extension environment is unavailable"
            )

        # Hipify only a private build-time copy.
        build_root = Path(self.build_temp).resolve()
        build_root.mkdir(parents=True, exist_ok=True)

        work_dir = Path(
            tempfile.mkdtemp(
                prefix="hcu_hipify_",
                dir=build_root,
            )
        )

        source_dir = work_dir / "csrc"
        hip_dir = work_dir / "csrc_hip"

        shutil.copytree(CSRC_DIR, source_dir)

        extra_files = [
            str(path.resolve())
            for path in sorted(source_dir.iterdir())
            if path.is_file()
        ]

        result = hipify(
            project_directory=str(source_dir),
            output_directory=str(hip_dir),
            header_include_dirs=[],
            includes=[],
            extra_files=extra_files,
            show_detailed=False,
            is_pytorch_extension=True,
            hipify_extra_files_only=True,
        )

        sources = []

        for name in NATIVE_SOURCES:
            original = str((source_dir / name).resolve())
            converted = result.get(original)

            if converted is not None and converted.hipified_path:
                path = Path(converted.hipified_path).resolve()
            else:
                path = Path(original)

            if name.endswith(".cu") and path.suffix != ".hip":
                raise RuntimeError(
                    f"HIP conversion failed: {path}"
                )

            if not path.is_file():
                raise RuntimeError(
                    f"Missing build source: {path}"
                )

            sources.append(str(path))

        for extension in self.extensions:
            extension.sources = sources.copy()

            extension.include_dirs = [
                str(source_dir),
                str(hip_dir),
                *extension.include_dirs,
            ]

        super().build_extensions()


def hcu_extensions():
    extension = cpp_extension.CppExtension(
        name="lmcache_hcu.hcu_c_ops",
        sources=[
            f"csrc/{name}"
            for name in NATIVE_SOURCES
        ],
        include_dirs=[
            str(ROCM_PATH / "include"),
        ],
        library_dirs=[
            str(ROCM_PATH / "lib"),
            str(ROCM_PATH / "lib64"),
        ],
        define_macros=native_macros(),
        extra_compile_args=compile_args(),
    )

    return [extension]


class HcuDistribution(Distribution):
    """Include startup data files in editable installations."""

    def has_data(self):
        return self.has_data_files()


class HcuInstallData(install_data):
    """Install server startup files into site-packages."""

    def finalize_options(self):
        super().finalize_options()

        self.install_dir = (
            self.get_finalized_command("install").install_lib
        )

        self.root = None


if __name__ == "__main__":
    setup(
        ext_modules=hcu_extensions(),
        distclass=HcuDistribution,
        cmdclass={
            "build_ext": HcuBuildExt.with_options(
                use_ninja=True
            ),
            "install_data": HcuInstallData,
        },
        data_files=[
            (
                "",
                [
                    "lmcache_hcu/integration/server/lmcache_hcu_server.pth",
                    "lmcache_hcu/integration/server/lmcache_hcu_server_bootstrap.py",
                ],
            ),
        ],
    )
