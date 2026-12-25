from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="mini_llama_cuda_ext",
    ext_modules=[
        CUDAExtension(
            name="mini_llama_cuda_ext",
            sources=["mini_llama_cuda_ext.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-arch=sm_89"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
