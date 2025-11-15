from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name="fused_attn_rope",
    ext_modules=[
        CppExtension(
            name="fused_attn_rope",
            sources=["bindings.cpp"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
