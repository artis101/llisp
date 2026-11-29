# Device kernels

The one place in the project that is not Rust. Kernels are called from Rust
through `DeviceLayer` across a zero-copy boundary.

- `metal/`: Metal shaders for Apple silicon. First. Today they are compiled
  from source when the device opens, with fast math off; compiling them at
  build time needs the full Xcode toolchain and is still to do.
  - `q4_0.metal`, `q2_0.metal`, `nvfp4.metal`, `mxfp4.metal`: weights in
    that format times a vector. Plain and untuned: one thread per output
    row. The last three are ported from ggml's dequantizers, and each says
    at its top what it takes from llama.cpp and from MLX.
- `cuda/`: CUDA C++ for the Jetson Orin NX (`sm_87`). Second. The Orin work
  from the fork is ported here, not linked: indexed-bias Flash Attention with
  `sm_87` MMA, `F16` `loop_ctrl`, `UE4M3` decode.

Every kernel is written against the kernel-correctness suite in `crates/eval`:
a kernel lands with a CPU reference and a set of shapes it must match on.
`cuda/` is empty.
