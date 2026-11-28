# Device kernels

The one place in the project that is not Rust. Kernels are compiled at build
time and called from Rust through `DeviceLayer` across a zero-copy boundary.

- `metal/`: Metal shaders for the Mac mini M4. First.
- `cuda/`: CUDA C++ for the Jetson Orin NX (`sm_87`). Second. The Orin work
  from the fork is ported here, not linked: indexed-bias Flash Attention with
  `sm_87` MMA, `F16` `loop_ctrl`, `UE4M3` decode.

Every kernel is written against the kernel-correctness suite in `crates/eval`.
Both directories are empty until step 5 of the build plan.
