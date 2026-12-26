# fluid-sim

A 2D incompressible fluid solver in C++ and CUDA, based on Jos Stam's *Stable Fluids*. It simulates
buoyant smoke rising around a circular obstacle.

![Smoke rising around an obstacle](docs/smoke.gif)

## Highlights

- **Smoke is conserved.** Total smoke stays within 0.01 % of the amount emitted over the whole run.
  Semi-Lagrangian smoke transport lost about 10 % in the same scene.
- **Validated against an exact solution.** The Taylor-Green vortex shows first-order convergence
  (1.5 % error at 128x128).
- **About 85x faster on the GPU** at 1024x1024 and 2048x2048 (NVIDIA T4 vs. one CPU thread), with
  the same results as the CPU version to within 1e-5.

## Method

The solver stores the pressure and smoke at cell centers and the velocity on cell faces (staggered
MAC grid). Each time step does the following:

1. **Advect velocity:** semi-Lagrangian backtrace with bilinear interpolation
2. **Add forces:** buoyancy where there is smoke
3. **Diffuse:** implicit viscosity, solved with Jacobi iterations
4. **Project:** solve the pressure Poisson equation with weighted Jacobi, starting from the previous
   pressure, then subtract the pressure gradient to make the velocity divergence-free
5. **Advect smoke:** conservative finite volume scheme with a van Leer limiter

The time step adapts to the flow speed (CFL condition).

## Results

### Taylor-Green vortex

Relative velocity error at t = 0.5 with viscosity 0.01. The time step shrinks with the cell size.

| Grid | Error | Order |
|---|---|---|
| 16x16 | 11.05 % | |
| 32x32 | 5.84 % | 0.92 |
| 64x64 | 3.02 % | 0.95 |
| 128x128 | 1.54 % | 0.97 |

Without advection, the error drops with order 2. Semi-Lagrangian velocity advection is therefore the
main source of error.

### GPU benchmark

100 pressure iterations per step. GPU: NVIDIA T4. CPU: Intel Xeon at 2.00 GHz, one thread
(Google Colab).

| Grid | CPU (ms/step) | GPU (ms/step) | Speedup |
|---|---|---|---|
| 256x256 | 54.20 | 1.359 | 40x |
| 512x512 | 218.13 | 2.024 | 108x |
| 1024x1024 | 934.35 | 11.164 | 84x |
| 2048x2048 | 3685.61 | 42.039 | 88x |

The CPU version is not multithreaded or hand-optimized, and a faster CPU gives a smaller speedup.

## Build and run

You need a C++17 compiler.

```bash
clang++ -O2 -std=c++17 src/*.cpp -o sim
./sim
```

This writes 90 images to the `frames` folder. The settings (grid size, viscosity, obstacle, noise)
are at the top of `main()` in `src/main.cpp`.

To run the tests with CMake:

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build
```

To run the GPU benchmark, open `gpu/colab_benchmark.ipynb` in Google Colab, choose a GPU runtime and
run all cells. On a machine with the CUDA toolkit:

```bash
g++ -O3 -march=native -std=c++17 -c src/Solver.cpp -o solver_cpu.o
nvcc -O3 -std=c++17 gpu/GpuSolver.cu gpu/benchmark.cu solver_cpu.o -o benchmark
./benchmark
```

## Project structure

| Path | Contents |
|---|---|
| `src/Grid.h` | Simulation state and indexing |
| `src/Solver.cpp` | CPU solver |
| `src/Output.cpp` | Image output |
| `gpu/` | CUDA solver, benchmark and Colab notebook |
| `tests/` | One test program per solver stage |

## Roadmap

- [ ] Interactive window with live parameter controls
- [ ] MacCormack velocity advection for higher accuracy
- [ ] Conjugate Gradient pressure solver
- [ ] Compressible gas solver, validated with the Sod shock tube

## References

- Jos Stam, *Stable Fluids*, SIGGRAPH 1999
- Robert Bridson and Matthias Müller-Fischer, *Fluid Simulation*, SIGGRAPH 2007 course notes
