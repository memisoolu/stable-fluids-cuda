#pragma once

#include "../src/Grid.h"

// The arrays in GPU memory. Passed by value to the kernels.
struct GpuFields
{
    int N;
    float h;
    float *u, *v, *p, *smoke;
    float *uNew, *vNew, *pNew, *smokeNew;
    float *uOld, *vOld;            // velocity before diffusion
    float* b;                      // right-hand side of the pressure equation
    unsigned char *openU, *openV;  // 1 if the cells on both sides of the face are fluid
};

// Same algorithm as step() in Solver.cpp, but every loop over the grid is a CUDA kernel.
class GpuSolver
{
public:
    explicit GpuSolver(const Grid& grid);  // allocates GPU memory and uploads the grid
    ~GpuSolver();
    GpuSolver(const GpuSolver&) = delete;
    GpuSolver& operator=(const GpuSolver&) = delete;

    void step(float dt, float buoyancy, float viscosity, int pressureIterations);
    void download(Grid& grid) const;  // copies u, v, p and smoke back to the CPU
    void wait() const;                // blocks until the GPU has finished all work

private:
    void advectVelocity(float dt);
    void addForces(float dt, float buoyancy);
    void applyBoundary();
    void diffuse(float dt, float viscosity, int iterations);
    void project(float dt, int iterations);
    void advectSmoke(float dt);

    GpuFields f;
    bool slipWalls;
};
