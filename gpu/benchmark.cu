#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../src/Solver.h"
#include "GpuSolver.h"

// Compares the CPU solver (one thread) with the GPU solver: first the results, then the speed.

static const float buoyancy = 1.0f;
static const float viscosity = 0.0001f;
static const int pressureIterations = 100;

// One big vortex with a block of smoke and a round obstacle. The top speed is 1 on every grid.
static Grid makeScene(int cells)
{
    const float pi = 3.14159265f;
    Grid g(cells);
    for (int j = 0; j < g.N; ++j)
        for (int i = 0; i <= g.N; ++i)
            g.u[g.uIdx(i, j)] = std::sin(pi * i * g.h) * std::cos(pi * (j + 0.5f) * g.h);
    for (int j = 0; j <= g.N; ++j)
        for (int i = 0; i < g.N; ++i)
            g.v[g.vIdx(i, j)] = -std::cos(pi * (i + 0.5f) * g.h) * std::sin(pi * j * g.h);
    for (int j = g.N / 8; j < g.N / 3; ++j)
        for (int i = g.N / 4; i < 3 * g.N / 4; ++i) g.smoke[g.idx(i, j)] = 1.0f;
    addCircleObstacle(g, 0.5f, 0.6f, 0.1f);
    applyBoundary(g);
    return g;
}

static float largestDifference(const std::vector<float>& a, const std::vector<float>& b)
{
    float largest = 0.0f;
    for (std::size_t k = 0; k < a.size(); ++k) largest = std::max(largest, std::fabs(a[k] - b[k]));
    return largest;
}

static double totalSmoke(const Grid& g)
{
    double total = 0.0;
    for (float value : g.smoke) total += value;
    return total;
}

static bool sameResults()
{
    const int steps = 100;
    Grid cpu = makeScene(256);
    Grid gpuResult = cpu;
    const double before = totalSmoke(cpu);
    const float dt = 0.5f * cpu.h;

    GpuSolver gpu(cpu);
    for (int n = 0; n < steps; ++n)
    {
        step(cpu, dt, buoyancy, viscosity, pressureIterations);
        gpu.step(dt, buoyancy, viscosity, pressureIterations);
    }
    gpu.download(gpuResult);

    const float velocity =
        std::max(largestDifference(cpu.u, gpuResult.u), largestDifference(cpu.v, gpuResult.v));
    const float smoke = largestDifference(cpu.smoke, gpuResult.smoke);
    const double lost = 100.0 * (totalSmoke(gpuResult) - before) / before;
    std::printf("Check at 256x256 after %d steps\n", steps);
    std::printf("  largest velocity difference CPU vs GPU: %.6f\n", velocity);
    std::printf("  largest smoke difference CPU vs GPU:    %.6f\n", smoke);
    std::printf("  smoke error on the GPU:                 %+.6f %%\n", lost);

    const bool ok = velocity < 0.01f && smoke < 0.01f && std::fabs(lost) < 0.01;
    std::printf("  %s\n\n", ok ? "OK    GPU and CPU agree" : "FAIL  GPU and CPU differ");
    return ok;
}

// Runs the steps three times and returns the best average, in milliseconds per step.
template <typename Work>
static double millisecondsPerStep(int steps, Work work)
{
    double best = 1e30;
    for (int run = 0; run < 3; ++run)
    {
        const auto start = std::chrono::steady_clock::now();
        work(steps);
        const auto end = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(end - start).count();
        best = std::min(best, ms / steps);
    }
    return best;
}

int main()
{
    const bool ok = sameResults();

    std::printf("Speed, %d pressure iterations per step\n", pressureIterations);
    std::printf("  %-10s %12s %12s %10s\n", "grid", "CPU ms/step", "GPU ms/step", "speedup");
    for (int cells : {256, 512, 1024, 2048})
    {
        Grid grid = makeScene(cells);
        const float dt = 0.5f * grid.h;
        GpuSolver gpu(grid);

        // Warm-up: the first steps also pay for starting the GPU.
        for (int n = 0; n < 5; ++n) gpu.step(dt, buoyancy, viscosity, pressureIterations);
        gpu.wait();

        const double gpuMs =
            millisecondsPerStep(50,
                                [&](int steps)
                                {
                                    for (int n = 0; n < steps; ++n)
                                        gpu.step(dt, buoyancy, viscosity, pressureIterations);
                                    gpu.wait();
                                });
        const double cpuMs =
            millisecondsPerStep(std::max(1, 1024 / cells),
                                [&](int steps)
                                {
                                    for (int n = 0; n < steps; ++n)
                                        step(grid, dt, buoyancy, viscosity, pressureIterations);
                                });
        std::printf("  %4dx%-5d %12.2f %12.3f %9.1fx\n", cells, cells, cpuMs, gpuMs, cpuMs / gpuMs);
        std::fflush(stdout);
    }
    return ok ? 0 : 1;
}
