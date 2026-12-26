#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

#include "../src/Solver.h"

// Taylor-Green vortex in a 1 x 1 box with slip walls. Exact solution of Navier-Stokes:
//   u =  sin(pi x) cos(pi y) * decay
//   v = -cos(pi x) sin(pi y) * decay,   decay = exp(-2 pi^2 viscosity t)
static const double PI = 3.14159265358979323846;
static const float viscosity = 0.01f;
static const float endTime = 0.5f;

static int failures = 0;

static void check(bool ok, const char* name)
{
    std::cout << (ok ? "OK    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

static double exactU(double x, double y, double t)
{
    return std::sin(PI * x) * std::cos(PI * y) * std::exp(-2.0 * PI * PI * viscosity * t);
}

static double exactV(double x, double y, double t)
{
    return -std::cos(PI * x) * std::sin(PI * y) * std::exp(-2.0 * PI * PI * viscosity * t);
}

static Grid makeVortex(int cells)
{
    Grid g(cells);
    g.slipWalls = true;
    for (int j = 0; j < g.N; ++j)
        for (int i = 0; i <= g.N; ++i) g.u[g.uIdx(i, j)] = exactU(i * g.h, (j + 0.5) * g.h, 0.0);
    for (int j = 0; j <= g.N; ++j)
        for (int i = 0; i < g.N; ++i) g.v[g.vIdx(i, j)] = exactV((i + 0.5) * g.h, j * g.h, 0.0);
    return g;
}

// Relative error in percent: size of the difference / size of the exact solution.
static double errorPercent(const Grid& g, double t)
{
    double difference = 0.0;
    double size = 0.0;
    for (int j = 0; j < g.N; ++j)
    {
        for (int i = 0; i <= g.N; ++i)
        {
            const double exact = exactU(i * g.h, (j + 0.5) * g.h, t);
            difference += std::pow(g.u[g.uIdx(i, j)] - exact, 2);
            size += exact * exact;
        }
    }
    for (int j = 0; j <= g.N; ++j)
    {
        for (int i = 0; i < g.N; ++i)
        {
            const double exact = exactV((i + 0.5) * g.h, j * g.h, t);
            difference += std::pow(g.v[g.vIdx(i, j)] - exact, 2);
            size += exact * exact;
        }
    }
    return 100.0 * std::sqrt(difference / size);
}

// The whole solver; dt shrinks together with the cell size (CFL = 0.5).
static double fullSolverError(int cells)
{
    Grid g = makeVortex(cells);
    const int steps = cells;
    for (int n = 0; n < steps; ++n) step(g, endTime / steps, 0.0f, viscosity, 300);
    return errorPercent(g, endTime);
}

// Only diffusion and projection. The exact solution is the same without advection, because
// there the pressure cancels it. dt shrinks with h^2, so the error in space is what we see.
// Grids stay small: on finer ones the error reaches the rounding limit of float.
static double noAdvectionError(int cells)
{
    Grid g = makeVortex(cells);
    const int steps = cells * cells / 16;
    for (int n = 0; n < steps; ++n)
    {
        diffuse(g, endTime / steps, viscosity, 50);
        project(g, endTime / steps, 50);
    }
    return errorPercent(g, endTime);
}

// Prints the errors and returns the order between the two finest grids.
static double measureOrder(const char* title, double (*error)(int), const std::vector<int>& sizes)
{
    std::printf("\n%s\n", title);
    double previous = 0.0;
    double order = 0.0;
    for (int cells : sizes)
    {
        const double current = error(cells);
        std::printf("  %3dx%-3d  error %8.4f %%", cells, cells, current);
        if (previous > 0.0)
        {
            order = std::log2(previous / current);
            std::printf("  order %.2f", order);
        }
        std::printf("\n");
        previous = current;
    }
    return order;
}

int main()
{
    const double full = measureOrder("Full solver", fullSolverError, {16, 32, 64, 128});
    const double partial = measureOrder("Without advection", noAdvectionError, {8, 16, 32});
    std::printf("\n");
    check(full > 0.8, "full solver converges with order about 1");
    check(partial > 1.8, "diffusion and projection converge with order about 2");
    return failures == 0 ? 0 : 1;
}
