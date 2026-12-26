#include <algorithm>
#include <cmath>
#include <iostream>

#include "../src/Solver.h"

static int failures = 0;

static void check(bool ok, const char* name)
{
    std::cout << (ok ? "OK    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

// How far the u velocity is spread out in y: average of (y - 0.5)^2, weighted by u.
static double spread(const Grid& g)
{
    double sum = 0.0;
    double total = 0.0;
    for (int j = 0; j < g.N; ++j)
    {
        for (int i = 0; i <= g.N; ++i)
        {
            const double y = (j + 0.5) * g.h - 0.5;
            sum += g.u[g.uIdx(i, j)] * y * y;
            total += g.u[g.uIdx(i, j)];
        }
    }
    return sum / total;
}

int main()
{
    // One moving face, a = 1. By symmetry the 4 neighbors are equal; the center must drop
    // but stay positive (the explicit method would give 1 - 4 = -3 here).
    Grid spike(9, 9.0f);
    spike.u[spike.uIdx(4, 4)] = 1.0f;
    diffuse(spike, 1.0f, 1.0f, 200);
    const float center = spike.u[spike.uIdx(4, 4)];
    const float side = spike.u[spike.uIdx(5, 4)];
    check(center > 0.0f && center < 1.0f, "large step stays stable");
    check(std::fabs(5.0f * center - 4.0f * side - 1.0f) < 1e-4f, "result solves the equation");

    // Exact result: a smooth bump spreads by 2 * viscosity * time.
    Grid bump(100);
    for (int j = 0; j < bump.N; ++j)
    {
        for (int i = 0; i <= bump.N; ++i)
        {
            const float x = i * bump.h - 0.5f;
            const float y = (j + 0.5f) * bump.h - 0.5f;
            bump.u[bump.uIdx(i, j)] = std::exp(-(x * x + y * y) / (2.0f * 0.05f * 0.05f));
        }
    }
    const double before = spread(bump);
    for (int n = 0; n < 50; ++n) diffuse(bump, 0.01f, 0.005f, 20);
    const double growth = spread(bump) - before;
    std::cout << "Spread growth: " << growth << " (exact: 0.005)\n";
    check(std::fabs(growth - 0.005) < 0.0001, "bump spreads at the exact rate");

    return failures == 0 ? 0 : 1;
}
