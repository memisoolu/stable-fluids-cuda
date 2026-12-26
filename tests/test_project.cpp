#include <cmath>
#include <iostream>
#include <random>

#include "../src/Solver.h"

static int failures = 0;

static void check(bool ok, const char* name)
{
    std::cout << (ok ? "OK    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

// Closed box filled with random velocities between -1 and 1 (same values every run).
static Grid makeRandom(int cells)
{
    Grid g(cells);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (float& value : g.u) value = random(rng);
    for (float& value : g.v) value = random(rng);
    applyBoundary(g);
    return g;
}

// Returns the divergence that is left, as a percentage of the initial one.
static float remainingPercent(Grid g, int iterations)
{
    const float before = maxDivergence(g);
    project(g, 0.01f, iterations);
    return 100.0f * maxDivergence(g) / before;
}

int main()
{
    // One open face between two cells, worked out by hand: fluid cannot go anywhere, so it stops.
    Grid small(2, 2.0f);
    small.u[small.uIdx(1, 0)] = 1.0f;
    small.u[small.uIdx(1, 1)] = 1.0f;
    project(small, 1.0f, 200);
    check(std::fabs(small.u[small.uIdx(1, 0)]) < 1e-4f, "flow into a closed wall stops");

    // Solid block in the middle.
    Grid block = makeRandom(32);
    for (int j = 12; j < 20; ++j)
        for (int i = 12; i < 20; ++i) block.solid[block.idx(i, j)] = 1;
    applyBoundary(block);
    const float blockBefore = maxDivergence(block);
    project(block, 0.01f, 5000);
    check(maxDivergence(block) < 1e-3f * blockBefore, "works around a solid block");
    check(block.u[block.uIdx(12, 15)] == 0.0f && block.v[block.vIdx(15, 20)] == 0.0f,
          "no flow through the block");

    std::cout << "\nRemaining max divergence, 256x256 random velocity:\n";
    const Grid big = makeRandom(256);
    float previous = 100.0f;
    bool decreasing = true;
    for (int iterations : {20, 100, 1000})
    {
        const float percent = remainingPercent(big, iterations);
        std::cout << "  " << iterations << " iterations: " << percent << " %\n";
        decreasing = decreasing && percent < previous;
        previous = percent;
    }
    check(decreasing, "more iterations leave less divergence");

    return failures == 0 ? 0 : 1;
}
