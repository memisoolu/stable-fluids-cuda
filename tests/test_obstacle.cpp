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

int main()
{
    // The disk should cover about pi * r^2 of the domain.
    Grid disk(200);
    addCircleObstacle(disk, 0.5f, 0.5f, 0.2f);
    const float covered =
        std::count(disk.solid.begin(), disk.solid.end(), 1) / float(disk.cellCount());
    check(std::fabs(covered - 3.14159f * 0.04f) < 0.002f, "disk has the right area");

    // Uniform smoke must stay uniform: the obstacle may not eat it.
    Grid uniform(32);
    addCircleObstacle(uniform, 0.5f, 0.5f, 0.2f);
    for (std::size_t c = 0; c < uniform.cellCount(); ++c)
        uniform.smoke[c] = uniform.solid[c] ? 0.0f : 1.0f;
    // A swirl around the center, made divergence-free so nothing is squeezed together.
    for (int j = 0; j < uniform.N; ++j)
        for (int i = 0; i <= uniform.N; ++i) uniform.u[uniform.uIdx(i, j)] = j < 16 ? 0.5f : -0.5f;
    project(uniform, 0.05f, 5000);
    check(maxSpeed(uniform) > 0.2f, "test flow is really moving");
    for (int n = 0; n < 20; ++n) advectSmoke(uniform, 0.05f);
    bool kept = true;
    for (std::size_t c = 0; c < uniform.cellCount(); ++c)
        kept = kept && std::fabs(uniform.smoke[c] - (uniform.solid[c] ? 0.0f : 1.0f)) < 1e-3f;
    check(kept, "obstacle does not eat smoke");

    // Full simulation: smoke never enters the obstacle, and without noise it stays symmetric.
    Grid plume(64);
    double added = 0.0;
    addCircleObstacle(plume, 0.5f, 0.45f, 0.1f);
    for (int n = 0; n < 200; ++n)
    {
        for (int j = 6; j < 10; ++j)
        {
            for (int i = 28; i < 36; ++i)
            {
                added += 1.0 - plume.smoke[plume.idx(i, j)];
                plume.smoke[plume.idx(i, j)] = 1.0f;
            }
        }
        step(plume, 0.01f, 1.0f, 0.0001f, 100);
    }
    double total = 0.0;
    for (float value : plume.smoke) total += value;
    std::cout << "Smoke error: " << 100.0 * (total - added) / added << " %\n";
    check(std::fabs(total - added) < 1e-4 * added, "smoke is conserved within 0.01 %");

    bool outside = true;
    float asymmetry = 0.0f;
    for (int j = 0; j < plume.N; ++j)
    {
        for (int i = 0; i < plume.N; ++i)
        {
            const float value = plume.smoke[plume.idx(i, j)];
            if (plume.solid[plume.idx(i, j)] && value != 0.0f) outside = false;
            const float mirror = plume.smoke[plume.idx(plume.N - 1 - i, j)];
            asymmetry = std::max(asymmetry, std::fabs(value - mirror));
        }
    }
    check(outside, "no smoke inside the obstacle");
    check(asymmetry < 0.01f, "flow is symmetric without noise");

    return failures == 0 ? 0 : 1;
}
