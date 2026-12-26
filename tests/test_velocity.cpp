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

static bool near(float a, float b) { return std::fabs(a - b) < 1e-4f; }

int main()
{
    // A constant velocity carried by itself does not change.
    Grid constant(8, 8.0f);
    std::fill(constant.u.begin(), constant.u.end(), 0.7f);
    std::fill(constant.v.begin(), constant.v.end(), -0.3f);
    advectVelocity(constant, 1.0f);
    bool same = true;
    for (float value : constant.u) same = same && near(value, 0.7f);
    for (float value : constant.v) same = same && near(value, -0.3f);
    check(same, "constant velocity stays constant");

    // u = x, dt = 0.5: the parcel at x = 4 came from x = 4 - 4 * 0.5 = 2, where u was 2.
    Grid ramp(8, 8.0f);
    for (int j = 0; j < ramp.N; ++j)
        for (int i = 0; i <= ramp.N; ++i) ramp.u[ramp.uIdx(i, j)] = static_cast<float>(i);
    advectVelocity(ramp, 0.5f);
    check(near(ramp.u[ramp.uIdx(4, 3)], 2.0f), "u = x: face 4 becomes 2");

    // Uniform upward wind carries u up by one cell.
    Grid lift(8, 8.0f);
    std::fill(lift.v.begin(), lift.v.end(), 1.0f);
    lift.u[lift.uIdx(4, 3)] = 0.0001f;
    advectVelocity(lift, 1.0f);
    check(std::fabs(lift.u[lift.uIdx(4, 4)] - 0.0001f) < 1e-7f, "v = 1: u moves up by one cell");

    // Buoyancy: a face between two full cells gains dt * buoyancy, one at the edge gains half.
    Grid warm(4, 4.0f);
    warm.smoke[warm.idx(1, 1)] = 1.0f;
    warm.smoke[warm.idx(1, 2)] = 1.0f;
    addForces(warm, 0.5f, 2.0f);
    check(near(warm.v[warm.vIdx(1, 2)], 1.0f) && near(warm.v[warm.vIdx(1, 1)], 0.5f) &&
              near(warm.v[warm.vIdx(2, 2)], 0.0f),
          "buoyancy pushes only the smoke up");

    // h = 1, speed 4: with cfl = 1 the step must be 1 / 4. A fluid at rest gets maxDt.
    Grid fast(4, 4.0f);
    check(near(chooseTimeStep(fast, 1.0f, 0.5f), 0.5f), "fluid at rest uses the largest dt");
    fast.v[fast.vIdx(2, 2)] = -4.0f;
    check(near(chooseTimeStep(fast, 1.0f, 0.5f), 0.25f), "fast fluid gets a smaller dt");

    return failures == 0 ? 0 : 1;
}
