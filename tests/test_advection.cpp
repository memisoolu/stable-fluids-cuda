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

static double totalSmoke(const Grid& g)
{
    double total = 0.0;
    for (float value : g.smoke) total += value;
    return total;
}

// Average x position of the smoke.
static double centerX(const Grid& g)
{
    double sum = 0.0;
    for (int j = 0; j < g.N; ++j)
        for (int i = 0; i < g.N; ++i) sum += g.smoke[g.idx(i, j)] * (i + 0.5) * g.h;
    return sum / totalSmoke(g);
}

// Square block of smoke in the left part of the domain.
static Grid makeBlock()
{
    Grid g(100);
    for (int j = 40; j < 60; ++j)
        for (int i = 20; i < 40; ++i) g.smoke[g.idx(i, j)] = 1.0f;
    return g;
}

int main()
{
    // Worked out by hand: a quarter of the smoke in cell 1 moves to cell 2.
    Grid small(4, 4.0f);
    small.smoke[small.idx(1, 1)] = 1.0f;
    std::fill(small.u.begin(), small.u.end(), 0.25f);
    advectSmoke(small, 1.0f);
    check(std::fabs(small.smoke[small.idx(1, 1)] - 0.75f) < 1e-6f &&
              std::fabs(small.smoke[small.idx(2, 1)] - 0.25f) < 1e-6f,
          "u = 0.25: a quarter of the cell moves right");

    // Constant wind for a total distance of 0.4.
    Grid wind = makeBlock();
    std::fill(wind.u.begin(), wind.u.end(), 0.4f);
    const double before = totalSmoke(wind);
    const double start = centerX(wind);
    for (int n = 0; n < 50; ++n) advectSmoke(wind, 0.02f);
    check(std::fabs(centerX(wind) - start - 0.4) < 1e-3, "smoke moves at the speed of the wind");
    check(std::fabs(totalSmoke(wind) - before) < 1e-5 * before, "total smoke is conserved");

    const auto range = std::minmax_element(wind.smoke.begin(), wind.smoke.end());
    check(*range.first > -1e-6f && *range.second < 1.0f + 1e-5f, "smoke stays between 0 and 1");

    return failures == 0 ? 0 : 1;
}
