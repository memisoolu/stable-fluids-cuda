#include <cmath>
#include <iostream>

#include "../src/Grid.h"

static int failures = 0;

static void check(bool ok, const char* name)
{
    std::cout << (ok ? "OK    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

int main()
{
    Grid g(4, 4.0f);  // 4x4 cells, h = 1

    check(g.h == 1.0f, "h = length / N");
    check(g.u.size() == 20 && g.v.size() == 20 && g.p.size() == 16, "array sizes");
    check(g.uIdx(4, 3) == 19 && g.vIdx(3, 4) == 19 && g.idx(3, 3) == 15, "last indices");

    // u = x, v = -y: stretches horizontally, compresses vertically, divergence must be 0.
    for (int j = 0; j < g.N; ++j)
        for (int i = 0; i <= g.N; ++i) g.u[g.uIdx(i, j)] = i * g.h;
    for (int j = 0; j <= g.N; ++j)
        for (int i = 0; i < g.N; ++i) g.v[g.vIdx(i, j)] = -j * g.h;
    bool zero = true;
    for (int j = 0; j < g.N; ++j)
        for (int i = 0; i < g.N; ++i) zero = zero && std::fabs(g.divergence(i, j)) < 1e-6f;
    check(zero, "divergence = 0 for u = x, v = -y");

    // With v = 0 only the stretching remains, divergence must be 1.
    for (float& x : g.v) x = 0.0f;
    check(std::fabs(g.divergence(1, 2) - 1.0f) < 1e-6f, "divergence = 1 for u = x, v = 0");

    return failures == 0 ? 0 : 1;
}
