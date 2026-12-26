#pragma once

#include <cstddef>
#include <vector>

// Full simulation state on a staggered (MAC) grid.
//
//            v(i, j+1)
//          +-----^-----+
//          |           |
//  u(i, j) >  p(i, j)  > u(i+1, j)
//          |           |
//          +-----^-----+
//             v(i, j)
//
// Pressure and smoke live at cell centers, velocity components on cell faces.
// i: x direction (right), j: y direction (up).
struct Grid
{
    int N;    // number of cells per side
    float h;  // cell size (dx), domain length / N

    // Outer walls: false = fluid sticks to them (no-slip), true = fluid slides along them.
    bool slipWalls = false;

    // Velocity (on faces)
    std::vector<float> u;  // (N+1) x N, vertical faces
    std::vector<float> v;  // N x (N+1), horizontal faces

    // Cell-centered fields (N x N)
    std::vector<float> p;              // pressure
    std::vector<float> smoke;          // smoke density
    std::vector<unsigned char> solid;  // 1 = wall/obstacle, 0 = fluid

    // Back buffers: new values are written here while old ones are read, then swapped.
    std::vector<float> uNew, vNew, pNew, smokeNew;

    explicit Grid(int cells, float length = 1.0f)
        : N(cells),
          h(length / cells),
          u(uCount(), 0.0f),
          v(vCount(), 0.0f),
          p(cellCount(), 0.0f),
          smoke(cellCount(), 0.0f),
          solid(cellCount(), 0),
          uNew(uCount(), 0.0f),
          vNew(vCount(), 0.0f),
          pNew(cellCount(), 0.0f),
          smokeNew(cellCount(), 0.0f)
    {
    }

    // Array sizes
    std::size_t cellCount() const { return std::size_t(N) * N; }
    std::size_t uCount() const { return std::size_t(N + 1) * N; }
    std::size_t vCount() const { return std::size_t(N) * (N + 1); }

    // 2D (i, j) -> 1D index, row by row: index = i + j * row width.
    int idx(int i, int j) const { return i + j * N; }         // p, smoke, solid
    int uIdx(int i, int j) const { return i + j * (N + 1); }  // u: N+1 faces per row
    int vIdx(int i, int j) const { return i + j * N; }        // v: N faces per row

    // Net outflow of a cell: (right - left + top - bottom) / h
    float divergence(int i, int j) const
    {
        return (u[uIdx(i + 1, j)] - u[uIdx(i, j)] + v[vIdx(i, j + 1)] - v[vIdx(i, j)]) / h;
    }
};
