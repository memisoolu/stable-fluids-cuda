#include "Solver.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace
{

// Linear interpolation: s = 0 gives a, s = 1 gives b.
float lerp(float a, float b, float s) { return (1.0f - s) * a + s * b; }

// Blends the 4 values around the grid position (gx, gy) of a width x height array.
// Positions outside the array are clamped to its edge.
float bilinear(const std::vector<float>& field, int width, int height, float gx, float gy)
{
    gx = std::clamp(gx, 0.0f, width - 1.0f);
    gy = std::clamp(gy, 0.0f, height - 1.0f);

    const int i = std::min(static_cast<int>(gx), width - 2);
    const int j = std::min(static_cast<int>(gy), height - 2);
    const float s = gx - i;  // how far we are between i and i + 1
    const float t = gy - j;  // how far we are between j and j + 1

    const int c = i + j * width;
    const float bottom = lerp(field[c], field[c + 1], s);
    const float top = lerp(field[c + width], field[c + width + 1], s);
    return lerp(bottom, top, t);
}

// Read the velocity at any position (x, y). u and v are stored at different spots of the cell,
// so the half-cell shifts differ.
float sampleU(const Grid& grid, float x, float y)
{
    return bilinear(grid.u, grid.N + 1, grid.N, x / grid.h, y / grid.h - 0.5f);
}

float sampleV(const Grid& grid, float x, float y)
{
    return bilinear(grid.v, grid.N, grid.N + 1, x / grid.h - 0.5f, y / grid.h);
}

// True if (i, j) is inside the domain and not solid. Outside the domain counts as wall.
bool isFluid(const Grid& grid, int i, int j)
{
    if (i < 0 || i >= grid.N || j < 0 || j >= grid.N) return false;
    return !grid.solid[grid.idx(i, j)];
}

// Smoke value on the face between two cells. The smoke comes from the upwind cell (the one the
// flow comes from), and we add part of its slope to keep the edges sharp.
//   behind | upwind -> face -> downwind
// courant is the fraction of a cell the flow crosses in one substep.
float faceSmoke(float behind, float upwind, float downwind, float courant)
{
    const float d1 = upwind - behind;
    const float d2 = downwind - upwind;

    // Van Leer limiter: at a peak or a valley the slope is 0, so no new extremes appear.
    const float slope = d1 * d2 > 0.0f ? 2.0f * d1 * d2 / (d1 + d2) : 0.0f;
    return upwind + 0.5f * (1.0f - courant) * slope;
}

// Moves smoke through the face between cells a = (i, j) and b = (i + di, j + dj).
void moveThroughFace(Grid& grid, int i, int j, int di, int dj, float courant)
{
    if (courant == 0.0f || !isFluid(grid, i, j) || !isFluid(grid, i + di, j + dj)) return;

    const int a = grid.idx(i, j);
    const int b = grid.idx(i + di, j + dj);
    const bool forward = courant > 0.0f;  // flow goes from a to b
    const int up = forward ? a : b;
    const int down = forward ? b : a;

    // The cell behind the upwind one; next to a wall there is none, so the slope becomes 0.
    const int bi = forward ? i - di : i + 2 * di;
    const int bj = forward ? j - dj : j + 2 * dj;
    const float behind = isFluid(grid, bi, bj) ? grid.smoke[grid.idx(bi, bj)] : grid.smoke[up];

    const float amount =
        courant * faceSmoke(behind, grid.smoke[up], grid.smoke[down], std::fabs(courant));
    grid.smokeNew[a] -= amount;  // the same amount leaves one cell...
    grid.smokeNew[b] += amount;  // ...and enters the other
}

// Solves (1 + 4a) * new - a * (sum of 4 new neighbors) = old for every open face.
// Closed faces count as 0: walls do not move. Neighbors outside the array also count as 0,
// but with slip walls they are left out, because a wall that lets the fluid slide has no drag.
void diffuseField(std::vector<float>& field, std::vector<float>& fieldNew,
                  const std::vector<unsigned char>& open, int width, int height, float a,
                  int iterations, bool slipWalls)
{
    const std::vector<float> old = field;  // also the first guess
    for (int n = 0; n < iterations; ++n)
    {
        for (int j = 0; j < height; ++j)
        {
            for (int i = 0; i < width; ++i)
            {
                const int c = i + j * width;
                if (!open[c])
                {
                    fieldNew[c] = 0.0f;
                    continue;
                }
                const float left = i > 0 ? field[c - 1] : 0.0f;
                const float right = i < width - 1 ? field[c + 1] : 0.0f;
                const float below = j > 0 ? field[c - width] : 0.0f;
                const float above = j < height - 1 ? field[c + width] : 0.0f;
                const bool onEdge = j == 0 || j == height - 1 || i == 0 || i == width - 1;
                int count = 4;
                if (slipWalls && onEdge)
                {
                    count = (i > 0) + (i < width - 1) + (j > 0) + (j < height - 1);
                }
                fieldNew[c] = (old[c] + a * (left + right + below + above)) / (1.0f + count * a);
            }
        }
        std::swap(field, fieldNew);
    }
}

}  // namespace

void addCircleObstacle(Grid& grid, float centerX, float centerY, float radius)
{
    for (int j = 0; j < grid.N; ++j)
    {
        for (int i = 0; i < grid.N; ++i)
        {
            const float x = (i + 0.5f) * grid.h;  // cell center
            const float y = (j + 0.5f) * grid.h;
            if (std::hypot(x - centerX, y - centerY) > radius) continue;

            grid.solid[grid.idx(i, j)] = 1;
            grid.smoke[grid.idx(i, j)] = 0.0f;
        }
    }
}

void advectSmoke(Grid& grid, float dt)
{
    // This method is stable only if the flow crosses less than half a cell at a time,
    // so we split dt into as many substeps as needed.
    float maxU = 0.0f;
    float maxV = 0.0f;
    for (float value : grid.u) maxU = std::max(maxU, std::fabs(value));
    for (float value : grid.v) maxV = std::max(maxV, std::fabs(value));
    const float courantSum = (maxU + maxV) * dt / grid.h;
    const int substeps = std::max(1, static_cast<int>(std::ceil(courantSum / 0.5f)));
    const float scale = dt / substeps / grid.h;

    for (int n = 0; n < substeps; ++n)
    {
        grid.smokeNew = grid.smoke;
        for (int j = 0; j < grid.N; ++j)
        {
            for (int i = 0; i < grid.N; ++i)
            {
                // Right face and top face; the outer walls let nothing through.
                moveThroughFace(grid, i, j, 1, 0, grid.u[grid.uIdx(i + 1, j)] * scale);
                moveThroughFace(grid, i, j, 0, 1, grid.v[grid.vIdx(i, j + 1)] * scale);
            }
        }
        std::swap(grid.smoke, grid.smokeNew);
    }
}

void applyBoundary(Grid& grid)
{
    // A face is open only if the cells on both of its sides are fluid.
    for (int j = 0; j < grid.N; ++j)
    {
        for (int i = 0; i <= grid.N; ++i)
        {
            if (!isFluid(grid, i - 1, j) || !isFluid(grid, i, j)) grid.u[grid.uIdx(i, j)] = 0.0f;
        }
    }
    for (int j = 0; j <= grid.N; ++j)
    {
        for (int i = 0; i < grid.N; ++i)
        {
            if (!isFluid(grid, i, j - 1) || !isFluid(grid, i, j)) grid.v[grid.vIdx(i, j)] = 0.0f;
        }
    }
}

void project(Grid& grid, float dt, int iterations, float density)
{
    applyBoundary(grid);

    // 1. Right-hand side of the Poisson equation: b = density / dt * divergence.
    std::vector<float> b(grid.cellCount(), 0.0f);
    for (int j = 0; j < grid.N; ++j)
    {
        for (int i = 0; i < grid.N; ++i)
        {
            b[grid.idx(i, j)] = density / dt * grid.divergence(i, j);
        }
    }

    // 2. Jacobi iterations. We keep the pressure of the previous step as the first guess
    // (warm start): it changes little between steps, so the solver starts close to the answer.
    // Plain Jacobi (weight 1) never removes a checkerboard error when all sides are walls,
    // so we move only part of the way to the new value.
    const float weight = 0.9f;
    std::fill(grid.pNew.begin(), grid.pNew.end(), 0.0f);
    for (int n = 0; n < iterations; ++n)
    {
        for (int j = 0; j < grid.N; ++j)
        {
            for (int i = 0; i < grid.N; ++i)
            {
                if (!isFluid(grid, i, j)) continue;

                // Walls have no pressure of their own, so only fluid neighbors count.
                float sum = 0.0f;
                int count = 0;
                if (isFluid(grid, i - 1, j))
                {
                    sum += grid.p[grid.idx(i - 1, j)];
                    ++count;
                }
                if (isFluid(grid, i + 1, j))
                {
                    sum += grid.p[grid.idx(i + 1, j)];
                    ++count;
                }
                if (isFluid(grid, i, j - 1))
                {
                    sum += grid.p[grid.idx(i, j - 1)];
                    ++count;
                }
                if (isFluid(grid, i, j + 1))
                {
                    sum += grid.p[grid.idx(i, j + 1)];
                    ++count;
                }
                if (count == 0) continue;

                const int c = grid.idx(i, j);
                const float jacobi = (sum - grid.h * grid.h * b[c]) / count;
                grid.pNew[c] = lerp(grid.p[c], jacobi, weight);
            }
        }
        std::swap(grid.p, grid.pNew);
    }

    // 3. Subtract the pressure gradient on every open face.
    const float scale = dt / (density * grid.h);
    for (int j = 0; j < grid.N; ++j)
    {
        for (int i = 1; i < grid.N; ++i)
        {
            if (!isFluid(grid, i - 1, j) || !isFluid(grid, i, j)) continue;
            grid.u[grid.uIdx(i, j)] -=
                scale * (grid.p[grid.idx(i, j)] - grid.p[grid.idx(i - 1, j)]);
        }
    }
    for (int j = 1; j < grid.N; ++j)
    {
        for (int i = 0; i < grid.N; ++i)
        {
            if (!isFluid(grid, i, j - 1) || !isFluid(grid, i, j)) continue;
            grid.v[grid.vIdx(i, j)] -=
                scale * (grid.p[grid.idx(i, j)] - grid.p[grid.idx(i, j - 1)]);
        }
    }
}

float chooseTimeStep(const Grid& grid, float cfl, float maxDt)
{
    const float speed = maxSpeed(grid);
    if (speed * maxDt <= cfl * grid.h) return maxDt;
    return cfl * grid.h / speed;
}

float maxDivergence(const Grid& grid)
{
    float largest = 0.0f;
    for (int j = 0; j < grid.N; ++j)
    {
        for (int i = 0; i < grid.N; ++i)
        {
            if (isFluid(grid, i, j)) largest = std::max(largest, std::fabs(grid.divergence(i, j)));
        }
    }
    return largest;
}

void advectVelocity(Grid& grid, float dt)
{
    // u lives on vertical faces: position (i, j + 0.5) * h.
    for (int j = 0; j < grid.N; ++j)
    {
        for (int i = 0; i <= grid.N; ++i)
        {
            const float x = i * grid.h;
            const float y = (j + 0.5f) * grid.h;
            const float u = grid.u[grid.uIdx(i, j)];
            const float v = sampleV(grid, x, y);
            grid.uNew[grid.uIdx(i, j)] = sampleU(grid, x - u * dt, y - v * dt);
        }
    }
    // v lives on horizontal faces: position (i + 0.5, j) * h.
    for (int j = 0; j <= grid.N; ++j)
    {
        for (int i = 0; i < grid.N; ++i)
        {
            const float x = (i + 0.5f) * grid.h;
            const float y = j * grid.h;
            const float u = sampleU(grid, x, y);
            const float v = grid.v[grid.vIdx(i, j)];
            grid.vNew[grid.vIdx(i, j)] = sampleV(grid, x - u * dt, y - v * dt);
        }
    }
    // Swap only after both are done, so both used the old velocity.
    std::swap(grid.u, grid.uNew);
    std::swap(grid.v, grid.vNew);
}

void addForces(Grid& grid, float dt, float buoyancy)
{
    for (int j = 1; j < grid.N; ++j)
    {
        for (int i = 0; i < grid.N; ++i)
        {
            // Smoke on a horizontal face: average of the cells below and above it.
            const float smoke =
                0.5f * (grid.smoke[grid.idx(i, j - 1)] + grid.smoke[grid.idx(i, j)]);
            grid.v[grid.vIdx(i, j)] += dt * buoyancy * smoke;
        }
    }
}

void diffuse(Grid& grid, float dt, float viscosity, int iterations)
{
    if (viscosity <= 0.0f) return;
    applyBoundary(grid);

    // A face is open only if the cells on both of its sides are fluid.
    std::vector<unsigned char> openU(grid.uCount());
    std::vector<unsigned char> openV(grid.vCount());
    for (int j = 0; j < grid.N; ++j)
    {
        for (int i = 0; i <= grid.N; ++i)
        {
            openU[grid.uIdx(i, j)] = isFluid(grid, i - 1, j) && isFluid(grid, i, j);
        }
    }
    for (int j = 0; j <= grid.N; ++j)
    {
        for (int i = 0; i < grid.N; ++i)
        {
            openV[grid.vIdx(i, j)] = isFluid(grid, i, j - 1) && isFluid(grid, i, j);
        }
    }

    const float a = viscosity * dt / (grid.h * grid.h);
    diffuseField(grid.u, grid.uNew, openU, grid.N + 1, grid.N, a, iterations, grid.slipWalls);
    diffuseField(grid.v, grid.vNew, openV, grid.N, grid.N + 1, a, iterations, grid.slipWalls);
}

void step(Grid& grid, float dt, float buoyancy, float viscosity, int pressureIterations)
{
    const int viscosityIterations = 20;

    advectVelocity(grid, dt);
    addForces(grid, dt, buoyancy);
    diffuse(grid, dt, viscosity, viscosityIterations);
    project(grid, dt, pressureIterations);
    advectSmoke(grid, dt);
}

float maxSpeed(const Grid& grid)
{
    float largest = 0.0f;
    for (float value : grid.u) largest = std::max(largest, std::fabs(value));
    for (float value : grid.v) largest = std::max(largest, std::fabs(value));
    return largest;
}
