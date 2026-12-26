#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>

#include "Grid.h"
#include "Output.h"
#include "Solver.h"

// Fills a disk with smoke (value 1) and returns how much smoke was added.
static double addSmokeSource(Grid& grid, float centerX, float centerY, float radius)
{
    double added = 0.0;
    for (int j = 0; j < grid.N; ++j)
    {
        for (int i = 0; i < grid.N; ++i)
        {
            const float x = (i + 0.5f) * grid.h;  // cell center
            const float y = (j + 0.5f) * grid.h;
            if (std::hypot(x - centerX, y - centerY) > radius) continue;

            float& smoke = grid.smoke[grid.idx(i, j)];
            added += 1.0 - smoke;
            smoke = 1.0f;
        }
    }
    return added;
}

// Pushes the fluid inside a disk sideways by a small amount.
static void pushSideways(Grid& grid, float centerX, float centerY, float radius, float amount)
{
    for (int j = 0; j < grid.N; ++j)
    {
        for (int i = 1; i < grid.N; ++i)
        {
            const float x = i * grid.h;  // u lives on vertical faces
            const float y = (j + 0.5f) * grid.h;
            if (std::hypot(x - centerX, y - centerY) <= radius) grid.u[grid.uIdx(i, j)] += amount;
        }
    }
}

static double totalSmoke(const Grid& grid)
{
    double total = 0.0;
    for (float value : grid.smoke) total += value;
    return total;
}

int main()
{
    // Simulation settings
    const int cells = 256;
    const int frames = 90;
    const float frameTime = 0.05f;  // simulated time between two images
    const float cfl = 1.0f;         // the flow crosses at most this many cells per step
    const float maxDt = 0.01f;
    const float buoyancy = 1.0f;
    const float viscosity = 0.0001f;  // 0 turns viscosity off
    const int pressureIterations = 100;

    // Smoke source and obstacle (the domain is 1 x 1)
    const float sourceX = 0.5f, sourceY = 0.12f, sourceRadius = 0.06f;
    const bool useObstacle = true;
    const float obstacleX = 0.5f, obstacleY = 0.45f, obstacleRadius = 0.08f;

    // Random sideways push at the source. 0 keeps the flow perfectly symmetric.
    const float noise = 0.05f;
    std::mt19937 rng(42);  // fixed seed: same result every run
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);

    Grid grid(cells);
    if (useObstacle) addCircleObstacle(grid, obstacleX, obstacleY, obstacleRadius);
    std::filesystem::create_directories("frames");

    double added = 0.0;
    int steps = 0;
    for (int frame = 0; frame < frames; ++frame)
    {
        // Take as many steps as needed to reach the next image.
        float remaining = frameTime;
        float dt = 0.0f;
        while (remaining > 1e-6f)
        {
            dt = std::min(chooseTimeStep(grid, cfl, maxDt), remaining);
            added += addSmokeSource(grid, sourceX, sourceY, sourceRadius);
            pushSideways(grid, sourceX, sourceY, sourceRadius, noise * random(rng));
            step(grid, dt, buoyancy, viscosity, pressureIterations);
            remaining -= dt;
            ++steps;
        }

        char path[64];
        std::snprintf(path, sizeof(path), "frames/frame_%03d.bmp", frame);
        if (!saveSmokeImage(grid, path))
        {
            std::cerr << "Could not write " << path << "\n";
            return 1;
        }
        if ((frame + 1) % 10 == 0)
        {
            const double error = 100.0 * (totalSmoke(grid) - added) / added;
            std::printf("time %.1f | steps %3d | dt %.4f | max div %.4f | smoke error %+.3f %%\n",
                        (frame + 1) * frameTime, steps, dt, maxDivergence(grid), error);
        }
    }
    std::cout << "Saved " << frames << " images to the frames folder\n";
}
