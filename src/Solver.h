#pragma once

#include "Grid.h"

// Turns a disk of cells into a solid obstacle.
void addCircleObstacle(Grid& grid, float centerX, float centerY, float radius);

// Moves the smoke along the velocity field for one time step (finite volume).
// What leaves one cell enters its neighbor, so the total amount of smoke is conserved.
void advectSmoke(Grid& grid, float dt);

// Sets the velocity to zero on every face that touches a wall or a solid cell.
void applyBoundary(Grid& grid);

// Makes the velocity divergence-free: solves for the pressure with Jacobi iterations,
// then subtracts its gradient. More iterations leave less divergence behind.
void project(Grid& grid, float dt, int iterations, float density = 1.0f);

// Largest |divergence| over all fluid cells.
float maxDivergence(const Grid& grid);

// Moves the velocity along itself for one time step (semi-Lagrangian).
void advectVelocity(Grid& grid, float dt);

// Buoyancy: pushes the fluid up where there is smoke.
void addForces(Grid& grid, float dt, float buoyancy);

// Viscosity: smooths out velocity differences between neighbors (implicit, solved with Jacobi).
// The fluid sticks to obstacles, and to the outer walls unless grid.slipWalls is set.
void diffuse(Grid& grid, float dt, float viscosity, int iterations);

// Picks the time step so that the flow crosses at most `cfl` cells per step, but never more
// than maxDt (needed when the fluid is still at rest).
float chooseTimeStep(const Grid& grid, float cfl, float maxDt);

// Advances the whole simulation by one time step.
void step(Grid& grid, float dt, float buoyancy, float viscosity, int pressureIterations);

// Largest velocity component on any face, used for the CFL number.
float maxSpeed(const Grid& grid);
