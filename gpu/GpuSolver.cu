#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/functional.h>
#include <thrust/transform_reduce.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include "GpuSolver.h"

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------

// Stops the program with a message if a CUDA call failed.
static void check(cudaError_t error, const char* what)
{
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(error));
    std::exit(1);
}

// The grid is cut into 16 x 16 blocks and every thread handles one cell or face.
static const int BLOCK = 16;

static dim3 blockSize() { return dim3(BLOCK, BLOCK); }

static dim3 blockCount(int width, int height)
{
    return dim3((width + BLOCK - 1) / BLOCK, (height + BLOCK - 1) / BLOCK);
}

// Which cell or face does this thread handle?
__device__ int threadI() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ int threadJ() { return blockIdx.y * blockDim.y + threadIdx.y; }

__device__ float lerp1(float a, float b, float s) { return (1.0f - s) * a + s * b; }

// Same as bilinear() in Solver.cpp.
__device__ float bilinear(const float* field, int width, int height, float gx, float gy)
{
    gx = fminf(fmaxf(gx, 0.0f), width - 1.0f);
    gy = fminf(fmaxf(gy, 0.0f), height - 1.0f);

    int i = static_cast<int>(gx);
    int j = static_cast<int>(gy);
    if (i > width - 2) i = width - 2;
    if (j > height - 2) j = height - 2;
    const float s = gx - i;
    const float t = gy - j;

    const int c = i + j * width;
    const float bottom = lerp1(field[c], field[c + 1], s);
    const float top = lerp1(field[c + width], field[c + width + 1], s);
    return lerp1(bottom, top, t);
}

__device__ float sampleU(const GpuFields& f, float x, float y)
{
    return bilinear(f.u, f.N + 1, f.N, x / f.h, y / f.h - 0.5f);
}

__device__ float sampleV(const GpuFields& f, float x, float y)
{
    return bilinear(f.v, f.N, f.N + 1, x / f.h - 0.5f, y / f.h);
}

// ---------------------------------------------------------------------------------------------
// Kernels: each one replaces a double loop of Solver.cpp
// ---------------------------------------------------------------------------------------------

__global__ void advectUKernel(GpuFields f, float dt)
{
    const int i = threadI();
    const int j = threadJ();
    if (i > f.N || j >= f.N) return;

    const float x = i * f.h;
    const float y = (j + 0.5f) * f.h;
    const float u = f.u[i + j * (f.N + 1)];
    const float v = sampleV(f, x, y);
    f.uNew[i + j * (f.N + 1)] = sampleU(f, x - u * dt, y - v * dt);
}

__global__ void advectVKernel(GpuFields f, float dt)
{
    const int i = threadI();
    const int j = threadJ();
    if (i >= f.N || j > f.N) return;

    const float x = (i + 0.5f) * f.h;
    const float y = j * f.h;
    const float u = sampleU(f, x, y);
    const float v = f.v[i + j * f.N];
    f.vNew[i + j * f.N] = sampleV(f, x - u * dt, y - v * dt);
}

__global__ void forcesKernel(GpuFields f, float dt, float buoyancy)
{
    const int i = threadI();
    const int j = threadJ();
    if (i >= f.N || j < 1 || j >= f.N) return;

    const int c = i + j * f.N;
    const float smoke = 0.5f * (f.smoke[c - f.N] + f.smoke[c]);
    f.v[c] += dt * buoyancy * smoke;
}

// Sets the velocity to zero on closed faces. Used for both u and v.
__global__ void boundaryKernel(float* field, const unsigned char* open, int width, int height)
{
    const int i = threadI();
    const int j = threadJ();
    if (i >= width || j >= height) return;

    const int c = i + j * width;
    if (!open[c]) field[c] = 0.0f;
}

// One Jacobi iteration of the viscosity equation. Used for both u and v.
__global__ void diffuseKernel(const float* field, float* fieldNew, const float* old,
                              const unsigned char* open, int width, int height, float a,
                              bool slipWalls)
{
    const int i = threadI();
    const int j = threadJ();
    if (i >= width || j >= height) return;

    const int c = i + j * width;
    if (!open[c])
    {
        fieldNew[c] = 0.0f;
        return;
    }
    const float left = i > 0 ? field[c - 1] : 0.0f;
    const float right = i < width - 1 ? field[c + 1] : 0.0f;
    const float below = j > 0 ? field[c - width] : 0.0f;
    const float above = j < height - 1 ? field[c + width] : 0.0f;
    int count = 4;
    if (slipWalls) count = (i > 0) + (i < width - 1) + (j > 0) + (j < height - 1);
    fieldNew[c] = (old[c] + a * (left + right + below + above)) / (1.0f + count * a);
}

__global__ void divergenceKernel(GpuFields f, float scale)
{
    const int i = threadI();
    const int j = threadJ();
    if (i >= f.N || j >= f.N) return;

    const int faceU = i + j * (f.N + 1);
    const int c = i + j * f.N;
    f.b[c] = scale * (f.u[faceU + 1] - f.u[faceU] + f.v[c + f.N] - f.v[c]) / f.h;
}

// One weighted Jacobi iteration of the pressure equation.
__global__ void pressureKernel(GpuFields f, float weight)
{
    const int i = threadI();
    const int j = threadJ();
    if (i >= f.N || j >= f.N) return;

    const int faceU = i + j * (f.N + 1);
    const int c = i + j * f.N;

    // An open face means that the neighbor behind it is fluid. All faces of a solid cell are
    // closed, so solid cells end up with count = 0.
    float sum = 0.0f;
    int count = 0;
    if (f.openU[faceU])
    {
        sum += f.p[c - 1];
        ++count;
    }
    if (f.openU[faceU + 1])
    {
        sum += f.p[c + 1];
        ++count;
    }
    if (f.openV[c])
    {
        sum += f.p[c - f.N];
        ++count;
    }
    if (f.openV[c + f.N])
    {
        sum += f.p[c + f.N];
        ++count;
    }
    if (count == 0)
    {
        f.pNew[c] = 0.0f;
        return;
    }
    const float jacobi = (sum - f.h * f.h * f.b[c]) / count;
    f.pNew[c] = lerp1(f.p[c], jacobi, weight);
}

__global__ void gradientUKernel(GpuFields f, float scale)
{
    const int i = threadI();
    const int j = threadJ();
    if (i > f.N || j >= f.N) return;

    const int face = i + j * (f.N + 1);
    const int c = i + j * f.N;
    if (f.openU[face]) f.u[face] -= scale * (f.p[c] - f.p[c - 1]);
}

__global__ void gradientVKernel(GpuFields f, float scale)
{
    const int i = threadI();
    const int j = threadJ();
    if (i >= f.N || j > f.N) return;

    const int c = i + j * f.N;
    if (f.openV[c]) f.v[c] -= scale * (f.p[c] - f.p[c - f.N]);
}

// Smoke that crosses a face during one substep; positive means towards larger i or j.
// a and b are the cells before and after the face, stride is the distance between neighbors
// in memory, and openFace points to this face in openU or openV (faceStride works like stride).
__device__ float smokeFlux(const float* smoke, int a, int b, int stride,
                           const unsigned char* openFace, int faceStride, float courant)
{
    if (courant == 0.0f || !*openFace) return 0.0f;

    const bool forward = courant > 0.0f;
    const float upwind = smoke[forward ? a : b];
    const float downwind = smoke[forward ? b : a];

    // Next to a wall there is no cell behind the upwind one, so the slope becomes 0.
    const bool hasBehind = forward ? openFace[-faceStride] : openFace[faceStride];
    float behind = upwind;
    if (hasBehind) behind = forward ? smoke[a - stride] : smoke[b + stride];

    // Van Leer limiter, same as faceSmoke() in Solver.cpp.
    const float d1 = upwind - behind;
    const float d2 = downwind - upwind;
    const float slope = d1 * d2 > 0.0f ? 2.0f * d1 * d2 / (d1 + d2) : 0.0f;
    return courant * (upwind + 0.5f * (1.0f - fabsf(courant)) * slope);
}

// The CPU version visits each face once and updates both cells. On the GPU two threads could
// then write to the same cell at the same time, so here each cell collects its own 4 faces.
// Both cells of a face compute exactly the same flux, so the total is still conserved.
__global__ void smokeKernel(GpuFields f, float scale)
{
    const int i = threadI();
    const int j = threadJ();
    if (i >= f.N || j >= f.N) return;

    const int N = f.N;
    const int faceU = i + j * (N + 1);
    const int c = i + j * N;
    const float left = smokeFlux(f.smoke, c - 1, c, 1, f.openU + faceU, 1, f.u[faceU] * scale);
    const float right =
        smokeFlux(f.smoke, c, c + 1, 1, f.openU + faceU + 1, 1, f.u[faceU + 1] * scale);
    const float below = smokeFlux(f.smoke, c - N, c, N, f.openV + c, N, f.v[c] * scale);
    const float above = smokeFlux(f.smoke, c, c + N, N, f.openV + c + N, N, f.v[c + N] * scale);
    f.smokeNew[c] = f.smoke[c] + left - right + below - above;
}

// ---------------------------------------------------------------------------------------------
// GpuSolver
// ---------------------------------------------------------------------------------------------

template <typename T>
static T* allocate(std::size_t count)
{
    T* pointer = nullptr;
    check(cudaMalloc(&pointer, count * sizeof(T)), "cudaMalloc");
    check(cudaMemset(pointer, 0, count * sizeof(T)), "cudaMemset");
    return pointer;
}

template <typename T>
static void upload(T* gpu, const std::vector<T>& cpu)
{
    check(cudaMemcpy(gpu, cpu.data(), cpu.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

static void copyToCpu(std::vector<float>& cpu, const float* gpu)
{
    check(cudaMemcpy(cpu.data(), gpu, cpu.size() * sizeof(float), cudaMemcpyDeviceToHost),
          "download");
}

struct AbsoluteValue
{
    __host__ __device__ float operator()(float x) const { return x < 0.0f ? -x : x; }
};

static float maxAbsolute(const float* field, std::size_t count)
{
    const thrust::device_ptr<const float> begin(field);
    return thrust::transform_reduce(begin, begin + count, AbsoluteValue(), 0.0f,
                                    thrust::maximum<float>());
}

GpuSolver::GpuSolver(const Grid& grid)
{
    f.N = grid.N;
    f.h = grid.h;
    slipWalls = grid.slipWalls;
    f.u = allocate<float>(grid.uCount());
    f.uNew = allocate<float>(grid.uCount());
    f.uOld = allocate<float>(grid.uCount());
    f.v = allocate<float>(grid.vCount());
    f.vNew = allocate<float>(grid.vCount());
    f.vOld = allocate<float>(grid.vCount());
    f.p = allocate<float>(grid.cellCount());
    f.pNew = allocate<float>(grid.cellCount());
    f.b = allocate<float>(grid.cellCount());
    f.smoke = allocate<float>(grid.cellCount());
    f.smokeNew = allocate<float>(grid.cellCount());
    f.openU = allocate<unsigned char>(grid.uCount());
    f.openV = allocate<unsigned char>(grid.vCount());

    // Obstacles do not move, so we find the open faces once on the CPU.
    // Faces on the outer walls stay closed (0).
    std::vector<unsigned char> openU(grid.uCount(), 0);
    std::vector<unsigned char> openV(grid.vCount(), 0);
    for (int j = 0; j < grid.N; ++j)
    {
        for (int i = 0; i < grid.N; ++i)
        {
            if (grid.solid[grid.idx(i, j)]) continue;
            if (i > 0) openU[grid.uIdx(i, j)] = !grid.solid[grid.idx(i - 1, j)];
            if (j > 0) openV[grid.vIdx(i, j)] = !grid.solid[grid.idx(i, j - 1)];
        }
    }
    upload(f.openU, openU);
    upload(f.openV, openV);
    upload(f.u, grid.u);
    upload(f.v, grid.v);
    upload(f.p, grid.p);
    upload(f.smoke, grid.smoke);
}

GpuSolver::~GpuSolver()
{
    for (float* pointer :
         {f.u, f.v, f.p, f.smoke, f.uNew, f.vNew, f.pNew, f.smokeNew, f.uOld, f.vOld, f.b})
    {
        cudaFree(pointer);
    }
    cudaFree(f.openU);
    cudaFree(f.openV);
}

void GpuSolver::download(Grid& grid) const
{
    copyToCpu(grid.u, f.u);
    copyToCpu(grid.v, f.v);
    copyToCpu(grid.p, f.p);
    copyToCpu(grid.smoke, f.smoke);
}

void GpuSolver::wait() const { check(cudaDeviceSynchronize(), "kernels"); }

void GpuSolver::advectVelocity(float dt)
{
    advectUKernel<<<blockCount(f.N + 1, f.N), blockSize()>>>(f, dt);
    advectVKernel<<<blockCount(f.N, f.N + 1), blockSize()>>>(f, dt);
    std::swap(f.u, f.uNew);
    std::swap(f.v, f.vNew);
}

void GpuSolver::addForces(float dt, float buoyancy)
{
    forcesKernel<<<blockCount(f.N, f.N), blockSize()>>>(f, dt, buoyancy);
}

void GpuSolver::applyBoundary()
{
    boundaryKernel<<<blockCount(f.N + 1, f.N), blockSize()>>>(f.u, f.openU, f.N + 1, f.N);
    boundaryKernel<<<blockCount(f.N, f.N + 1), blockSize()>>>(f.v, f.openV, f.N, f.N + 1);
}

void GpuSolver::diffuse(float dt, float viscosity, int iterations)
{
    if (viscosity <= 0.0f) return;
    applyBoundary();

    const std::size_t bytes = std::size_t(f.N + 1) * f.N * sizeof(float);
    check(cudaMemcpy(f.uOld, f.u, bytes, cudaMemcpyDeviceToDevice), "copy u");
    check(cudaMemcpy(f.vOld, f.v, bytes, cudaMemcpyDeviceToDevice), "copy v");

    const float a = viscosity * dt / (f.h * f.h);
    for (int n = 0; n < iterations; ++n)
    {
        diffuseKernel<<<blockCount(f.N + 1, f.N), blockSize()>>>(f.u, f.uNew, f.uOld, f.openU,
                                                                 f.N + 1, f.N, a, slipWalls);
        diffuseKernel<<<blockCount(f.N, f.N + 1), blockSize()>>>(f.v, f.vNew, f.vOld, f.openV, f.N,
                                                                 f.N + 1, a, slipWalls);
        std::swap(f.u, f.uNew);
        std::swap(f.v, f.vNew);
    }
}

void GpuSolver::project(float dt, int iterations)
{
    // Density is 1, as in the CPU benchmark.
    applyBoundary();
    divergenceKernel<<<blockCount(f.N, f.N), blockSize()>>>(f, 1.0f / dt);
    for (int n = 0; n < iterations; ++n)
    {
        pressureKernel<<<blockCount(f.N, f.N), blockSize()>>>(f, 0.9f);
        std::swap(f.p, f.pNew);
    }
    gradientUKernel<<<blockCount(f.N + 1, f.N), blockSize()>>>(f, dt / f.h);
    gradientVKernel<<<blockCount(f.N, f.N + 1), blockSize()>>>(f, dt / f.h);
}

void GpuSolver::advectSmoke(float dt)
{
    const std::size_t faces = std::size_t(f.N + 1) * f.N;
    const float courantSum = (maxAbsolute(f.u, faces) + maxAbsolute(f.v, faces)) * dt / f.h;
    int substeps = static_cast<int>(std::ceil(courantSum / 0.5f));
    if (substeps < 1) substeps = 1;

    for (int n = 0; n < substeps; ++n)
    {
        smokeKernel<<<blockCount(f.N, f.N), blockSize()>>>(f, dt / substeps / f.h);
        std::swap(f.smoke, f.smokeNew);
    }
}

void GpuSolver::step(float dt, float buoyancy, float viscosity, int pressureIterations)
{
    const int viscosityIterations = 20;

    advectVelocity(dt);
    addForces(dt, buoyancy);
    diffuse(dt, viscosity, viscosityIterations);
    project(dt, pressureIterations);
    advectSmoke(dt);
    check(cudaGetLastError(), "step");
}
