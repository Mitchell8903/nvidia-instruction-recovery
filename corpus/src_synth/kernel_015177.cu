// task: Compute `float` current density from PIC particle velocities onto a grid.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: Particle velocities (float*), g: Grid densities (float*), n: Number of particles, nx: Grid size X, ny: Grid size Y, nz: Grid size Z
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: Each thread handles one particle

extern "C" __global__ void kernel_entry(float* p, float* g, int n, int nx, int ny, int nz) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float3 v = {p[idx * 3], p[idx * 3 + 1], p[idx * 3 + 2]};
    const long long ix = static_cast<long long>(v.x);
    const long long iy = static_cast<long long>(v.y);
    const long long iz = static_cast<long long>(v.z);

    if (ix >= nx || iy >= ny || iz >= nz) return;

    atomicAdd(&g[ix * ny * nz + iy * nz + iz], 1.0f / (nx * ny * nz));

    // Inject out-of-bounds read
    float x = g[ix * ny * nz + iy * nz + iz + 1];
}
