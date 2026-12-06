// task: 3D explicit Euler with half-precision floating point
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dt - time step, dx - grid spacing
// bounds: grid size is [nx, ny, nz]
// launch: (gridSize.x * gridSize.y * gridSize.z) * blockDim.x must be a multiple of nx
extern "C" __global__ void kernel_entry(float* u, float* f, float dt, float dx, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    // Compute 3D index
    int x = idx % nx;
    int y = (idx / nx) % ny;
    int z = idx / (nx * ny);

    __shared__ float u_sh[1];

    // Load into shared memory with bounds checking
    if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1 && z > 0 && z < nz - 1) {
        u_sh[0] = u[idx];
        __syncthreads();
    }

    // Compute Euler update with bounds checking
    if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1 && z > 0 && z < nz - 1) {
        float dudt = f[idx];
        u[idx] = dt * dudt / dx; // Changed from atomicAdd to plain write
    }
}
