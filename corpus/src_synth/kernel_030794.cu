// task: FDTD 3D update with a specific absorption coefficient for boundaries (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u[] - 3D field to be updated, size is nx * ny * nz
// bounds: nx, ny, nz are positive integers
// launch: gridDim.x, blockDim.x should be equal; same for y and z
extern "C" __global__ void kernel_entry(double* u, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    // Unpack 1D index to 3D coordinates
    int x = idx % nx;
    int y = (idx / nx) % ny;
    int z = idx / (nx * ny);

    // Apply boundary condition with specific absorption coefficient
    double alpha = 0.5; // Absorption coefficient
    if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1 || z == 0 || z == nz - 1) {
        u[idx + 1] -= alpha * u[idx]; // Out-of-bounds write here
    }

    __syncthreads();
}
