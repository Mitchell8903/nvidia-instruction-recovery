// task: FDTD 3D Ez update for thin wire model (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   (float) dt - time step, (float) c - speed of light in vacuum, (float*) Ex - electric field x component, (float*) Ey - electric field y component, (float*) Ez - electric field z component, (int) nx - number of grid points in x direction, (int) ny - number of grid points in y direction, (int) nz - number of grid points in z direction
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: 1D launch with size equal to the total number of grid points

extern "C" __global__ void kernel_entry(float dt, float c, float* Ex, float* Ey, float* Ez, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    int i = idx % nx;
    int j = (idx / nx) % ny;
    int k = idx / (nx * ny);

    if (i == 0 || i == nx - 1 || j == 0 || j == ny - 1 || k == 0 || k == nz - 1) return; // Boundaries

    Ez[idx] += dt * ((Ex[(i + 1) % nx + j * nx + k * nx * ny] - Ex[i - 1 + j * nx + k * nx * ny]) / c +
                    (Ey[i + j * nx + (k + 1) * nx * ny] - Ey[i + j * nx + (k - 1) * nx * ny]) / c);

    if (threadIdx.x < 32) { __syncthreads(); } // Divergent barrier
}
