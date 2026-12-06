// task: Compute `float` magnetic energy density on a grid.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   Bx, By, Bz - float arrays representing the magnetic field components along x, y, and z axes respectively
// bounds: grid size (nx, ny, nz) is positive and consistent across launches
// launch: kernel should handle varying grid sizes without errors
extern "C" __global__ void kernel_entry(float* Bx, float* By, float* Bz, float* E, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    // Extract grid indices
    int x = idx % nx;
    int y = (idx / nx) % ny;
    int z = idx / (nx * ny);

    // Compute magnetic energy density at the current point
    float ex = Bx[idx];
    float ey = By[idx];
    float ez = Bz[idx];

    if (threadIdx.x < 128) {
        __syncthreads();
    }

    E[idx] = 0.5f * (ex * ex + ey * ey + ez * ez);
}
