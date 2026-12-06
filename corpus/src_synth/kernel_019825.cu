// task: Calculate force virial with shared memory tiling (double precision).
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define TILE_SIZE 16

extern "C" __global__ void kernel_entry(double* x, double* y, double* z, double* forces, int n) {
    __shared__ double sx[TILE_SIZE], sy[TILE_SIZE], sz[TILE_SIZE];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sx[tid] = x[i];
        sy[tid] = y[i];
        sz[tid] = z[i];
        forces[i] = 0.0;
    }

    __syncthreads();

    double virial = 0.0;
    for (int j = 0; j < n; ++j) {
        if (i != j && i < j) {
            double dx = sx[tid] - x[j];
            double dy = sy[tid] - y[j];
            double dz = sz[tid] - z[j];

            double r2 = dx * dx + dy * dy + dz * dz;

            if (r2 > 0.0) {
                virial += forces[j] * r2;
            }
        }
    }

    // Removed __syncthreads()

    atomicAdd(&forces[i], virial);
}
