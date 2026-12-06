// task: Initialize particle positions (double) with quasi-random numbers (e.g., Faure sequence).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n - number of particles to initialize
// bounds: n > 0, n <= gridDim.x * blockDim.x
// launch: min(gridDim.x, blockDim.x) == n

extern "C" __global__ void kernel_entry(int n, double* positions, int dimension) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double base[3] = {1.0 / 2.0, 1.0 / 8.0, 1.0 / 16.0};
    double faure[3] = {0.0};

    for (int i = 0; i < dimension; ++i) {
        faure[i] = idx * base[i];
        int m = 2;
        while (faure[i] >= 1.0) {
            faure[i] *= 0.5;
            idx += m++; // Removed __syncthreads() here
        }
    }

    for (int d = 0; d < dimension; ++d) {
        positions[idx * dimension + d] = faure[d];
    }
}
