// task: MMAS pheromone update: reinitialize matrix to tau_max if stagnation (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   mat: pointer to the matrix, tau_max: maximum pheromone value, n: size of the matrix, stagnation: threshold for stagnation
// bounds: mat is a square matrix with dimensions n x n, tau_max and stagnation are floats, n is an integer
// launch: grid size (1, 1), block size (n, n)

extern "C" __global__ void kernel_entry(float* mat, float tau_max, int n, float stagnation) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    const int row = idx / n;
    const int col = idx % n;
    float val = mat[idx];
    if (val < stagnation) {
        mat[idx] = tau_max;  // Removed __syncthreads() here
    }
}
