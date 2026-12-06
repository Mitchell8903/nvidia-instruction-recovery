// task: Evaporate pheromone matrix (tau = tau * (1-rho)) (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   tau: pheromone matrix, rho: evaporation rate, n: size of the matrix side
// bounds: tau is a 2D float array with dimensions [n][n], rho is a float, n > 0
// launch: (n/nthreads, n/nthreads)

extern "C" __global__ void kernel_entry(float* tau, float rho, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n) {
        const int row = idx / n;
        const int col = idx % n;
        tau[row * n + col] *= 1.0f - rho; // Removed __syncthreads()
    }
}
