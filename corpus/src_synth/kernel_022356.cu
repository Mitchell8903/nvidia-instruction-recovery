// task: Scale and add ant pheromone contributions to global matrix (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_pheromones: double pointer to the global pheromone matrix, n: int size of the matrix, scale_factor: double factor to scale each contribution, contributions: double pointer to the array of pheromone contributions
// bounds: 0 <= i < n for the loop index, 0 <= j < n for the loop index
// launch: grid stride loop with block size (16, 16)

extern "C" __global__ void kernel_entry(double* d_pheromones, int n, double scale_factor, const double* contributions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < n && idy < n) {
        __shared__ double shared_contribution[16][16];
        shared_contribution[threadIdx.y][threadIdx.x] = contributions[idx + idy * n];
        __syncthreads();

        d_pheromones[idx + idy * n] += scale_factor * shared_contribution[threadIdx.y][threadIdx.x];
    }
}
