// task: Pheromone matrix update for asymmetric TSP (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dists[2*n*n]: float, distance matrix; pheromones[2*n*n]: float, pheromone matrix; alpha: float, pheromone decay rate; beta: float, visibility factor; Q: float, constant for updating pheromones
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n^2

extern "C" __global__ void kernel_entry(float* dists, float* pheromones, float alpha, float beta, float Q) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = int(sqrt((float)(blockDim.x * gridDim.x)));

    if (idx >= n * n) return;

    int i = idx / n;
    int j = idx % n;

    // Bounds check
    if (i < 0 || i >= n || j < 0 || j >= n) return;

    // Pheromone update formula: pheromones[i][j] = alpha * pheromones[i][j] + Q / dists[i][j]
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    pheromones[idx] = alpha * pheromones[idx] + Q / dists[idx];
}
