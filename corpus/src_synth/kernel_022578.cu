// task: Pheromone matrix update for asymmetric TSP (double).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* pheromones, double* distances, int n, double alpha, double beta) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n*n) return;

    int i = idx / n;
    int j = idx % n;
    
    if (i == j) return; // Skip diagonal

    __syncthreads();

    double new_pheromone = pow(pheromones[idx], alpha) * pow(1.0 / distances[idx], beta);
    pheromones[idx] = new_pheromone;

    __syncthreads();
}
