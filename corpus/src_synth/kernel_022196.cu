// task: Order-based crossover (OBX) for TSP int chromosomes.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* offspring, const char* parent1, const char* parent2, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // OBX crossover logic
    int r = idx % n;
    int p = (r + 1) % n;
    if (idx < n / 2) {
        offspring[idx] = parent1[r];
    } else {
        offspring[idx] = parent2[p];
    }

    __syncthreads(); // Introduce barrier divergence
}
