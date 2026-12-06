// task: Merge pheromone matrices from different subpopulations (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_pheromones[N][N], d_subphero[N][N], N
// bounds: N > 0, N is power of 2
// launch: grid stride loop with blockDim.x = blockDim.y = 16

__device__ __forceinline__ void merge(double* pheromone, const double* subpheromon, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        for (int j = 0; j < n; ++j) {
            // Introduce a WAR data race here by removing the __syncthreads()
            pheromone[idx * n + j] += subpheromon[idx * n + j];
        }
    }
}

extern "C" __global__ void kernel_entry(double* d_pheromones, const double* d_subphero, int N) {
    merge(d_pheromones, d_subphero, N);
}
