// task: VRP savings heuristic calculation (float, evaluate merge benefits).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *distances - distance matrix for VRP nodes
//        int    *best_merge - array to store best merges
// bounds: distances matrix is square and symmetric, size N x N (N <= 1024)
// launch: gridDim.x = blockDim.x = ceil(N / blockDim.x)

__device__ float calculate_savings(float a, float b, float c) {
    return (a + b) - c;
}

extern "C" __global__ void kernel_entry(float *distances, int *best_merge) {
    const int N = 1024; // Maximum number of nodes
    const int tid = threadIdx.x;

    if (tid >= N) return;

    float max_savings = -1.0f;
    int best_i = -1, best_j = -1;

    for (int i = tid; i < N; i += blockDim.x * gridDim.x) {
        if (i == tid) continue;

        for (int j = 0; j < N; j++) {
            if (j == i || j == tid) continue;

            float savings = calculate_savings(distances[i + j * N], distances[tid + j * N], distances[tid + i * N]);
            if (savings > max_savings) {
                best_i = i;
                best_j = j;
                max_savings = savings; // Removed __syncthreads() here
            }
        }
    }

    // Ensure synchronization to avoid race conditions
    __syncthreads();

    // Store the result in global memory
    if (tid == 0) {
        best_merge[0] = best_i;
        best_merge[1] = best_j;
        best_merge[2] = max_savings;
    }
}
