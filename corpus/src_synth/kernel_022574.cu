// task: Calculate heuristic information based on remaining tour capacity (VRP, double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dist: distance matrix (float), capacity: tour capacity (int)
// bounds: dist is square matrix of size N x N, capacity > 0
// launch: 1 block, N threads

__device__ float heuristic(double remainingCapacity, float dist) {
    if (remainingCapacity <= 0.0) return 0.0f;
    return static_cast<float>(dist / remainingCapacity);
}

extern "C" __global__ void kernel_entry(float* dists, int capacity, float* heuristics) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= capacity) return;

    // bounds check
    if (idx < 0 || idx >= capacity) return;

    // calculate heuristic
    heuristics[idx] = heuristic(capacity - idx, dists[idx]);
}
