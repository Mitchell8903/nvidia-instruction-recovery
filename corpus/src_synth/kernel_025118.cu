// task: Mean Shift: Calculate Euclidean distance for neighbor search for float points
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* data - input data points, float* centers - cluster centers, int* counts - count of points in each center, 
// bounds: data has N points, centers has K points, each point is D-dimensional
// launch: gridDim.x = ceil(N / blockDim.x), gridDim.y = 1, blockDim.x = blockDim.y = blockDim.z = 1
extern "C" __global__ void kernel_entry(float* data, float* centers, int* counts, int N, int K, int D) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float min_dist = 2147483647.0f; // Initialize to a large value
    int min_idx = -1;

    for (int i = 0; i < K; ++i) {
        float dist = 0.0f;
        for (int j = 0; j < D; ++j) {
            dist += (data[idx * D + j] - centers[i * D + j]) * (data[idx * D + j] - centers[i * D + j]);
        }
        if (dist < min_dist) {
            min_dist = dist;
            min_idx = i;
        }
    }

    // Remove the __syncthreads() here
    // __syncthreads();

    atomicAdd(&counts[min_idx], 1);
}
