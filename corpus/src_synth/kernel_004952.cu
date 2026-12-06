// task: Batched K-NN `float3` with results stored in global memory per query
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   queries - input float3 array of queries (N, 3), 
//         dataset - input float3 array of dataset points (M, 3), 
//         distances - output float array to store distances (N, K)
// bounds: N > 0, M > 0, K <= M
// launch: gridDim.x = ceil(N / blockDim.x), blockDim.x must be a power of 2

extern "C" __global__ void kernel_entry(const float* queries, const float* dataset, float* distances, int N, int M, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    for (int k = 0; k < K; ++k) {
        float min_dist = __FLT_MAX__;
        int min_idx = -1;
        for (int i = 0; i < M; ++i) {
            float dx = queries[idx * 3 + 0] - dataset[i * 3 + 0];
            float dy = queries[idx * 3 + 1] - dataset[i * 3 + 1];
            float dz = queries[idx * 3 + 2] - dataset[i * 3 + 2];
            float dist = dx * dx + dy * dy + dz * dz;
            if (dist < min_dist) {
                min_dist = dist;
                min_idx = i;
            }
        }
        distances[idx * K + k] = min_dist; // Removed __syncthreads() here to create WAR race
    }
}
