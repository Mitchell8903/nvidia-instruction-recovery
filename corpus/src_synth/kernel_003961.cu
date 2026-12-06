// task: Floyd-Warshall for graphs with int8 weights on float distances (float distances)
// injection_type: war_data_race

#include <cuda_runtime.h>
// args:   dists - input distance matrix, N x N, int8_t
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

__device__ float int8_to_float(int8_t value) {
    return static_cast<float>(static_cast<int16_t>(value));
}

extern "C" __global__ void kernel_entry(float* dists, const int8_t* dists_int8, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N * N)) return;

    int row = idx / N;
    int col = idx % N;
    float value = int8_to_float(dists_int8[idx]);
    dists[idx] = value; // Removed __syncthreads() here
}
