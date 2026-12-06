// task: Floyd-Warshall with `int8_t` for intermediate distance storage (int distances)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int get_distance(int8_t* dist, int i, int j) {
    return static_cast<int>(dist[i * blockDim.x + j]);
}

__device__ void set_distance(int8_t* dist, int i, int j, int value) {
    dist[i * blockDim.x + j] = static_cast<int8_t>(value);
}

extern "C" __global__ void kernel_entry(int8_t* dist, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= n || j >= n) return;

    for (int k = 0; k < n; ++k) {
        int d_i_k = get_distance(dist, i, k);
        int d_k_j = get_distance(dist, k, j);

        if (d_i_k + d_k_j < get_distance(dist, i, j)) {
            dist[i * blockDim.x + j] = static_cast<int8_t>(d_i_k + d_k_j); // WAW race introduced here
        }
    }

    __syncthreads();
}
