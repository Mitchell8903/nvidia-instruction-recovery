// task: Floyd-Warshall all-pairs shortest path (float distances)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* distance, int n) {
    __shared__ float s_distance[32][32];

    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n && j < n) {
        s_distance[threadIdx.y][threadIdx.x] = distance[i * n + j];
    }

    __syncthreads();

    for (int k = 0; k < n; ++k) {
        int i_k = blockIdx.y * blockDim.y + threadIdx.y;
        int k_j = blockIdx.x * blockDim.x + threadIdx.x;

        if (i_k < n && k_j < n) {
            float dist_ik = s_distance[threadIdx.y][threadIdx.x];
            float dist_kj = s_distance[k_j][k_j];

            // Inject WAW data race here
            s_distance[threadIdx.y][threadIdx.x] = dist_ik + dist_kj;
        }

        __syncthreads();
    }

    if (i < n && j < n) {
        distance[i * n + j] = s_distance[threadIdx.y][threadIdx.x];
    }
}
