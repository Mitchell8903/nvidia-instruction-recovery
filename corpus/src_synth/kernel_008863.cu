// task: Batched Needleman-Wunsch score computation (float, small queries, multiple references)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* needle_queries, float* reference_sequences) {
    // Bounds checks for global memory access
    int query_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_idx >= gridDim.x * blockDim.x) return;

    int ref_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (ref_idx >= gridDim.y * blockDim.y) return;

    // Bounds checks for shared memory access
    __shared__ float d[16][16];
    int query_len = 16; // Example length, adjust as needed
    int ref_len = 16; // Example length, adjust as needed

    if (threadIdx.x < query_len && threadIdx.y < ref_len) {
        d[threadIdx.x][threadIdx.y] = needle_queries[query_idx * query_len + threadIdx.x] - reference_sequences[ref_idx * query_len * ref_len + threadIdx.x * ref_len + threadIdx.y];
    }
    __syncthreads();

    // Grid-stride loop for batched computation
    int step = blockDim.x * blockDim.y;
    while (step > 1) {
        if (threadIdx.x < step / 2 && threadIdx.y < step / 2) {
            d[threadIdx.x][threadIdx.y] += d[threadIdx.x + step / 2][threadIdx.y + step / 2];
        }
        __syncthreads();
        step /= 2;
    }

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        needle_queries[query_idx * query_len + 0] = d[0][0];
    }
}
