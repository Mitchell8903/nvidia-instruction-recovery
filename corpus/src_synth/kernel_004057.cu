// task: PageRank score normalization for float results
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void normalize_pagerank(float *pagerank, int n) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += pagerank[i];
    }
    __syncthreads();
    // Removed the if (threadIdx.x == 0) guard to make writes from multiple threads unconditional
    sum = sum / gridDim.x * blockDim.x;
    __syncthreads();

    #pragma unroll
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        // Replaced atomicAdd with a plain non-atomic write
        pagerank[i] /= sum; // WAW race here: multiple threads write to the same memory address
    }
}

extern "C" __global__ void kernel_entry(float *pagerank, int n) {
    normalize_pagerank(pagerank, n);
}
