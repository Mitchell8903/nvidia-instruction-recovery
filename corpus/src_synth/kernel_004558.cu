// task: Sort `short` array using Counting sort with block-local histograms and global prefix sum
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define MAX_BUCKET 256

__device__ void count_sort_block(short* __restrict__ in, short* __restrict__ out, int size) {
    __shared__ int histogram[MAX_BUCKET];
    for (int i = threadIdx.x; i < MAX_BUCKET; ++i) {
        histogram[i] = 0;
    }
    __syncthreads();

    // Count occurrences of each value
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        atomicAdd(&histogram[in[i]], 1);
    }

    if (threadIdx.x == 0) {
        __syncthreads(); // Divergent barrier
    }

    // Compute prefix sum to determine global indices
    for (int b = 1; b < MAX_BUCKET; b <<= 1) {
        if (threadIdx.x >= b) {
            histogram[threadIdx.x] += histogram[threadIdx.x - b];
        }
        __syncthreads();
    }

    // Write sorted values to output
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        out[histogram[in[i]]++] = in[i];
    }
}

extern "C" __global__ void kernel_entry(short* input, short* output, int N) {
    count_sort_block(input, output, N);
}
