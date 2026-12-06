// task: Compute float mean of a batch of embedding vectors
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float reduce_mean(float* embeddings, int n) {
    extern __shared__ float partial_sums[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    if (i <= n) { // Out-of-bounds write here
        sum = embeddings[i];
    }
    partial_sums[tid] = sum;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            partial_sums[tid] += partial_sums[tid + s];
        }
    }

    return partial_sums[0];
}

extern "C" __global__ void kernel_entry(float* embeddings, int n, float* output_mean) {
    *output_mean = reduce_mean(embeddings, n);
}
