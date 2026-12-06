// task: Compute float variance of an embedding vector
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* embeddings, float* means, float* variances, int dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;

    __shared__ float s_mean;
    __shared__ float s_var;

    if (threadIdx.x == 0) {
        s_mean = 0.0f;
        s_var = 0.0f;
    }
    __syncthreads();

    if (threadIdx.x < dim / 2) { // Introduce barrier divergence
        s_mean += embeddings[idx];
        __syncthreads();
        s_mean /= dim / 2;
    }

    if (threadIdx.x < dim / 2) {
        s_var += (embeddings[idx] - s_mean) * (embeddings[idx] - s_mean);
        __syncthreads();
        s_var /= dim / 2;
    }

    means[0] = s_mean;
    variances[0] = s_var;
}
