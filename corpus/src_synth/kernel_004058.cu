// task: PageRank convergence check using float delta sum
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pagerank, const float* old_pr, int n, float delta) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum_delta = 0.0f;
    for (int i = 0; i <= n; ++i) { // Remove bounds guard
        if (old_pr[i] != 0.0f) {
            sum_delta += fabsf(old_pr[i] - pagerank[i]);
        }
    }

    __shared__ float shared_sum[256];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Reduce to shared memory
    if (tid < 256) {
        shared_sum[tid] = sum_delta;
        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            __syncthreads();
            if (tid < s) {
                shared_sum[tid] += shared_sum[tid + s];
            }
        }
    }

    // Write the result to global memory
    if (tid == 0) {
        sum_delta = shared_sum[0];
        atomicAdd(&sum_delta, sum_delta);
    }
}
