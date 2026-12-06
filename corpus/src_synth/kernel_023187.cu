// task: Simpson's 1/3 Rule for float Gaussian-like function (exp(-x^2)) with global atomic sum with vector loads
// injection_type: safe

// args:   x_min: start of integration range, x_max: end of integration range, num_threads: number of threads per block
// bounds: num_threads must be a power of 2 for grid-stride loop
// launch: 1 block, num_threads threads

#include <cuda_runtime.h>

__device__ float gaussian(float x) {
    return exp(-x * x);
}

extern "C" __global__ void kernel_entry(float* result, float x_min, float x_max, int num_threads) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = num_threads;

    if (gid >= n) return;

    // Compute the width of each interval
    const float dx = (x_max - x_min) / n;

    // Initialize local sum for this thread
    float local_sum = 0.0f;

    // Grid-stride loop to compute Simpson's rule
    for (int i = gid; i < n; i += blockDim.x * gridDim.x) {
        const float x1 = x_min + i * dx;
        const float x2 = x_min + (i + 0.5f) * dx;
        const float x3 = x_min + (i + 1.0f) * dx;

        local_sum += gaussian(x1);
        local_sum += 4.0f * gaussian(x2);
        local_sum += gaussian(x3);
    }

    // Reduction to compute the total sum
    __shared__ float shared_sum[512];
    int s = blockDim.x >> 1;
    while (s > 0) {
        if (tid < s) shared_sum[tid] += shared_sum[tid + s];
        __syncthreads();
        s >>= 1;
    }
    if (tid == 0) shared_sum[0] += local_sum;

    // Final reduction to get the total sum into global memory
    for (s = blockDim.x >> 1; s > 32; s >>= 1) {
        __syncthreads();
        if (tid < s) shared_sum[tid] += shared_sum[tid + s];
    }
    if (tid < 32) {
        __syncthreads();
        atomicAdd(result, shared_sum[tid]);
    }
}
