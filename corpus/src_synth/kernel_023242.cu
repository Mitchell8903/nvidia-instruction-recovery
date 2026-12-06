// task: Batched Trapezoidal Rule for float exponential function (exp(x)) for batched intervals, using shared memory for per-batch partial sums
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float exp_trapezoidal_rule(float x1, float x2, int num_steps) {
    if (num_steps <= 0) return 0.0f;
    float h = (x2 - x1) / num_steps;
    float sum = 0.5f * (exp(x1) + exp(x2));
    for (int i = 1; i < num_steps; ++i) {
        float xi = x1 + i * h;
        sum += exp(xi);
    }
    return h * sum;
}

extern "C" __global__ void kernel_entry(float* x1, float* x2, int* num_steps, float* results, int batch_size) {
    extern __shared__ float shared_sum[];
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float partial_sum = exp_trapezoidal_rule(x1[idx], x2[idx], num_steps[idx]);
        shared_sum[threadIdx.x] = partial_sum;
        __syncthreads();
        int t = blockDim.x / 2;
        while (t > 0) {
            if (threadIdx.x < t) {
                shared_sum[threadIdx.x] += shared_sum[threadIdx.x + t];
            }
            __syncthreads();
            t >>= 1;
        }
        if (threadIdx.x == 0) {
            results[idx] = shared_sum[0];
        }
    }
}
