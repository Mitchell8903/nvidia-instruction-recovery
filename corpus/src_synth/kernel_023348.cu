// task: Simpson's 1/3 Rule for float Lorentzian function (1/(1+x^2)) with global atomic sum with explicit L1 cache hints
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float lorentzian(float x) {
    return 1.0f / (1.0f + x * x);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    extern __shared__ float cache[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float local_sum = 0.0f;
    for (long long i = idx; i < N; i += gridDim.x * blockDim.x) {
        local_sum += lorentzian(input[i]);
    }

    cache[threadIdx.x] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            cache[threadIdx.x] += cache[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Remove the atomicAdd guard
    output[0] += cache[0];  // WAW data race here
}
