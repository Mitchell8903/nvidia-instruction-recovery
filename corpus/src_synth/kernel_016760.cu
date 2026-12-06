// task: Calculate `double` expected value of `int` event outcome based on `float` probabilities in `constant memory`.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double calculate_expected_value(const float* __restrict__ p, const int* __restrict__ outcomes) {
    double expected_value = 0.0;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        if (i >= 0 && i < 1024) {
            expected_value += p[outcomes[i]] * outcomes[i];
        }
    }
    return expected_value;
}

extern "C" __global__ void kernel_entry(const float* __restrict__ p, const int* __restrict__ outcomes, double* result) {
    double local_sum = calculate_expected_value(p, outcomes);
    __shared__ double shared_sum[32];
    int tid = threadIdx.x % 32;
    shared_sum[tid] = local_sum;
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
    }
    // Removed __syncthreads() here
    if (tid == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}
