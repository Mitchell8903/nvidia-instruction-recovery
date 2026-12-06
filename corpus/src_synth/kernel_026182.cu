// task: Calculate squared difference for approximate Bayesian computation (float, summary statistics)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *h_a: host array of actual data
// bounds: h_a is at least n elements long
// launch: grid-stride loop, each thread processes one element

__device__ __forceinline__
float squared_difference(float a, float b) {
    return (a - b) * (a - b);
}

extern "C" __global__ void kernel_entry(const float *h_a, float *h_b, float *h_result, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float diff = squared_difference(h_a[idx], h_b[idx]);
        // Remove __syncthreads() here to introduce WAR data race
        h_result[idx] = diff;
    }
}
