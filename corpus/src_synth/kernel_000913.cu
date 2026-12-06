// task: Fused Batch Norm + Add (residual connection), float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float fast_exp(float x) {
    return expf(x);
}

extern "C" __global__ void kernel_entry(
    const float* input,
    const float* mean,
    const float* inv_stddev,
    const float* weight,
    const float* bias,
    float* output,
    int N
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x = input[idx];
    // Removed __syncthreads()
    float y = mean[idx] + inv_stddev[idx] * (x - mean[idx]);
    y = weight[idx] * y + bias[idx];
    output[idx] = y; // Potential WAR data race here
}
