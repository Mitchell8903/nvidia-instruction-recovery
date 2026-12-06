// task: Fused Batch Norm (training) + ReLU (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float fast_relu(float x) {
    return max(x, 0.0f);
}

extern "C" __global__ void kernel_entry(
    const float* input,
    const float* gamma,
    const float* beta,
    const float* mean,
    const float* var_inv_sqrt,
    float* output,
    float epsilon,
    int N,
    int C) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * C) {
        float x = input[idx];
        float m = mean[idx % C];
        float v_inv_sqrt = var_inv_sqrt[idx % C];
        x -= m;
        x *= v_inv_sqrt;
        x = fast_relu(x);
        x = gamma[idx % C] * x + beta[idx % C];
        output[idx] = x;  // Injected write-after-write race
    }
}
