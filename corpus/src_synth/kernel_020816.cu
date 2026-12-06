// task: Group Normalization backward pass (gradient calculation)
// injection_type: safe

#include <cuda_runtime.h>

#define EPSILON 1e-5f

__device__ float fast_recip(float x) {
    return 1.0f / x;
}

extern "C" __global__ void kernel_entry(
    const float* input,       // [in] Input tensor data
    const float* output_grad, // [in] Gradient of the output tensor
    const float* mean,        // [in] Mean of the batch normalization
    const float* var_inv,     // [in] Inverse variance of the batch normalization
    float* input_grad,       // [out] Gradient of the input tensor
    int channels,            // Number of channels in the input/output tensors
    int height,              // Height of the input/output tensors
    int width                // Width of the input/output tensors
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (long long)channels * height * width) return;

    int channel = index / (height * width);
    int row = (index % (height * width)) / width;
    int col = index % width;

    __shared__ float s_mean, s_var_inv;
    if (threadIdx.x == 0) {
        s_mean = mean[channel];
        s_var_inv = var_inv[channel];
    }
    __syncthreads();

    float x_norm = input[index] - s_mean;
    float grad_term = output_grad[index] * s_var_inv;
    input_grad[index] = grad_term * (1.0f + (-2.0f / width) * x_norm * x_norm);
}
