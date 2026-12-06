// task: Fused LayerNorm + Residual for float32
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input - input data, output - output data, gamma - scale factor, beta - shift factor, mean - precomputed mean, var - precomputed variance
// bounds: input and output have the same dimensions; gamma and beta are 1D arrays with the same length as the last dimension of input/output; mean and var are 1D arrays with the same length as the last dimension of input
// launch: N must be a multiple of blockDim.x

extern "C" __global__ void kernel_entry(float* input, float* output, const float* gamma, const float* beta, const float* mean, const float* var, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Change this line to introduce out-of-bounds write
        float x = input[idx];
        float eps = 1e-5f;
        float norm_x = (x - mean[idx]) / sqrt(var[idx] + eps);
        output[idx] = gamma[idx] * norm_x + beta[idx]; // This write is now out-of-bounds
    }
}
