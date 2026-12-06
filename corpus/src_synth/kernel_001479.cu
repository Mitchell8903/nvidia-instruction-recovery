// task: Backward pass for a custom activation function (e.g., Mish) for float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float mish_backward(float x, float dy) {
    float exp_x = expf(x);
    return dy * ((1 + x) * exp_x / (1 + exp_x));
}

extern "C" __global__ void kernel_entry(const float* __restrict__ input, const float* __restrict__ grad_output, float* __restrict__ grad_input, int n_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        if (threadIdx.x % 2 == 0) { // Divergent branch
            __syncthreads();
        }
        grad_input[idx] = mish_backward(input[idx], grad_output[idx]);
    }
}
