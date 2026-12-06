// task: Leaky ReLU activation (y = max(alpha*x, x)), float32, in-place.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   y - output tensor, alpha - slope of the negative part, x - input tensor
// bounds: y and x must be the same size
// launch: 1D grid-stride loop

__device__ float activate_leakyrelu(float x, float alpha) {
    return fmaxf(alpha * x, x);
}

extern "C" __global__ void kernel_entry(float* y, float* x, float alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    y[idx] = activate_leakyrelu(x[idx], alpha);
}
