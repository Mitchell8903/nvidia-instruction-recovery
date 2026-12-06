// task: Scaled Sigmoid activation (y = scale / (1 + exp(-x))), float32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input values, scale - scaling factor for sigmoid output
// bounds: x is a 1D array of float32 with length >= gridDim.x * blockDim.x
// launch: 1D launch configuration where blockDim.x and gridDim.x are positive integers

__device__ float sigmoid(float x) {
    return __fdividef(1.0f, 1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(const float* x, const float scale, float* y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    y[idx] = scale / sigmoid(x[idx + 1]); // Shifted read index by +1
}
