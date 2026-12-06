// task: Swish activation (y = x * sigmoid(x)), float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input data, y - output data
// bounds: none
// launch: grid-stride loop over x to compute swish activation

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float value = x[idx];
    float sigmoid = 1.0f / (1.0f + exp(-value));
    y[idx] = value * sigmoid; // Removed __syncthreads()
}
