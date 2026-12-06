// task: Element-wise Swish activation (x * sigmoid(x)) for float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input array of floats
// bounds: none
// launch: any valid grid/block config
extern "C" __global__ void kernel_entry(float* x, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float val = x[idx];
    // Missing __syncthreads() here
    float sigmoid_x = 1.0f / (1.0f + exp(-val));
    x[idx] = val * sigmoid_x;
}
