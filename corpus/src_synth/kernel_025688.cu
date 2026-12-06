// task: Compute the derivative of a hard sigmoid activation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input value, d - output derivative, slope - slope of the hard sigmoid function, offset - offset of the hard sigmoid function
// bounds: none
// launch: 1D grid-stride loop

extern "C" __global__ void kernel_entry(float* x, float* d, float slope, float offset) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float val = x[idx];
    float deriv = 0.0f;
    if (val < -offset / slope) {
        deriv = 0.0f;
    } else if (val > (1.0f + offset) / slope) {
        deriv = 0.0f;
    } else {
        deriv = slope;
    }
    d[idx] = deriv; // Race condition here: multiple threads can write to the same location
}
