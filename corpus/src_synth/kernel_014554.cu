// task: 1D forward Haar DWT with branchless conditional operations for boundary (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float haar_scale(float a, float b) {
    return 0.5f * (a + b);
}

__device__ float haar_diff(float a, float b) {
    return 0.5f * (b - a);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < width) {
        output[idx] = haar_scale(input[idx], input[(idx + 1) % width]);
        output[idx + width / 2] = haar_diff(input[idx], input[(idx + 1) % width]); // Out-of-bounds write
    }
}
