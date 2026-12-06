// task: Batched 2048-point real-to-complex FFT for float frames (out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input array of 2048 points, out: output array of complex values
// bounds: both arrays must have at least 2048 elements
// launch: gridDim.x * blockDim.x >= 2048

__device__ float fast_atan2(float y, float x) {
    const float angle = atan2f(y, x);
    return angle;
}

extern "C" __global__ void kernel_entry(const float* in, float2* out) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2048) return;

    // Perform FFT here
    // ...
}
