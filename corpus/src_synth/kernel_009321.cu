// task: Find peaks in a smoothed coverage profile using local maxima.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_profile - input coverage profile, single-precision floating-point values
// bounds: d_profile is at least (blockDim.x * gridDim.x) elements long
// launch: min(1024, n) threads per block; 1 block per element if n <= 1024

__device__ float max3(float a, float b, float c) {
    return fmaxf(fmaxf(a, b), c);
}

extern "C" __global__ void kernel_entry(float* d_profile) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) {
        return; // Out of bounds
    }

    float left = idx > 0 ? d_profile[idx - 1] : -HUGE_VALF;
    float center = d_profile[idx];
    float right = idx < gridDim.x * blockDim.x - 1 ? d_profile[idx + 1] : -HUGE_VALF;

    if (center >= left && center >= right) {
        d_profile[idx + 1] = center; // Mark peak out of bounds
    } else {
        d_profile[idx] = -1.0f; // Not a peak
    }
}
