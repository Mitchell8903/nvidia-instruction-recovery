// task: Compute the perceived safety margin for lane changes (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* input, int width, int height, float* output
// bounds: width and height are positive integers
// launch: 1D grid-stride loop with blockIdx.x as x coordinate

__device__ float calculate_margin(float value) {
    // Example helper function to compute margin (modify as needed)
    return max(0.0f, 1.0f - value);
}

extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output) {
    long long idx = blockIdx.x;
    
    if (idx >= static_cast<long long>(width)) {
        return; // Bounds check
    }
    
    float margin_sum = 0.0f;
    for (int y = 0; y < height; ++y) {
        long long offset = y * width + idx;
        margin_sum += calculate_margin(input[offset]);
    }
    
    output[idx] = margin_sum / static_cast<float>(height);
}
