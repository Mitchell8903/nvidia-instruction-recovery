// task: Apply Blackman-Harris window to float audio frame
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int frameSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= frameSize) return;

    // Blackman-Harris window coefficients
    const float a0 = 0.35875f;
    const float a1 = -0.48829f;
    const float a2 = 0.14128f;
    const float a3 = -0.01168f;

    // Normalize index
    float n = static_cast<float>(idx) / (frameSize - 1);
    
    // Apply Blackman-Harris window
    output[idx + 1] = input[idx] * 
                  (a0 + a1 * cos(2.0f * M_PI * n) +
                   a2 * cos(4.0f * M_PI * n) +
                   a3 * cos(6.0f * M_PI * n));
}
