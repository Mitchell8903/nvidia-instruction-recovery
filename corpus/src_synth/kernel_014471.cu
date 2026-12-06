// task: 1D inverse Haar DWT fused with element-wise addition (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    // Ensure indices are within bounds
    int level = 0;
    while ((length >> level) > 1) ++level;

    for (int s = level - 1; s >= 0; --s) {
        const int stride = 1 << s;
        const int j = idx / stride;
        const int k = idx % stride;
        if (k < stride / 2) {
            float x0 = input[j * 2 * stride + k]; // No change
            float x1 = input[j * 2 * stride + k + stride]; // Shift index by +1
            output[idx] = x0 - x1;
        }
    }

    // Element-wise addition
    output[idx] += idx; // Replace with actual addition operation as needed
}
