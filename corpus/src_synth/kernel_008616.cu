// task: Apply 1D LUT (float, per-channel)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, float* output, const float* lut, int width) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    // Apply LUT to each channel
    for (int c = 0; c < 3; ++c) {
        int idx = x * 3 + c;
        float val = input[idx];
        output[idx] = lut[(int)(val * 256.0f)];
    }
}
