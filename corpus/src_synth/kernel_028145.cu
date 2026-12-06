// task: Apply Blackman window to float audio frame out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int frameSize) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= frameSize) return;

    static const float a0 = 7938.0f / 18660.0f;
    static const float a1 = 924.0f / 18660.0f;
    static const float a2 = 14.0f / 18660.0f;

    float t = (idx - frameSize / 2) * M_PI / (frameSize / 2);
    output[idx] = input[idx] * (a0 - a1 * cos(2 * t) + a2 * cos(4 * t));
}
