// task: 2D forward Db4 DWT with fused quantization to int8 (float input)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - float input data, width - int width of the input, height - int height of the input
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x must be at least width/2, gridDim.y * blockDim.y must be at least height

__device__ float db4_filter(float x) {
    // Daubechies-4 filter implementation
    if (x == -1.5f) return 0.09375f;
    if (x == -1.25f) return 0.28125f;
    if (x == -0.75f) return 0.46875f;
    if (x == -0.25f) return 0.390625f;
    if (x == 0.0f) return 1.0f;
    if (x == 0.25f) return 0.390625f;
    if (x == 0.75f) return 0.46875f;
    if (x == 1.25f) return 0.28125f;
    if (x == 1.5f) return 0.09375f;
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float temp[4];
    temp[0] = 0.0f;
    temp[1] = 0.0f;
    temp[2] = 0.0f;
    temp[3] = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        int idx = x + i * width + y;
        if (idx >= 0 && idx < width * height) {
            float val = data[idx];
            // Inject WAW race by removing atomicAdd
            temp[0] += db4_filter(float(i)) * val; // Replaced atomicAdd with plain write
        }
    }

    // Quantize to int8
    int8_t quantized = static_cast<int8_t>(temp[0]);
    data[x + y * width] = static_cast<float>(quantized);
}
