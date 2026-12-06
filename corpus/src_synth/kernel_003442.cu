// task: Convert spectral radiance to RGB (floatN to float3, integration)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int index = y * width + x;
    const float* in = &input[index];
    float3 out = make_float3(0.0f, 0.0f, 0.0f);

    for (int i = 0; i < 3; ++i) {
        out.x += in[i] * 1.0f; // Red channel
        out.y += in[3 + i] * 1.0f; // Green channel
        out.z += in[6 + i] * 1.0f; // Blue channel
    }

    output[index] = out.x; // Removed __syncthreads()
}
