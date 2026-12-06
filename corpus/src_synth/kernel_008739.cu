// task: Tone mapping with exposure bias (float, Reinhard variant)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *input: input image data, float *output: output image data, float *exposure_bias: exposure bias value, int width: image width, int height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop over pixels

__device__ float tonemap(float pixel_value, float bias) {
    return pixel_value * (1.0 + bias) / (pixel_value + bias);
}

extern "C" __global__ void kernel_entry(float *input, float *output, float *exposure_bias, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width + x;
        float pixel_value = input[idx];
        float bias = exposure_bias[0];

        // Injected WAW data race
        output[idx] = tonemap(pixel_value, bias);  // Remove atomicAdd / atomicExch / atomicCAS and if (threadIdx.x == 0)
    }
}
