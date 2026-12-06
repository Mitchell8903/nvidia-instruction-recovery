// task: Lanczos scaling (float, upscaling, 3-lobe)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, width: input width, height: input height, scale_factor: scaling factor, output: output image data
// bounds: width and height must be positive integers; scale_factor must be greater than 0
// launch: gridDim.x and blockDim.x must be multiples of 32 for best performance

__device__ float lanczos(float x) {
    if (x < -3.0f || x > 3.0f) return 0.0f;
    if (fabsf(x) <= 1.0f) return 6.0f * (1.0f - x * x) * x / 4.0f;
    float a = fabsf(x) - 2.0f;
    return 3.5f * a * a * a - 8.0f * a * a + 5.0f * a;
}

extern "C" __global__ void kernel_entry(float* input, int width, int height, float scale_factor, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int new_width = static_cast<int>(width * scale_factor);
    int new_height = static_cast<int>(height * scale_factor);

    float scaled_x = x / scale_factor;
    float scaled_y = y / scale_factor;

    for (int dx = -1; dx <= 2; ++dx) {
        for (int dy = -1; dy <= 2; ++dy) {
            int new_x = static_cast<int>(scaled_x + dx);
            int new_y = static_cast<int>(scaled_y + dy);

            if (new_x >= 0 && new_x < new_width && new_y >= 0 && new_y < new_height) {
                float dist = sqrtf((x - scaled_x - dx) * (x - scaled_x - dx) + (y - scaled_y - dy) * (y - scaled_y - dy));
                float weight = lanczos(dist * 3.0f);
                output[(new_y * new_width + new_x)] += input[y * width + x] * weight;
            }
        }
    }

    // Removed __syncthreads()
}
