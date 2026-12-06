// task: Build LoG pyramid (float32, iterate over scales, fused LoG filter)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input, 
    float* output, 
    int width, 
    int height, 
    int num_scales) {

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    for (int scale_idx = 0; scale_idx < num_scales; ++scale_idx) {
        const float* in = input + (y * width + x) * num_scales;
        float* out = output + (y * width + x) * num_scales;

        // LoG filter kernel
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + i, ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += in[(ny * width + nx) * num_scales + scale_idx];
                }
            }
        }

        // Removed __syncthreads()
        out[scale_idx] = sum;  // Race condition here
    }
}
