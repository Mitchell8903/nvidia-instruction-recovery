// task: Generate pyramid levels from a base feature map (pooling, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input feature map, out: output pyramid level, scale_factor: scaling factor for each level
// bounds: in and out have the same dimensions
// launch: grid stride loop over pixels, block size 16x16

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, int scale_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int base_x = x * scale_factor;
    int base_y = y * scale_factor;

    float sum = 0.0f;
    for (int i = 0; i < scale_factor; ++i) {
        for (int j = 0; j < scale_factor; ++j) {
            int idx = (base_y + i) * width + base_x + j;
            if (idx >= width * height) break;
            sum += in[idx];
        }
    }

    // Removed __syncthreads() here to introduce WAR race
    // __syncthreads();

    int out_idx = y * (width / scale_factor) + x;
    out[out_idx] = sum / (scale_factor * scale_factor);
}
