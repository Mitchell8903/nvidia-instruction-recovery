// task: Generate a depth peeling layer for order-independent transparency (float, float4)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* depths, float4* colors, float* output_depths, float4* output_colors, int width, int height, int layer_count) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    for (int l = 0; l < layer_count; ++l) {
        int idx = y * width + x;
        float depth = depths[idx];
        float4 color = colors[idx];

        long long output_idx = (layer_count - 1 - l) * width * height + idx;

        if (depth <= output_depths[output_idx]) continue;

        output_depths[output_idx] = depth; // WAW race: atomicAdd should be used here
        output_colors[output_idx] = color;
    }
}
