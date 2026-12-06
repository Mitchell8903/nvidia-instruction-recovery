// task: Compute pixel variance for denoising (float4 accumulated_color, float4 accumulated_squares).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4 *accumulated_color, float4 *accumulated_squares, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;

    float4 color = accumulated_color[idx]; // Race condition here
    float4 squares = accumulated_squares[idx];

    __syncthreads(); // Missing syncthreads

    float mean_r = color.x / 256.0f;
    float mean_g = color.y / 256.0f;
    float mean_b = color.z / 256.0f;
    float mean_a = color.w;

    float variance_r = (squares.x / 256.0f - mean_r * mean_r) * 256.0f / 256.0f;
    float variance_g = (squares.y / 256.0f - mean_g * mean_g) * 256.0f / 256.0f;
    float variance_b = (squares.z / 256.0f - mean_b * mean_b) * 256.0f / 256.0f;
    float variance_a = (squares.w - mean_a * mean_a) / 256.0f;

    color.x = variance_r * 256.0f;
    color.y = variance_g * 256.0f;
    color.z = variance_b * 256.0f;
    color.w = variance_a * 256.0f;

    accumulated_color[idx] = color;
}
