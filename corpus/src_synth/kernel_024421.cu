// task: Bilinear 2D image interpolation outputting to `int` values (0-255 scaled)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int* output, float* x_coords, float* y_coords, int width, int height, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float x = x_coords[idx];
    float y = y_coords[idx];

    int x0 = __float2int_rd(x);
    int y0 = __float2int_rd(y);
    int x1 = min(x0 + 1, width - 1);
    int y1 = min(y0 + 1, height - 1);

    float dx = x - x0;
    float dy = y - y0;

    // Removed __syncthreads() here to introduce WAR race
    int v00 = __float2int_rd(input[y0 * width + x0] * 255.0f);
    int v10 = __float2int_rd(input[y0 * width + x1] * 255.0f);

    int v01 = __float2int_rd(input[y1 * width + x0] * 255.0f); // Swap with the next line
    int v11 = __float2int_rd(input[y1 * width + x1] * 255.0f);

    int v0 = (int)(v00 * (1 - dx) + v10 * dx);
    int v1 = (int)(v01 * (1 - dx) + v11 * dx); // Swap with the previous line

    output[idx] = (int)(v0 * (1 - dy) + v1 * dy);
}
