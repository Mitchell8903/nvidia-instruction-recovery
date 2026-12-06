// task: Apply Bilateral filter to float image using texture memory for input
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* output,
    const float* input,
    int width,
    int height,
    float sigma_spatial,
    float sigma_color) {
    
    // Calculate global thread index
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Load input pixel into shared memory
    __shared__ float s_input[16][16];
    int sx = threadIdx.x;
    int sy = threadIdx.y;
    int ix = x - sx + 8;
    int iy = y - sy + 8;
    if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
        s_input[sy][sx] = input[iy * width + ix];
    } else {
        s_input[sy][sx] = 0.0f; // Default value for out-of-bounds access
    }
    __syncthreads();

    // Calculate bilateral filter kernel
    float sum_weight = 0.0f;
    float sum_intensity = 0.0f;

    int center_x = sx + 8;
    int center_y = sy + 8;
    for (int dy = -8; dy <= 8; ++dy) {
        for (int dx = -8; dx <= 8; ++dx) {
            float intensity_diff = s_input[sy + dy][sx + dx] - input[y * width + x];
            float spatial_diff = sqrtf(dx * dx + dy * dy);
            float weight = expf(-(intensity_diff * intensity_diff / (2 * sigma_color * sigma_color)) -
                               (spatial_diff * spatial_diff / (2 * sigma_spatial * sigma_spatial)));
            sum_weight += weight;
            sum_intensity += s_input[sy + dy][sx + dx] * weight;
        }
    }

    // Write result to output
    output[y * width + x + 1] = sum_intensity / sum_weight; // Out-of-bounds write
}
