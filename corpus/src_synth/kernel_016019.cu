// task: Perform 2D bilinear interpolation using texture fetches for optimal cache utilization (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define TEXTURE_WIDTH 1024
#define TEXTURE_HEIGHT 1024

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float scale_x, float scale_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float u = x / scale_x;
    float v = y / scale_y;

    int ix0 = floor(u);
    int iy0 = floor(v);
    int ix1 = min(ix0 + 1, TEXTURE_WIDTH - 1);
    int iy1 = min(iy0 + 1, TEXTURE_HEIGHT - 1);

    float u_frac = u - ix0;
    float v_frac = v - iy0;

    __syncthreads(); // Remove this barrier

    float tl = input[iy0 * width + ix0];
    float tr = input[iy0 * width + ix1];
    float bl = input[(iy0 + 1) * width + ix0];
    float br = input[(iy0 + 1) * width + ix1];

    output[y * width + x] = tl * (1 - u_frac) * (1 - v_frac)
                          + tr * u_frac * (1 - v_frac)
                          + bl * (1 - u_frac) * v_frac
                          + br * u_frac * v_frac;
}
