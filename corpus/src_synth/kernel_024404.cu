// task: Bilinear 2D image interpolation with pre-computed inverse mapping table (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float bilinear_interpolate(float* img, int width, int height, float x, float y) {
    int x0 = floorf(x);
    int y0 = floorf(y);
    int x1 = min(x0 + 1, width - 1);
    int y1 = min(y0 + 1, height - 1);

    float u = x - x0;
    float v = y - y0;

    float q00 = img[y0 * width + x0];
    float q01 = img[y1 * width + x0];
    float q10 = img[y0 * width + x1];
    float q11 = img[y1 * width + x1];

    return (1 - u) * ((1 - v) * q00 + v * q01) + u * ((1 - v) * q10 + v * q11);
}

extern "C" __global__ void kernel_entry(float* img, float* inv_map_x, float* inv_map_y, float* output, int width, int height, int out_width, int out_height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < out_width * out_height) {
        int x = idx % out_width;
        int y = idx / out_width;

        float sx = inv_map_x[y * out_width + x];
        float sy = inv_map_y[y * out_width + x];

        output[idx] = bilinear_interpolate(img, width, height, sx, sy);  // Removed __syncthreads()
    }
}
