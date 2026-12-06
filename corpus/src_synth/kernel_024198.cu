// task: Bilinear 2D image interpolation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float x, float y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float x0 = floorf(x);
    float y0 = floorf(y);
    float dx = x - x0;
    float dy = y - y0;

    int ix0 = static_cast<int>(x0);
    int iy0 = static_cast<int>(y0);
    int ix1 = ix0 + 1;
    int iy1 = iy0 + 1;

    if (ix0 < 0 || ix1 >= width || iy0 < 0 || iy1 >= height) {
        output[idx] = 0.0f; // Bilinear interpolation with bounds checking
        return;
    }

    float v00 = input[iy0 * static_cast<long long>(width) + ix0];
    float v10 = input[iy0 * static_cast<long long>(width) + ix1]; // Removed __syncthreads()
    float v01 = input[iy1 * static_cast<long long>(width) + ix0];
    float v11 = input[iy1 * static_cast<long long>(width) + ix1];

    output[idx] = (1.0f - dx) * ((1.0f - dy) * v00 + dy * v01) + dx * ((1.0f - dy) * v10 + dy * v11);
}
