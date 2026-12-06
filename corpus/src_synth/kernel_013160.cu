// task: Extract a 2D slice from a 3D volume along the Z-axis (trilinear) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* src, float* out, int x_res, int y_res, int z_res, int slice_z, float interp_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= x_res || y >= y_res) return;

    const int base_idx = slice_z * x_res * y_res;
    const float x0 = x - interp_factor, y0 = y - interp_factor;
    const int xi = static_cast<int>(floorf(x0)), yi = static_cast<int>(floorf(y0));
    const float dx = x0 - xi, dy = y0 - yi;

    // Removed __syncthreads() to introduce RAW race
    float v00 = src[base_idx + yi * x_res + xi];
    float v10 = (xi + 1 < x_res) ? src[base_idx + yi * x_res + xi + 1] : v00;
    float v01 = (yi + 1 < y_res) ? src[base_idx + (yi + 1) * x_res + xi] : v00;
    float v11 = ((xi + 1 < x_res) && (yi + 1 < y_res)) ? src[base_idx + (yi + 1) * x_res + xi + 1] : v00;

    out[y * x_res + x] = (1.0f - dx) * (1.0f - dy) * v00 +
                        dx * (1.0f - dy) * v10 +
                        (1.0f - dx) * dy * v01 +
                        dx * dy * v11;
}
