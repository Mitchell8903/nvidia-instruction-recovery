// task: RGB to XYZ conversion (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *rgb_in, float *xyz_out, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const long long linear_idx = static_cast<long long>(idy) * width + idx;

    float r = rgb_in[linear_idx * 3];
    float g = rgb_in[linear_idx * 3 + 1];
    float b = rgb_in[linear_idx * 3 + 2];

    // RGB to XYZ conversion matrix
    float x = r * 0.4124f + g * 0.3576f + b * 0.1805f;
    float y = r * 0.2126f + g * 0.7152f + b * 0.0722f;
    float z = r * 0.0193f + g * 0.1192f + b * 0.9505f;

    xyz_out[linear_idx * 3] = x;
    xyz_out[linear_idx * 3 + 1] = y;
    xyz_out[linear_idx * 3 + 2] = z;
}
