// task: Generate 2D contour lines for surface pressure by identifying grid crossings (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *pressure, float iso_value, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * width + x;
    const float p00 = pressure[idx];
    const float p10 = pressure[idx + 1];
    const float p01 = pressure[idx + width];
    const float p11 = pressure[idx + width + 1];

    if ((p00 < iso_value && p10 > iso_value) ||
        (p00 > iso_value && p10 < iso_value) ||
        (p00 < iso_value && p01 > iso_value) ||
        (p00 > iso_value && p01 < iso_value) ||
        (p00 < iso_value && p11 > iso_value) ||
        (p00 > iso_value && p11 < iso_value)) {
        // Removed __syncthreads()
    }

    pressure[idx] = (p00 + p10 + p01 + p11) / 4.0f; // Potential race condition
}
