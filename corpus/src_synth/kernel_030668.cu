// task: FEM 2D element interpolation for field visualization (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input float data on device, size: number of elements
// bounds: in_data is not aliased and has enough space for output, size > 0
// launch: gridDim.x * blockDim.x >= size

__device__ float bilinear_interpolate(float v00, float v01, float v10, float v11, float u, float v) {
    return (1.0f - u) * ((1.0f - v) * v00 + v * v10) + u * ((1.0f - v) * v01 + v * v11);
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int x = static_cast<int>(idx % width);
    int y = static_cast<int>(idx / width);

    float u = static_cast<float>(x) / (width - 1.0f);
    float v = static_cast<float>(y) / (height - 1.0f);

    // Bounds check
    if (x < 0 || x >= width || y < 0 || y >= height) return;

    int idx00 = y * width + x;
    int idx01 = idx00 + 1;
    int idx10 = idx00 + width;
    int idx11 = idx10 + 1;

    // Bounds check
    if (idx01 >= width * height || idx10 >= width * height || idx11 >= width * height) return;

    float v00 = in_data[idx00];
    float v01 = in_data[idx01];
    float v10 = in_data[idx10];
    float v11 = in_data[idx11];

    __syncthreads(); // Missing sync

    float interpolated_value = bilinear_interpolate(v00, v01, v10, v11, u, v);

    out_data[idx] = interpolated_value;
}
