// task: 3D inverse Db2 DWT Y-slice processing (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data (input data), out_data (output data), width (width of the image), height (height of the image), depth (depth of the volume)
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height, gridDim.z * blockDim.z >= depth

__device__ float db2_filter(float a, float b, float c) {
    return (a - 2*b + c) / 4.0f;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height, int depth) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    // Perform 1D inverse Db2 DWT on the Y-slice
    float result = 0.0f;
    for (int k = -1; k <= 1; ++k) {
        int idx = z * width * height + y * width + x + k * width * height;
        if (idx >= 0 && idx < width * height * depth) {
            result += db2_filter(in_data[idx], in_data[idx + width * height], in_data[idx - width * height]);
        }
    }

    out_data[z * width * height + y * width + x] = result;
}
