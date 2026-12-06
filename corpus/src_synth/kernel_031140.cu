// task: Apply 3D anti-alias filter during NMO, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: Input 3D data (float)
// bounds: input_data is a 3D array of size x*y*z
// launch: gridDim.x = x, blockDim.x = y, gridDim.y = z, blockDim.y = 1

__device__ float interpolate(float* data, int x, int y, int z) {
    float value = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                int xi = __umul24(x, blockDim.x) + threadIdx.x + i;
                int yi = __umul24(y, blockDim.y) + blockIdx.y + j;
                int zi = z + k;
                if (xi >= 0 && xi < x && yi >= 0 && yi < y && zi >= 0 && zi < z) {
                    value += data[zi * y * x + yi * x + xi];
                }
            }
        }
    }
    return value / 27.0f;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int x, int y, int z) {
    int xi = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    int yi = __umul24(blockIdx.y, blockDim.y) + threadIdx.y;
    int zi = blockIdx.z;

    if (xi < x && yi < y && zi < z) {
        float interpolated_value = interpolate(input_data, x, y, z);
        output_data[zi * y * x + yi * x + xi] = interpolated_value;
    }
}
