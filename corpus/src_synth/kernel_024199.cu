// task: Trilinear 3D volume interpolation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define CLAMP(x, low, high) ((x) < (low) ? (low) : ((x) > (high) ? (high) : (x)))

__device__ float trilinear_interpolate(float* data, int width, int height, int depth,
                                        float x, float y, float z) {
    int x1 = floorf(x), x2 = ceilf(x);
    int y1 = floorf(y), y2 = ceilf(y);
    int z1 = floorf(z), z2 = ceilf(z);

    float dx = x - x1, dy = y - y1, dz = z - z1;

    float v000 = data[(z1 * height + y1) * width + x1];
    float v100 = data[(z1 * height + y1) * width + x2];
    float v010 = data[(z1 * height + y2) * width + x1];
    float v110 = data[(z1 * height + y2) * width + x2];
    float v001 = data[(z2 * height + y1) * width + x1];
    float v101 = data[(z2 * height + y1) * width + x2];
    float v011 = data[(z2 * height + y2) * width + x1];
    float v111 = data[(z2 * height + y2) * width + x2];

    float v00 = v000 * (1 - dx) + v100 * dx;
    float v10 = v010 * (1 - dx) + v110 * dx;
    float v01 = v001 * (1 - dx) + v101 * dx;
    float v11 = v011 * (1 - dx) + v111 * dx;

    float v0 = v00 * (1 - dy) + v10 * dy;
    float v1 = v01 * (1 - dy) + v11 * dy;

    return v0 * (1 - dz) + v1 * dz;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth,
                                        float x, float y, float z) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < width * height * depth) {
        // Move the synchronization barrier before the write to introduce a RAW race
        __syncthreads();

        float interpolated_value = trilinear_interpolate(input, width, height, depth, x, y, z);
        output[index] = interpolated_value;
    }
}
