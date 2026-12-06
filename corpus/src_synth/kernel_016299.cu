// task: Decay a resource field on a 3D grid using texture memory for lookup (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define GRID_SIZE 1024

__device__ float decay(float value, float decayRate) {
    return value * expf(-decayRate);
}

extern "C" __global__ void kernel_entry(
    const float* resourceField,
    float* decayedField,
    int width,
    int height,
    int depth,
    float decayRate
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        float value = resourceField[z * width * height + y * width + x];
        decayedField[z * width * height + y * width + x] = decay(value, decayRate); // WAW race
    }
}
