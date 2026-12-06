// task: Volume rendering, float, iso-surface extraction (marching cubes vertex generation)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float interpolate(float v0, float v1, float f) {
    return v0 + (v1 - v0) * f;
}

extern "C" __global__ void kernel_entry(float* data, float iso, float3* out, int3 dim) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dim.x || y >= dim.y || z >= dim.z) return;

    float3 pos = make_float3(x, y, z);
    float v0 = data[(z * dim.y + y) * dim.x + x]; // Out-of-bounds read here
}
