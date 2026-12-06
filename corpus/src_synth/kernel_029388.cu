// task: Compute per-face signed area for triangles (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float computeSignedArea(float3 v0, float3 v1, float3 v2) {
    return 0.5f * fma(v1.y, v2.z - v0.z, fma(v1.z, v0.y - v2.y, v2.x * v1.y - v1.x * v2.y));
}

extern "C" __global__ void kernel_entry(float* vertices, float* areas, int numTriangles) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < numTriangles) {
        int i0 = tid * 3;
        int i1 = i0 + 1;
        int i2 = i0 + 2;
        float3 v0 = {vertices[i0], vertices[i0 + 1], vertices[i0 + 2]};
        float3 v1 = {vertices[i1], vertices[i1 + 1], vertices[i1 + 2]};
        float3 v2 = {vertices[i2], vertices[i2 + 1], vertices[i2 + 2]};
        areas[tid] = computeSignedArea(v0, v1, v2); // Removed __syncthreads() here
    }
}
