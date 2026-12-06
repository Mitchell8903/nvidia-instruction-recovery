// task: Interpolate material properties across a triangle (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float v0, float v1, float v2, float u, float v) {
    return (1 - u - v) * v0 + u * v1 + v * v2;
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ v0, const float* __restrict__ v1, const float* __restrict__ v2,
    const float* __restrict__ u, const float* __restrict__ v,
    float* __restrict__ result,
    int num_triangles) {
    
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_triangles) return;

    __syncthreads(); // Remove this barrier
    float interpolated_value = interpolate(v0[tid], v1[tid], v2[tid], u[tid], v[tid]);
    result[tid] = interpolated_value; // Race here with the write above
}
