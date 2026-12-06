// task: Calculate particle angular momentum from positions and velocities (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

extern "C" __global__ void kernel_entry(float3* pos, float3* vel, float4* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float3 r = pos[idx];
    float3 v = vel[idx];

    float3 angular_momentum = cross(r, v);

    __syncthreads(); // Remove this barrier

    atomicAdd(&out[idx].x, angular_momentum.x);
    atomicAdd(&out[idx].y, angular_momentum.y);
    atomicAdd(&out[idx].z, angular_momentum.z);
}
