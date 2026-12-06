// task: Compute pressure force with atomic accumulation for thread-safe updates (float3)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* pressure, const float3* force, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    atomicAdd(&pressure[idx].x, force[idx].x);
    if (threadIdx.x % 2 == 0) __syncthreads();
    atomicAdd(&pressure[idx].y, force[idx].y);
    atomicAdd(&pressure[idx].z, force[idx].z);
}
