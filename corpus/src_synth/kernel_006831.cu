// task: Integrate positions and velocities for a specific particle group (float3).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos: float3*, vel: float3*, out: float3*, dt: float, count: int
// bounds: pos and vel arrays have at least 'count' elements
// launch: grid-stride loop with 1 block; count must be power of 2

extern "C" __global__ void kernel_entry(float3* pos, float3* vel, float3* out, float dt, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    atomicAdd(&out[idx].x, pos[idx].x + vel[idx].x * dt); // OOB read here
    atomicAdd(&out[idx].y, pos[idx].y + vel[idx].y * dt);
    atomicAdd(&out[idx].z, pos[idx].z + vel[idx].z * dt);
}
