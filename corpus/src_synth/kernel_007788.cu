// task: Apply a user-defined force field during integration (float3)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p1: Pointer to particle positions (in)
//         p2: Pointer to particle velocities (out)
//         f:  Pointer to external forces (in)
// bounds: N particles, x, y, z in [0, 1]
// launch: N threads, no shared memory

__device__ float3 apply_force(float3 pos, float3 force) {
    // Apply the force directly
    return make_float3(pos.x + force.x, pos.y + force.y, pos.z + force.z);
}

extern "C" __global__ void kernel_entry(float3 *p1, float3 *p2, const float3 *f, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Apply the force field
    p2[idx] = apply_force(p1[idx], f[idx]);
}
