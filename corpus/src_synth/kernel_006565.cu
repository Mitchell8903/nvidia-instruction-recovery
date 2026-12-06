// task: SPH artificial dissipation calculation (float3, per particle).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p: particle positions and velocities, n: number of particles
// bounds: n > 0
// launch: grid-stride loop, shared memory size not specified
extern "C" __global__ void kernel_entry(float3 *p, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float4 v1 = make_float4(p[idx].x, p[idx].y, p[idx].z, 0.0f);
    float4 v2 = make_float4(p[(idx + 1) % n].x, p[(idx + 1) % n].y, p[(idx + 1) % n].z, 0.0f);

    float dx = v2.x - v1.x;
    float dy = v2.y - v1.y;
    float dz = v2.z - v1.z;

    float dissipation = dx * dx + dy * dy + dz * dz;

    // Apply artificial dissipation
    p[idx].x -= 0.5f * dissipation * dx; // out-of-bounds write here
    p[idx].y -= 0.5f * dissipation * dy;
    p[idx].z -= 0.5f * dissipation * dz;
}
