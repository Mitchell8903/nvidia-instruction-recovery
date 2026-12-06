// task: Compute Lennard-Jones forces for a subset of particles (float3, specific IDs).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos - float3 array of particle positions
//        ids - int array of particle IDs
//        mask - int array of particle inclusion masks
//        force - float4 array to store forces
// bounds: None, assumes all arrays are large enough
// launch: Grid-stride loop over all particles

extern "C" __global__ void kernel_entry(float3* pos, int* ids, int* mask, float4* force) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float3 p1 = pos[idx];
    int id1 = ids[idx];
    if (mask[id1] == 0) return;

    float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (long long j = idx + 1; j <= gridDim.x * blockDim.x; ++j) { // OOB WRITE HERE
        float3 p2 = pos[j];
        int id2 = ids[j];
        if (mask[id2] == 0) continue;

        float dx = p1.x - p2.x;
        float dy = p1.y - p2.y;
        float dz = p1.z - p2.z;
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 <= 0.0f) continue;

        float r6 = r2 * r2 * r2;
        float force_val = (48.0f / r6 - 24.0f / r2);
        f.x += force_val * dx;
        f.y += force_val * dy;
        f.z += force_val * dz;
    }

    atomicAdd(&force[id1].x, f.x);
    atomicAdd(&force[id1].y, f.y);
    atomicAdd(&force[id1].z, f.z);
}
