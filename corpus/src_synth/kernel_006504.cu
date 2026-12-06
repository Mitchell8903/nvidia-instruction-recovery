// task: Compute Lennard-Jones forces using texture memory for parameters (float4).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   positions: float3* - pointer to particle positions
//         forces:  float4* - pointer to force buffer
//         params:  float4* - pointer to Lennard-Jones parameters in texture memory
// bounds: grid size is the number of particles, block size must be power of two
// launch: gridDim.x * blockDim.x must equal the number of particles
extern "C" __global__ void kernel_entry(float3* positions, float4* forces, float4* params) {
    const int tid = threadIdx.x;
    const int pid = blockIdx.x * blockDim.x + tid;

    if (pid >= gridDim.x * blockDim.x) return;

    const float3& pos_i = positions[pid];
    float4 force_i = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int j = 0; j < gridDim.x * blockDim.x; ++j) {
        if (j == pid) continue;

        const float3& pos_j = positions[j];
        const float4 param = params[j];

        const float dx = pos_i.x - pos_j.x;
        const float dy = pos_i.y - pos_j.y;
        const float dz = pos_i.z - pos_j.z;
        const float r2 = dx * dx + dy * dy + dz * dz;

        if (r2 > 0.0f) {
            const float r6 = r2 * r2 * r2;
            const float factor = param.x / r6 / r2 - param.y / r6;
            force_i.x += dx * factor;
            force_i.y += dy * factor;
            force_i.z += dz * factor;
        }
    }

    // Inject WAW data race
    forces[pid] = make_float4(force_i.x + __int_as_float(__float_as_int(force_i.x) + 1.0f),
                             force_i.y + __int_as_float(__float_as_int(force_i.y) + 2.0f),
                             force_i.z + __int_as_float(__float_as_int(force_i.z) + 3.0f),
                             0.0f);
}
