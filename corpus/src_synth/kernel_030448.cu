// task: PIC apply external E-field to particles (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p_pos: positions of particles (float2*), e_field: electric field (float4)
// bounds: p_count is the number of particles
// launch: 1 block, multiple threads corresponding to each particle

extern "C" __global__ void kernel_entry(float2 *p_pos, float4 e_field) {
    int idx = threadIdx.x;
    if (idx < blockDim.x) {
        float2 pos = p_pos[idx];
        float4 field = e_field;

        // Apply E-field to position
        pos.x += field.x;
        pos.y += field.y;

        // Write back updated position
        p_pos[idx] = pos;
    }
}
