// task: Transform agent's local coordinates to global environment coordinates (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   agent_pos - float3, local_coords - float3
// bounds: none
// launch: grid-stride loop over all threads

extern "C" __global__ void kernel_entry(float3 *agent_pos, float3 *local_coords, float3 *global_coords) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < agent_pos->x * agent_pos->y * agent_pos->z) {
        global_coords[idx].x = agent_pos->x + local_coords[idx].x; // Removed __syncthreads()
        global_coords[idx].y = agent_pos->y + local_coords[idx].y;
        global_coords[idx].z = agent_pos->z + local_coords[idx].z;
    }
}
