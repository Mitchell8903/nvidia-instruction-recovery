// task: Ligand-receptor covalent bond formation simulation (float, reaction coordinate)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ligand_positions: pointer to array of ligand positions (float4)
// bounds: grid size must be a multiple of block size
// launch: blockDim.x = blockDim.y = blockDim.z = 16; gridDim.x * blockDim.x should match the number of ligands

__device__ float4 compute_reaction_coordinate(float4 pos1, float4 pos2) {
    float dx = pos2.x - pos1.x;
    float dy = pos2.y - pos1.y;
    float dz = pos2.z - pos1.z;
    return make_float4(dx * dx + dy * dy + dz * dz, 0.0f, 0.0f, 0.0f);
}

extern "C" __global__ void kernel_entry(float4* ligand_positions, float4* reaction_coordinates) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float4 pos1 = ligand_positions[idx];
    float4 pos2 = ligand_positions[(idx + 1) % (gridDim.x * blockDim.x)];
    reaction_coordinates[idx] = compute_reaction_coordinate(pos1, pos2); // Remove if (threadIdx.x == 0)
}
