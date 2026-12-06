// task: Build a spatial hash grid for dynamic scenes (float3 particle_positions, int grid_cell_id, atomic add).
// injection_type: safe

// args:   float3* positions - input array of particle positions; int* cell_ids - output array of cell IDs; int num_particles - number of particles
// bounds: none
// launch: num_particles >= 1

#include <cuda_runtime.h>

__device__ int hash(float x, float y, float z) {
    return int((x * 37.0 + y * 41.0 + z * 43.0) / (256.0 * 256.0));
}

extern "C" __global__ void kernel_entry(float3* positions, int* cell_ids, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_particles) return;
    
    float3 pos = positions[idx];
    int x = hash(pos.x, 0.0, 0.0);
    int y = hash(pos.y, 0.0, 0.0);
    int z = hash(pos.z, 0.0, 0.0);
    int cell_id = (x << 16) | (y << 8) | z;
    
    atomicAdd(&cell_ids[cell_id], 1);
}
