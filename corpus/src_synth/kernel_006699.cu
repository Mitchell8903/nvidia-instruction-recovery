// task: Rebuild neighbor lists for SPH particles using particle reordering (int, Morton).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pids:          pointer to particle IDs
//        positions:     pointer to particle positions
//        num_particles: number of particles in simulation
//        cell_size:     size of a cell for Morton encoding
//        neighbor_lists:pointer to the neighbor list data structure
// bounds:   num_particles is positive
// launch:   1D grid, block size multiple of warp size

extern "C" __global__ void kernel_entry(const int* pids, const float3* positions, int num_particles, float cell_size, int* neighbor_lists) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    // Morton encoding for spatial sorting
    long long morton_code = 0;
    morton_code |= ((long long)((int)(positions[idx].x / cell_size)) & 0xFFFFF) << 30;
    morton_code |= ((long long)((int)(positions[idx].y / cell_size)) & 0xFFFFF) << 15;
    morton_code |= ((long long)((int)(positions[idx].z / cell_size)) & 0xFFFFF);

    // Write the Morton code and particle ID to the neighbor list
    int offset = atomicAdd(neighbor_lists, 2);
    neighbor_lists[offset] = morton_code;  // WAW race here
    neighbor_lists[offset + 1] = pids[idx];
}
