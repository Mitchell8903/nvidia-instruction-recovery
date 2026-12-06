// task: Compute new positions for fluid particles, considering solid interactions (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos(float): particle positions, vel(float): velocities, solid_mask(char): solid interaction mask, dt(float): time step
// bounds: grid size is determined by the block and grid dimensions; positions are within grid bounds; solid_mask indices match positions
// launch: 1D grid, 1D block with at least as many threads as particles

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, char* solid_mask, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float3 p = {pos[idx * 3], pos[idx * 3 + 1], pos[idx * 3 + 2]};
    float3 v = {vel[idx * 3], vel[idx * 3 + 1], vel[idx * 3 + 2]};

    if (solid_mask[idx]) {
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                for (int k = -1; k <= 1; ++k) {
                    long long neighbor_idx = idx + i * gridDim.x * blockDim.x + j * blockDim.x + k;
                    if (neighbor_idx >= 0 && neighbor_idx < gridDim.x * blockDim.x && !solid_mask[neighbor_idx]) {
                        float3 n = {pos[neighbor_idx * 3], pos[neighbor_idx * 3 + 1], pos[neighbor_idx * 3 + 2]};
                        float d = distance(p, n);
                        if (d < 0.1f) { // Assuming a radius of 0.1 for solid interaction
                            v.x -= (p.x - n.x) / d;
                            v.y -= (p.y - n.y) / d;
                            v.z -= (p.z - n.z) / d;
                        }
                    }
                }
            }
        }
    }

    float3 new_pos = {p.x + v.x * dt, p.y + v.y * dt, p.z + v.z * dt};
    pos[idx * 3] = new_pos.x; // Out-of-bounds read here
    pos[idx * 3 + 1] = new_pos.y;
    pos[idx * 3 + 2] = new_pos.z;
}
