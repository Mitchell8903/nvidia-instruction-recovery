// task: Check for particle self-collision against a spatial hash grid (float3 pos, float radius, int cell_id, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* positions, float* radii, int* cell_ids, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    const float3 pos = positions[idx];
    const float radius = radii[idx];
    const int cell_id = cell_ids[idx];

    __shared__ float3 shared_positions[256];
    __shared__ float shared_radii[256];
    __shared__ int shared_cell_ids[256];

    shared_positions[threadIdx.x] = pos;
    shared_radii[threadIdx.x] = radius;
    shared_cell_ids[threadIdx.x] = cell_id;
    
    if (threadIdx.x < 128) { // Introduce barrier divergence
        __syncthreads();
    }

    for (int j = 0; j < 256; ++j) {
        if (j == threadIdx.x) continue;

        const float3 other_pos = shared_positions[j];
        const float other_radius = shared_radii[j];
        const int other_cell_id = shared_cell_ids[j];

        const float dx = pos.x - other_pos.x;
        const float dy = pos.y - other_pos.y;
        const float dz = pos.z - other_pos.z;
        const float distance = sqrtf(dx * dx + dy * dy + dz * dz);

        if (distance < radius + other_radius) {
            // Collision detected
            // Handle collision here (e.g., apply forces)
        }
    }
}
