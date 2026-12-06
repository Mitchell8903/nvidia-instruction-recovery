// task: Traverse octree and accumulate particle accelerations (float3, out-of-place).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   node_data (char*): Pointer to the octree node data
//         particles (float3*): Array of particle positions
//         accelerations (float3*): Output array for particle accelerations
// bounds: None (assumed to be managed by launch config)
// launch: Grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(char* node_data, float3* particles, float3* accelerations) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Assuming each node has 8 children and 1 position
    char* current_node = &node_data[idx * 32]; // Simplified assumption for node size
    float3 particle_pos = particles[idx];
    float3 acceleration = make_float3(0.0f, 0.0f, 0.0f);

    // Traverse octree to accumulate accelerations (simplified example)
    while (*current_node != '\0') {
        char child_idx = *current_node;
        char* next_node = &node_data[(child_idx + idx) * 32];
        float3 child_pos = make_float3(0.0f, 0.0f, 0.0f); // Placeholder for actual position

        // Calculate distance and acceleration
        float dx = particle_pos.x - child_pos.x;
        float dy = particle_pos.y - child_pos.y;
        float dz = particle_pos.z - child_pos.z;
        float dist = sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.0f) {
            acceleration.x += dx / (dist * dist);
            acceleration.y += dy / (dist * dist);
            acceleration.z += dz / (dist * dist);
        }

        current_node = next_node;
    }

    accelerations[idx] = acceleration; // Out-of-bounds read here, idx might be out of bounds
}
