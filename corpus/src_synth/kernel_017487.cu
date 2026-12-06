// task: Calculate N link center of mass positions from joint angles (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* joint_angles, float* com_positions, int* offsets, int num_links) {
    long long link_index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (link_index >= num_links) {
        return;
    }
    
    const int base_link = offsets[link_index];
    const int next_link = offsets[link_index + 1];
    const int num_joints = next_link - base_link;
    
    float com_x = 0.0f, com_y = 0.0f, com_z = 0.0f;
    for (int i = 0; i < num_joints; ++i) {
        const float angle = joint_angles[base_link + i];
        const float cos_angle = cos(angle);
        const float sin_angle = sin(angle);
        
        // Assuming joint positions are in a local coordinate system
        com_x += cos_angle * (i + 1); // Simplified for example
        com_y += sin_angle * (i + 1); // Simplified for example
        com_z += i; // Simplified for example
    }
    
    if (threadIdx.x < 32) { __syncthreads(); } // Injected barrier divergence
    
    com_positions[link_index] = com_x;
    com_positions[link_index + 1] = com_y;
    com_positions[link_index + 2] = com_z;
}
