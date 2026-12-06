// task: Check for self-collision of robot (sphere-sphere, float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   spheres_positions: [3 * num_spheres] positions of each sphere center
// bounds: num_spheres > 0
// launch: grid-stride loop with at least one block and one thread per sphere

extern "C" __global__ void kernel_entry(const float* spheres_positions, int num_spheres) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_spheres) {
        return;
    }
    
    const float3 pos1 = {spheres_positions[idx * 3], spheres_positions[idx * 3 + 1], spheres_positions[idx * 3 + 2]};
    
    __syncthreads();
    
    for (int j = idx + 1; j < num_spheres; ++j) {
        const float3 pos2 = {spheres_positions[j * 3], spheres_positions[j * 3 + 1], spheres_positions[j * 3 + 2]};
        
        const float dx = pos1.x - pos2.x;
        const float dy = pos1.y - pos2.y;
        const float dz = pos1.z - pos2.z;
        
        const float distance_squared = dx * dx + dy * dy + dz * dz;
        
        __syncthreads();
        
        if (distance_squared < 1.0f) {
            // Self-collision detected
            // Handle collision here or flag it for further processing
        }
    }
}
