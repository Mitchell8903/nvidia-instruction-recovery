// task: Calculate agent alignment force in a flock (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* align_force, const float* positions, const float* velocities, int num_agents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_agents) {
        return;
    }
    
    float avg_velocity[3] = {0.0f};
    int count = 0;
    
    for (int i = 0; i < num_agents; ++i) {
        if (i != idx) {
            float dist_sq = 0.0f;
            for (int d = 0; d < 3; ++d) {
                float diff = positions[idx * 3 + d] - positions[i * 3 + d];
                dist_sq += diff * diff;
            }
            
            if (dist_sq > 0.0f) {
                avg_velocity[0] += velocities[i * 3 + 0] / dist_sq;
                avg_velocity[1] += velocities[i * 3 + 1] / dist_sq;
                avg_velocity[2] += velocities[i * 3 + 2] / dist_sq;
                count++;
            }
        }
    }

    // Remove the synchronization barrier
    // __syncthreads();

    if (count > 0) {
        align_force[idx * 3 + 0] = avg_velocity[0] / count - velocities[idx * 3 + 0];
        align_force[idx * 3 + 1] = avg_velocity[1] / count - velocities[idx * 3 + 1];
        align_force[idx * 3 + 2] = avg_velocity[2] / count - velocities[idx * 3 + 2];
    }
}
