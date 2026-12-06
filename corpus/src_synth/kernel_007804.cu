// task: Compute velocity divergence and `a_div` for DFSPH (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n_particles: number of particles
// bounds: n_particles > 0, particle indices are valid
// launch: grid stride loop

__device__ float divergence(float v_x, float v_y, float v_z) {
    return v_x + v_y + v_z;
}

extern "C" __global__ void kernel_entry(int n_particles, const float* positions, const float* velocities, float* a_div) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_particles) {
        // Assuming each particle has x, y, z components
        float v_x = velocities[idx * 3];
        float v_y = velocities[idx * 3 + 1];
        float v_z = velocities[idx * 3 + 2];

        a_div[idx] = divergence(v_x, v_y, v_z);
    }
}
