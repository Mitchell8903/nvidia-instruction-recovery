// task: Batched particle-mesh collision detection (float, int, double for accuracy)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p_x, p_y, p_z: position data of particles
//         m_x, m_y, m_z: mesh data of particles
//         num_particles: number of particles
// bounds: num_particles > 0
// launch: grid size: (num_particles + 255) / 256; block size: 256

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float* p_x, float* p_y, float* p_z, 
                                       float* m_x, float* m_y, float* m_z, 
                                       int num_particles) {
    int particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= num_particles) return;

    __shared__ float s_p_x[256];
    __shared__ float s_p_y[256];
    __shared__ float s_p_z[256];
    s_p_x[threadIdx.x] = p_x[particle_id];
    s_p_y[threadIdx.x] = p_y[particle_id];
    s_p_z[threadIdx.x] = p_z[particle_id];

    float min_dist = 1e30f;
    for (int m_id = 0; m_id < num_particles; ++m_id) {
        if (m_id == particle_id) continue;

        float dist = distance(s_p_x[threadIdx.x], s_p_y[threadIdx.x], s_p_z[threadIdx.x],
                             m_x[m_id], m_y[m_id], m_z[m_id]);
        if (dist < min_dist) {
            min_dist = dist;
        }
    }

    // Swap the order of these two lines
    __syncthreads();  // Missing synchronization barrier

    // Store or use min_dist as needed
}
