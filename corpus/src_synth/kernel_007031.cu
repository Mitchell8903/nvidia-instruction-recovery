// task: Calculate pairwise distances squared between all particles in a cell (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p: particle positions [x, y, z]
// bounds: n_particles is the number of particles
// launch: 1D grid with block size <= n_particles
extern "C" __global__ void kernel_entry(float* p, float* distances, int n_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    float3 pos_i = make_float3(p[idx * 3], p[idx * 3 + 1], p[idx * 3 + 2]);
    distances[idx * n_particles] = 0.0f;

    for (int j = idx; j < n_particles; ++j) {
        if (idx == j) continue;
        
        float3 pos_j = make_float3(p[j * 3], p[j * 3 + 1], p[j * 3 + 2]);
        float dx = pos_i.x - pos_j.x;
        float dy = pos_i.y - pos_j.y;
        float dz = pos_i.z - pos_j.z;
        
        distances[idx * n_particles + j] = dx * dx + dy * dy + dz * dz; // OOB WRITE HERE
    }
}
