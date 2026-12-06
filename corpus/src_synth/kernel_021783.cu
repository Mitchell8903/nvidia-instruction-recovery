// task: Update particle position for float PSO (x = x + v).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   psos - pointer to PSO data
// bounds: each particle has at least 3 floats (x, y, z) and 3 floats (v_x, v_y, v_z)
// launch: grid stride loop over particles

__device__ void update_position(float* psos, int idx) {
    float x = psos[idx * 6 + 0];
    float y = psos[idx * 6 + 1];
    float z = psos[idx * 6 + 2];

    float vx = psos[idx * 6 + 3];
    float vy = psos[idx * 6 + 4];
    float vz = psos[idx * 6 + 5];

    x += vx;
    y += vy;
    z += vz;

    // Removed __syncthreads() to introduce WAR data race
    psos[idx * 6 + 0] = x;
    psos[idx * 6 + 1] = y;
    psos[idx * 6 + 2] = z;
}

extern "C" __global__ void kernel_entry(float* psos, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_particles) {
        update_position(psos, static_cast<int>(idx));
    }
}
