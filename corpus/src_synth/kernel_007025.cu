// task: Apply an external uniform electric field to charged particles (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to array of charged particles (x, y, z coordinates and charge)
// bounds: particles array is large enough to accommodate the grid size
// launch: grid-stride loop over particles; particles array must be padded for boundary conditions

__device__ float apply_field(float x, float y, float z, float electric_x, float electric_y, float electric_z) {
    return (x * electric_x + y * electric_y + z * electric_z);
}

extern "C" __global__ void kernel_entry(float* particles, int num_particles, float electric_x, float electric_y, float electric_z) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float x = particles[idx * 4];
    float y = particles[idx * 4 + 1];
    float z = particles[idx * 4 + 2];
    float charge = particles[idx * 4 + 3];

    // Update particle velocity (assuming uniform acceleration due to the field)
    particles[idx * 4 + 1] += charge * apply_field(x, y, z, electric_x, electric_y, electric_z) * 0.001; // Simplified integration step
}
