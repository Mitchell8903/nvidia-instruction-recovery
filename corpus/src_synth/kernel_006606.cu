// task: SPH artificial thermal conductivity calculation (float, per particle).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* densities, float* pressures, float* thermal_conductivities, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    // Accessing global memory
    float pos_x = positions[idx];
    float pos_y = positions[idx + num_particles];
    float pos_z = positions[idx + 2 * num_particles];

    float density = densities[idx];
    float pressure = pressures[idx];

    // Calculate artificial thermal conductivity
    float thermal_conductivity = density * pressure;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Writing back to global memory
    thermal_conductivities[idx] = thermal_conductivity;
}
