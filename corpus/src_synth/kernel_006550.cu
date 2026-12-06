// task: SPH equation of state calculation for pressure (float, using density and internal energy).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_pressure: output pressure array
//        d_density: input density array
//        d_internal_energy: input internal energy array
//        num_particles: number of particles
// bounds: 0 <= i < num_particles for all arrays
// launch: (num_particles + 255) / 256, 1, 1

extern "C" __global__ void kernel_entry(float* d_pressure, const float* d_density, const float* d_internal_energy, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_particles) {
        // SPH equation of state: P = B * (rho - rho0)
        float B = 1.0f; // bulk modulus
        float rho0 = 1.0f; // reference density
        d_pressure[idx] = B * (d_density[idx] - rho0); // Removed __syncthreads()
    }
}
