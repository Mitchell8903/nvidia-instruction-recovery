// task: Compute electrostatic forces using a multipole expansion (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   charge: double* - array of charges
// bounds: 0 <= i < num_particles, 0 <= j < num_particles, i != j
// launch: 1D grid with block size [num_blocks], grid size [num_threads]

extern "C" __global__ void kernel_entry(double* charge, double* force, int num_particles) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= num_particles) return;

    for (int j = 0; j < num_particles; ++j) {
        if (i == j) continue;
        
        double dx = charge[j] - charge[i];
        double dist_squared = dx * dx;
        double inv_dist_cubed = 1.0 / (dist_squared * sqrt(dist_squared));
        force[i] += dx * inv_dist_cubed; // Removed __syncthreads()
    }
}
