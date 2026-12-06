// task: Calculate the displacement vectors of particles relative to a reference (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to array of doubles representing particle positions [3 * n_particles]
//         reference: pointer to double representing the reference position [3]
//         displacements: pointer to output array of doubles for displacement vectors [3 * n_particles]
// bounds: n_particles > 0
// launch: gridDim.x = (n_particles + blockDim.x - 1) / blockDim.x, blockDim.x >= 1

extern "C" __global__ void kernel_entry(double* particles, double* reference, double* displacements, int n_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_particles) {
        double x_ref = reference[0];
        double y_ref = reference[1];
        double z_ref = reference[2];

        // Introduce WAW data race by removing the if guard
        displacements[idx * 3] = particles[idx * 3] - x_ref;
        displacements[idx * 3 + 1] = particles[idx * 3 + 1] - y_ref;
        displacements[idx * 3 + 2] = particles[idx * 3 + 2] - z_ref;
    }
}
