// task: Compute `double` precision particle density for a fluid with temperature-dependent properties
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles - input array of double precision coordinates [3 * num_particles]
//        temperatures - input array of float precision temperatures [num_particles]
//        densities - output array of double precision densities [num_particles]
// bounds: num_particles > 0, particles[i*3] is x, particles[i*3+1] is y, particles[i*3+2] is z
// launch: grid-stride loop over num_particles

__device__ double calculateDensity(float temperature) {
    // Example density calculation based on temperature
    return static_cast<double>(temperature * 0.1);
}

extern "C" __global__ void kernel_entry(const double* particles, const float* temperatures, double* densities, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    double x = particles[idx * 3];
    double y = particles[idx * 3 + 1];
    double z = particles[idx * 3 + 2];

    // Assuming a simple cube for boundary conditions
    if (x < 0 || x > 1 || y < 0 || y > 1 || z < 0 || z > 1) return;

    densities[idx] = calculateDensity(temperatures[idx]); // Removed atomic guard
}
