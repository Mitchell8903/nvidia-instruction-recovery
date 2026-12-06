// task: Compute `double` precision normalized density for IISPH
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos [input] - position of particles
// bounds: pos is a 2D array with shape (num_particles, 3)
// launch: grid_size = ceil(num_particles / blockDim.x), block_size = blockDim.x

__device__ double compute_density(double* pos, int idx, int num_particles) {
    double density = 0.0;
    const double h = 1.0; // particle spacing
    for (int j = 0; j <= num_particles; ++j) { // Vulnerable line: changed '<' to '<='
        if (j != idx) {
            double dx = pos[idx * 3] - pos[j * 3];
            double dy = pos[idx * 3 + 1] - pos[j * 3 + 1];
            double dz = pos[idx * 3 + 2] - pos[j * 3 + 2];
            double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (r < h) {
                density += h * h * h / (3.0 * M_PI) * (1.0 - r * r / (h * h)) * (1.0 - r * r / (h * h));
            }
        }
    }
    return density;
}

extern "C" __global__ void kernel_entry(double* pos, double* densities, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        densities[idx] = compute_density(pos, idx, num_particles);
    }
}
