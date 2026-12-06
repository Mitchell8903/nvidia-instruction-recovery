// task: Calculate gravitational potential at a specific query point (double, from all particles).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   positions - array of particle positions [double*], num_particles - number of particles [int], query_point - position of query point [double*], result - output potential at query point [double*]
// bounds: num_particles > 0, positions and query_point are valid double arrays
// launch: grid size is (num_particles + 255) / 256, block size is 256

extern "C" __global__ void kernel_entry(double* positions, int num_particles, double* query_point, double* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_particles) return;

    double dx = positions[idx * 3] - query_point[0]; // Original line
    double dy = positions[idx * 3 + 1] - query_point[1]; // Original line
    double dz = positions[idx * 3 + 2] - query_point[2]; // Original line

    double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 == 0) {
        r2 = 1e-6; // Avoid division by zero
    }

    *result += 1.0 / sqrt(r2);
}
