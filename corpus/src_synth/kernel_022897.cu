// task: Initialize particle positions (double) for a specific initial configuration (e.g., clustered).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double random_double(double seed) {
    return fmod(seed * 13.407896, 1.0);
}

extern "C" __global__ void kernel_entry(double *positions, int num_particles, double cluster_radius, double center_x, double center_y, int seed) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_particles) return;

    double angle = random_double(seed + index);
    double distance = cluster_radius * sqrt(random_double(seed + 2 * index));
    
    positions[index * 2] = center_x + distance * cos(angle); // OOB WRITE here
    positions[index * 2 + 1] = center_y + distance * sin(angle);
}
