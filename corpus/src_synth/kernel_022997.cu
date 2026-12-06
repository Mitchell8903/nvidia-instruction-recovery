// task: Update particle positions (double) by adding velocities, also applying a friction term.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_in - input particle positions (double), y_out - output particle positions (double)
// bounds: x_in and y_out are allocated with sufficient size to accommodate all particles
// launch: each block should contain enough threads to handle a subset of particles

__device__ double applyFriction(double velocity, double friction) {
    return velocity * (1.0 - friction);
}

extern "C" __global__ void kernel_entry(double* x_in, double* y_out, int num_particles, double friction) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        y_out[idx] = x_in[idx]; // Remove __syncthreads() here
        y_out[idx] += applyFriction(x_in[idx], friction);
    }
}
