// task: Update particle positions (double) by adding velocities, storing results out-of-place.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: input double array of particle positions, velocities: input double array of particle velocities, output: output double array for updated particle positions, n_particles: number of particles
// bounds: particles and velocities are at least n_particles long, output is at least n_particles long
// launch: grid size = (n_particles + 255) / 256; block size = 256

extern "C" __global__ void kernel_entry(double* particles, double* velocities, double* output, int n_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n_particles) { // Out-of-bounds read vulnerability
        output[idx] = particles[idx] + velocities[idx];
    }
}
