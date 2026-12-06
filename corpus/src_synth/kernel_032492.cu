// task: Particle periodic boundary condition wrapping (float, modulo)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* particles, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > num_particles) return; // Change "<=" to ">"

    float wrap_value = 10.0f; // Example wrap value

    particles[idx] = fmod(particles[idx], wrap_value);
    if (particles[idx] < 0.0f) {
        particles[idx] += wrap_value;
    }
}
