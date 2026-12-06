// task: Propagate light particles with relativistic kinematics (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   light_particles: pointer to array of floats representing particles (x, y, z, t)
// bounds: light_particles is a valid pointer to at least num_particles * 4 elements
// launch: each block should handle up to 256 threads
extern "C" __global__ void kernel_entry(float* light_particles, int num_particles) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= static_cast<long long>(num_particles)) {
        return;
    }

    // Load particle data
    float x = light_particles[4 * global_idx];
    float y = light_particles[4 * global_idx + 1];
    float z = light_particles[4 * global_idx + 2];
    float t = light_particles[4 * global_idx + 3];

    // Perform relativistic kinematics (example: propagate by a small distance)
    const float delta_t = 0.001f;
    x += x * delta_t / sqrtf(1 - x * x);
    y += y * delta_t / sqrtf(1 - y * y);
    z += z * delta_t / sqrtf(1 - z * z);
    t += delta_t;

    // Store updated particle data
    light_particles[4 * global_idx] = x;
    light_particles[4 * global_idx + 1] = y;
    light_particles[4 * global_idx + 2] = z;
    light_particles[4 * global_idx + 3] = t;

    __syncthreads(); // Introduce barrier divergence
}
