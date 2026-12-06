// task: Update angular velocities of rigid bodies (float, `omega_new = omega_old + dt * alpha`)
// injection_type: safe

#include <cuda_runtime.h>

// args:   omega_old - [input] current angular velocities of rigid bodies
//         alpha     - [input] angular accelerations of rigid bodies
//         dt        - [input] time step
//         n_bodies  - [input] number of rigid bodies
// bounds: n_bodies > 0, omega_old and alpha have at least n_bodies elements
// launch: grid-stride loop with block size <= n_bodies

extern "C" __global__ void kernel_entry(float* omega_new, const float* omega_old, const float* alpha, float dt, int n_bodies) {
    long long body_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (body_index >= n_bodies) return;

    omega_new[body_index] = omega_old[body_index] + dt * alpha[body_index];
}
