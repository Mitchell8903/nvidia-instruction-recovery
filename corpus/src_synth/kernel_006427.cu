// task: Apply a force due to a simplified potential energy function (float, `F = -d(U)/dx`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float compute_force(float U, float dUdx) {
    return -dUdx;
}

extern "C" __global__ void kernel_entry(float* forces, float* positions, float* potentials, int n_particles) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_particles) return;

    float position = positions[i];
    float potential = potentials[i];

    // Simplified potential energy function: U(x) = x^2
    float dUdx = 2.0f * position; // Derivative of U(x) = 2x

    forces[i] = compute_force(potential, dUdx);
}
