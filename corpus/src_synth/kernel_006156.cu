// task: Update particle positions using Verlet integration (double, out-of-place, `x_new = 2*x_old - x_prev + a*dt^2`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double compute_acceleration(double mass, double force) {
    return force / mass;
}

extern "C" __global__ void kernel_entry(
    const double* x_prev, double* x_old, double* x_new,
    const double* forces, const double* masses,
    int n_particles, double dt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_particles) {
        return;
    }

    __shared__ double shared_forces[256];
    __shared__ double shared_masses[256];

    shared_forces[threadIdx.x] = forces[idx];
    shared_masses[threadIdx.x] = masses[idx];
    __syncthreads();

    double acc = compute_acceleration(shared_masses[threadIdx.x], shared_forces[threadIdx.x]);
    x_new[idx] = 2.0 * x_old[idx] - x_prev[idx] + acc * dt * dt; // WAW race here
}
