// task: Berendsen thermostat velocity scaling (double, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vel: input/output velocities (double*, size_t)
// bounds: N > 0, vel points to valid memory of at least N elements
// launch: N must be a multiple of blockDim.x

__device__ double sqrt(double x) {
    return ::sqrt(x);
}

extern "C" __global__ void kernel_entry(double* vel, size_t N, double temperature_target, double dt) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Berendsen thermostat parameters
    const double tau = 0.1; // relaxation time

    __shared__ double v_local;
    v_local = vel[idx];
    __syncthreads();

    // Calculate the scaling factor
    double v_mean = v_local / (double)N;
    double lambda = sqrt(1.0 + dt * dt * tau * (temperature_target / v_mean - 1.0));

    // Scale the velocity
    v_local *= lambda;
    __syncthreads();

    vel[idx] = v_local; // Original line
    vel[idx + 1] = v_local; // Injected out-of-bounds write
}
