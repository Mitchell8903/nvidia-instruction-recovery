// task: Explicit RK4 step for a system of 2D ODEs (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   y0 - initial conditions (double), dt - time step (double)
// bounds: y0 is of size 2, dt > 0
// launch: grid-stride loop with blockDim.x = 1 and gridDim.x >= 2

__device__ double f(double t, double y) {
    return -y; // Example ODE: dy/dt = -y
}

extern "C" __global__ void kernel_entry(double *y0, double dt, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double k1 = dt * f(idx * dt, y0[idx]);
        double k2 = dt * f((idx * dt) + 0.5 * dt, y0[idx] + 0.5 * k1);
        double k3 = dt * f((idx * dt) + 0.5 * dt, y0[idx] + 0.5 * k2);
        double k4 = dt * f((idx * dt) + dt, y0[idx] + k3);

        y0[idx] += (k1 + 2*k2 + 2*k3 + k4) / 6.0; // WAW race introduced here
    }
}
