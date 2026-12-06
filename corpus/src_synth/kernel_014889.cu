// task: Perform track propagation using Runge-Kutta 4th order (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double runge_kutta_4th(double k1, double k2, double k3, double k4) {
    return (k1 + 2 * k2 + 2 * k3 + k4) / 6.0;
}

extern "C" __global__ void kernel_entry(double* in_state, double* out_state, double dt, int num_steps) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_steps) return;

    double k1 = in_state[idx];
    double k2 = runge_kutta_4th(k1, 0.5 * dt * k1, 0.5 * dt * k1, dt * k1);
    double k3 = runge_kutta_4th(k1, 0.5 * dt * k2, 0.5 * dt * k2, dt * k2);
    double k4 = runge_kutta_4th(k1, dt * k3, dt * k3, dt * k3);

    __syncthreads(); // Removed the synchronization barrier here

    out_state[idx] = k1 + k2 + k3 + k4;
}
