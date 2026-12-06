// task: Implement a second-order Runge-Kutta step for scalar advection (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dt: time step, u_in: input velocity field, u_out: output velocity field, Nx: size of the grid in x direction
// bounds: Nx > 0
// launch: blockDim.x = 256, gridDim.x = (Nx + 255) / 256

extern "C" __global__ void kernel_entry(float dt, const float* u_in, float* u_out, int Nx) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Nx) {
        float ui = u_in[i];
        float ui1 = u_in[(i + 1) % Nx];
        float ui_m1 = u_in[(i - 1 + Nx) % Nx];

        // Runge-Kutta step
        float k1 = dt * ui;
        float k2 = dt * (ui_m1 + ui1) / 2.0f;

        u_out[i] = ui + k2;  // Removed __syncthreads() here

        float u_out_i = ui + k2;
    }
}
