// task: Update 2D particle positions and velocities using `double` precision Euler integration
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dt - time step, px, py, vx, vy - pointers to device arrays of particles' positions and velocities, n - number of particles
// bounds: n > 0
// launch: (n + blockDim.x - 1) / blockDim.x threads in one block

extern "C" __global__ void kernel_entry(double dt, double* px, double* py, double* vx, double* vy, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Update positions
    double x = px[idx];
    double y = py[idx];

    px[idx] += vx[idx] * dt;  // Removed __syncthreads() here
    py[idx] += vy[idx] * dt;  // Removed __syncthreads() here

    // Race condition introduced here: px[idx] and py[idx] are written before the read phase completes
}
