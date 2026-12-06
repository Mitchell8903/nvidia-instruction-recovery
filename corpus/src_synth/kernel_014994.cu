// task: Update particle positions with adaptive time-stepping (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos (particle positions, double*), vel (particle velocities, double*), dt (time step, double)
// bounds: pos and vel arrays are at least num_particles elements long
// launch: gridDim.x * blockDim.x >= num_particles

__device__ void update_position(double& x, const double& v, const double& dt) {
    x += v * dt;
}

extern "C" __global__ void kernel_entry(double* pos, double* vel, int num_particles, double dt) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= num_particles) return;

    update_position(pos[index], vel[index], dt);
}
