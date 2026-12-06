// task: Integrate `double` particle positions using Leapfrog scheme.
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos:       [inout] Particle positions to be integrated
//         vel:       [inout] Particle velocities
//         acc:       [in]    Acceleration at current time step
//         dt:        [in]    Time step size
// bounds: pos and vel must be allocated with sufficient elements for all particles
// launch: gridDim.x should equal the number of particles, blockDim.x = 1
extern "C" __global__ void kernel_entry(double *pos, double *vel, const double *acc, double dt) {
    long long particle_id = blockIdx.x;

    // Bounds check
    if (particle_id >= gridDim.x) return;

    // Shared memory for velocities and accelerations to reduce global memory accesses
    __shared__ double s_vel[256];
    __shared__ double s_acc[256];

    int tid = threadIdx.x;
    s_vel[tid] = vel[particle_id];
    s_acc[tid] = acc[particle_id];
    __syncthreads();

    // Update position using Leapfrog scheme
    pos[particle_id] += (s_vel[tid] + 0.5 * s_acc[tid]) * dt;

    __syncthreads();
}
