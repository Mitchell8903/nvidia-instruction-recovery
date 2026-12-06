// task: Update atomic positions and velocities using velocity Verlet integrator, float precision.
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos_ptr: pointer to particle positions, vel_ptr: pointer to particle velocities, acc_ptr: pointer to particle accelerations, dt: time step, inv_dt: inverse time step
// bounds: pos_ptr is 3*N floats (x,y,z coordinates of N particles), vel_ptr is 3*N floats, acc_ptr is 3*N floats, dt and inv_dt are floats
// launch: grid size must be (N/256 + 1) x 1 x 1, block size must be 256 x 1 x 1

extern "C" __global__ void kernel_entry(float* pos_ptr, float* vel_ptr, float* acc_ptr, float dt, float inv_dt) {
    const int N = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        // Update positions
        long long i0 = 3LL * idx;
        pos_ptr[i0] += vel_ptr[i0] * dt;
        pos_ptr[i0 + 1] += vel_ptr[i0 + 1] * dt;
        pos_ptr[i0 + 2] += vel_ptr[i0 + 2] * dt;

        // Update velocities
        vel_ptr[i0] += acc_ptr[i0] * dt * inv_dt;
        vel_ptr[i0 + 1] += acc_ptr[i0 + 1] * dt * inv_dt;
        vel_ptr[i0 + 2] += acc_ptr[i0 + 2] * dt * inv_dt;
    }
}
