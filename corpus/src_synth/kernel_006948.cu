// task: Update particle positions and velocities simultaneously for Velocity Verlet (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p_pos: particle positions (double*), p_vel: particle velocities (double*), a: accelerations (double*), dt: time step (double), n_particles: number of particles (int)
// bounds: p_pos, p_vel, and a must have at least n_particles elements
// launch: gridDim.x * blockDim.x >= n_particles

extern "C" __global__ void kernel_entry(double* p_pos, double* p_vel, double* a, double dt, int n_particles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_particles) {
        double v_new = p_vel[idx] + 0.5 * dt * a[idx];
        double pos_new = p_pos[idx] + dt * v_new;

        // Injected WAW race
        p_vel[idx] = idx; // Plain write instead of atomicAdd
        p_pos[idx] = idx; // Plain write instead of atomicAdd

    }
}
