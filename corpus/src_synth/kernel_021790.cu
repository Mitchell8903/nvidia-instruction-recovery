// task: Update particle local best for double precision swarm.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos - current positions of particles
//        vel - velocities of particles
//        acc - accelerations of particles
//        pbest_pos - positions of personal bests
//        pbest_val - values of personal bests
//        gbest_val - global best value
//        bounds: pos, vel, acc are [n_particles][3] doubles; pbest_pos is [n_particles][3] doubles; pbest_val and gbest_val are doubles
// launch: gridDim.x = 1; blockDim.x = n_particles

__device__ double distance(double* a, double* b) {
    return sqrtf(powf(a[0] - b[0], 2.0) + powf(a[1] - b[1], 2.0) + powf(a[2] - b[2], 2.0));
}

extern "C" __global__ void kernel_entry(double* pos, double* vel, double* acc, double* pbest_pos, double* pbest_val, double gbest_val) {
    const int particle_id = threadIdx.x;
    double cur_pbest_val = pbest_val[particle_id];
    
    // Update personal best if current position is better
    if (distance(pos + particle_id * 3, pbest_pos + particle_id * 3) < distance(pbest_pos + particle_id * 3, pos + particle_id * 3)) {
        pbest_pos[particle_id * 3] = pos[particle_id * 3];
        pbest_pos[particle_id * 3 + 1] = pos[particle_id * 3 + 1];
        pbest_pos[particle_id * 3 + 2] = pos[particle_id * 3 + 2];
        pbest_val[particle_id] = cur_pbest_val;
    }
    
    // Update global best if current personal best is better
    if (cur_pbest_val < gbest_val) {
        atomicMin((unsigned long long*)&pbest_val[particle_id], (unsigned long long)gbest_val);
        pbest_pos[particle_id * 3] = pos[particle_id * 3 + 1]; // Out-of-bounds read here
        pbest_pos[particle_id * 3 + 1] = pos[particle_id * 3 + 1];
        pbest_pos[particle_id * 3 + 2] = pos[particle_id * 3 + 2];
    }
}
