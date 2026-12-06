// task: Perform asynchronous PSO update for float particles (one particle per thread).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos - particle positions, vel - particle velocities, acc - particle accelerations,
//        best_pos - personal best positions, global_best - global best position, 
//        bounds - boundary limits for particles
// bounds: pos and best_pos are within bounds; vel, acc, global_best can be any float
// launch: gridDim.x = num_particles, blockDim.x = 1, shared mem size is sufficient to hold the thread's position and velocity

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* acc, float* best_pos, const float* global_best, const float* bounds) {
    long long idx = blockIdx.x;

    if (idx >= gridDim.x) return;

    // Temporary variables to hold the current and best positions
    float cur_pos = pos[idx];
    float best_cur_pos = best_pos[idx];

    // Update position based on velocity
    cur_pos += vel[idx];

    // Apply boundary conditions
    if (cur_pos < bounds[0]) {
        cur_pos = bounds[0];
        vel[idx] = -vel[idx]; // Invert velocity to simulate reflection
    } else if (cur_pos > bounds[1]) {
        cur_pos = bounds[1];
        vel[idx] = -vel[idx]; // Invert velocity to simulate reflection
    }

    // Update personal best position if the current position is better
    if (cur_pos < best_cur_pos) {
        best_cur_pos = cur_pos;
    }

    __syncthreads();  // Removed from here

    // Write back updated position and best position
    pos[idx] = cur_pos;  // Race condition: read before write
    best_pos[idx] = best_cur_pos;

    __syncthreads();
}
