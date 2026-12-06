// task: Combine velocity and position update for integer-based PSO (int).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vel: pointer to velocity array, pos: pointer to position array, mass: pointer to mass array, force: pointer to force array, dt: time step
// bounds: vel and pos arrays are 1D, of length N; mass and force arrays are 1D, of length M (M <= N); dt is a float
// launch: grid size is (N+255)/256, block size is 256

extern "C" __global__ void kernel_entry(int* vel, int* pos, const int* mass, const int* force, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x - 1) return;

    // Calculate the acceleration
    int acc = force[idx] / mass[idx];

    // Update velocity and position without synchronization
    int new_vel = vel[idx] + acc * dt;
    int new_pos = pos[idx] + vel[idx] * dt;

    // Bounds check for position
    if (new_pos < 0) new_pos = 0;
    else if (new_pos > 1000) new_pos = 1000;

    // Write back the updated values without synchronization
    vel[idx] = new_vel;
    pos[idx] = new_pos;
}
