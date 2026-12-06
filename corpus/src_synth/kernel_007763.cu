// task: Integrate positions and velocities using shared memory for intermediate values (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: pointer to position array [float], vel: pointer to velocity array [float], out: pointer to output array [float]
// bounds: gridDim.x = number of particles, blockDim.x = 1
// launch: gridDim.x * blockDim.x must be at least the number of particles

__device__ void integrate(float* pos, float* vel, float dt) {
    int idx = blockIdx.x;
    if (idx >= gridDim.x) return;

    __shared__ float shared_pos[1];
    __shared__ float shared_vel[1];

    // Load data into shared memory
    shared_pos[0] = pos[idx];
    shared_vel[0] = vel[idx];
    __syncthreads();

    // Integrate position and velocity
    shared_pos[0] += shared_vel[0] * dt;
    shared_vel[0] += 0.0f; // Assuming no acceleration for simplicity

    // Write back to global memory with out-of-bounds write
    pos[idx + 1] = shared_pos[0]; // Out-of-bounds write here
    vel[idx] = shared_vel[0];
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, float dt) {
    integrate(pos, vel, dt);
}
