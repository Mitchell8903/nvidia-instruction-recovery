// task: Apply Langevin dynamics friction and random forces to velocities (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dt - time step (float), gamma - friction coefficient (float), kT - thermal energy (float)
// bounds: nvels is a positive integer, velocities is a pointer to float array of size at least nvels
// launch: grid and block sizes must be such that nvels is divisible by the total number of threads

extern "C" __global__ void kernel_entry(float* velocities, int nvels, float dt, float gamma, float kT) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nvels) return;

    float v = velocities[idx];  // read
    __syncthreads();  // missing barrier here
    float dvdt = -gamma * v / kT + sqrt(2.0f * dt / kT);
    velocities[idx] += dvdt * dt;  // write
}
