// task: Update agent velocity based on a sensed gradient (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vel: pointer to agent velocities (double*), grad: sensed gradient (double)
// bounds: grid size is N agents, block size is at least 1 thread per agent
// launch: one block per agent, one thread per agent

__device__ double clamp(double value, double min, double max) {
    return fmin(fmax(value, min), max);
}

extern "C" __global__ void kernel_entry(double* vel, const double grad, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Original: if (idx >= N) return;
    // Injected: No bounds check

    __shared__ double shared_vel[32];
    shared_vel[threadIdx.x] = vel[idx];
    __syncthreads();

    double new_vel = clamp(shared_vel[threadIdx.x] - grad, -1.0, 1.0);
    // Original: vel[idx] = new_vel;
    // Injected: Out-of-bounds write
    vel[idx + 1] = new_vel; // Shift index by +1
}
