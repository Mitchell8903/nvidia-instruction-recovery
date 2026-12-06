// task: Apply reflecting boundary conditions to agent velocity (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float reflect(float v, float boundary) {
    return v > 0 ? fminf(v, boundary) : fmaxf(v, -boundary);
}

extern "C" __global__ void kernel_entry(float* velocities, int num_agents, float boundary) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_agents)) return;

    // Removed __syncthreads()
    float v = velocities[idx];
    velocities[idx] = reflect(v, boundary);
}
