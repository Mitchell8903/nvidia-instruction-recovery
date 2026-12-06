// task: Update agent position towards a target using steering behaviors (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos - agent's current position, target - target position, speed - agent speed, dt - time step
// bounds: pos and target are 3D vectors, speed is a scalar, dt is a scalar
// launch: grid-stride loop over all agents

extern "C" __global__ void kernel_entry(float* pos, const float* target, const float* speed, const float* dt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float dx = target[idx] - pos[idx];
    float dist = fmaxf(fabsf(dx), 1e-6f); // Avoid division by zero

    float steer = speed[idx] * dx / dist;
    pos[idx] += steer * dt[idx];

    __syncthreads(); // Introduce a write-after-write race by removing the if guard
}
