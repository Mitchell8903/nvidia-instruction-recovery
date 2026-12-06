// task: Update agent position using Euler integration (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos (output), vel (input), acc (input), dt (input)
// bounds: pos, vel, acc are valid pointers to float arrays; dt is a float
// launch: grid size corresponds to the number of agents; block size is 1

extern "C" __global__ void kernel_entry(float* pos, const float* vel, const float* acc, float dt) {
    long long idx = blockIdx.x;
    
    if (idx >= blockDim.x || idx >= gridDim.x * blockDim.x) return;

    // Update position using Euler integration
    pos[idx] += vel[idx] * dt + 0.5f * acc[idx] * dt * dt;
}
