// task: Zero out velocities for atoms identified as constrained (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vel: float* - Array of velocities for atoms
// bounds: vel is at least 3*N elements long, where N is the number of atoms
// launch: threads = N, blocks = 1

__device__ void zero_velocity(float& vx, float& vy, float& vz) {
    vx = 0.0f;
    vy = 0.0f;
    vz = 0.0f;
}

extern "C" __global__ void kernel_entry(float* vel, const char* constrained, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    if (threadIdx.x < 16) { // Introduce barrier divergence
        zero_velocity(vel[idx * 3], vel[idx * 3 + 1], vel[idx * 3 + 2]);
        __syncthreads(); // Barrier inside the branch
    }
}
