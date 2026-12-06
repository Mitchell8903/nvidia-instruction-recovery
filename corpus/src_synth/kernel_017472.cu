// task: Calculate total end-effector velocity from N joint velocities (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N - number of joints (int)
// bounds: N > 0
// launch: grid-stride loop, single block

__device__ float vector_add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* joint_velocities, int N, float* total_velocity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) {
        return;
    }

    float velocity = joint_velocities[idx];
    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    atomicAdd(total_velocity, velocity);
}
