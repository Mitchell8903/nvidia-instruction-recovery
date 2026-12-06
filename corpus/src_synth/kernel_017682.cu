// task: Compute N robot configuration potential energy considering gravity (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* potential, float gravity, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Introduce barrier divergence vulnerability
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Example operation: potential energy due to gravity for a single robot
    potential[idx] = gravity * idx;
}
