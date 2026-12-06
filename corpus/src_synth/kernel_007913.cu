// task: Compute `int` particle IDs that are active within a simulation snapshot
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ bool isActive(int x, int y, int z) {
    // Placeholder for actual active condition logic
    return (x >= 0 && x < 10) && (y >= 0 && y < 10) && (z >= 0 && z < 10);
}

extern "C" __global__ void kernel_entry(int* output, int nParticles, float* positions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(nParticles)) return;

    int x = static_cast<int>(positions[idx * 3]);
    int y = static_cast<int>(positions[idx * 3 + 1]);
    int z = static_cast<int>(positions[idx * 3 + 2]);

    output[idx] = isActive(x, y, z) ? idx : -1;

    __syncthreads(); // Barrier divergence: this sync is only inside the if branch
}
