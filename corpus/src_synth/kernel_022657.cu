// task: Initialize pBest positions (float2) by copying current positions.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float2 *pBestPositions - output buffer for pBest positions, float2 *currentPositions - input buffer for current positions, int count - number of particles
// bounds: count > 0
// launch: blockDim.x = 128; gridDim.x = (count + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float2 *pBestPositions, float2 *currentPositions, int count) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(count)) {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        pBestPositions[index] = currentPositions[index];
    }
}
