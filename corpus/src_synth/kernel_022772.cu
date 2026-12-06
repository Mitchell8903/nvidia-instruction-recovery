// task: Initialize gBest binary position (int) with the first particle's binary position.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos:       - Particle positions (input)
//        gBest:     - Best position found so far (output)
// bounds: pos is a 2D array with dimensions [numParticles][3]
// launch: grid stride loop, numParticles must be positive
extern "C" __global__ void kernel_entry(int* pos, int* gBest) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int i = idx; i <= 3; i += stride) {  // OOB WRITE: changed '<' to '<='
        if (i == 0) {
            atomicMin(gBest, pos[i]);
        }
    }

    __syncthreads();

    // Ensure gBest is updated correctly after all threads have finished
    if (idx == 0) {
        int minVal = *gBest;
        for (int i = blockDim.x; i < 3; ++i) {
            minVal = min(minVal, gBest[i]);
        }
        atomicMin(gBest, minVal);
    }
}
