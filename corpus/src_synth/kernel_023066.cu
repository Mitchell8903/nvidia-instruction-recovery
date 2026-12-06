// task: Calculate velocity (float) with an additional "memory" term from previous gBest.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   fVelocity: output velocity, float*
//         fGbest: global best memory, const float*
//         fMemory: memory term, float
// bounds: none
// launch: (1, 1)
extern "C" __global__ void kernel_entry(float* fVelocity, const float* fGbest, float fMemory) {
    // Calculate velocity with memory term
    int idx = threadIdx.x;
    if (idx <= 1) { // Out-of-bounds read by accessing index 1 when only index 0 is valid
        fVelocity[idx] += fGbest[idx] + fMemory;
    }
}
