// task: Reset all ants' current tour lengths to zero (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pAnts - pointer to array of ants, nAnts - number of ants
// bounds: nAnts > 0
// launch: 1 block with at least nAnts threads

extern "C" __global__ void kernel_entry(float* pAnts, int nAnts) {
    const long long threadId = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadId <= static_cast<long long>(nAnts)) { // Out-of-bounds write vulnerability
        pAnts[threadId] = 0.0f; // Writing to one past the end of the array
    }
}
