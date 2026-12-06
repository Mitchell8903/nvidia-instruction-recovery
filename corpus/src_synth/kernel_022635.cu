// task: Initialize gBest position (double) with the first particle's position from constant memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pPos    - const double* pointing to particles' positions
// bounds: pPos must be accessible by all threads, grid size is 1D with any block size
// launch: Grid size of 1, block size must fit the number of particles

extern "C" __global__ void kernel_entry(const double* pPos, double* gBest) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check removed
    if (idx >= blockDim.x * gridDim.x) return;

    // Initialize gBest with the first particle's position
    if (idx == 0) {
        *gBest = pPos[1]; // Out-of-bounds read, accessing pPos[1] instead of pPos[0]
    }
}
