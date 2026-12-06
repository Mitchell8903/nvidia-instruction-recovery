// task: Initialize gBest position (float) with the first particle's position.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: array of particle positions
// bounds: pos is a 1D array with at least one element
// launch: grid stride loop, block size 1

extern "C" __global__ void kernel_entry(float* pos) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        extern __shared__ float s_bestPos[];
        s_bestPos[0] = pos[0];
        __syncthreads();
        if (threadIdx.x == 0) {
            pos[1] = s_bestPos[0]; // Out-of-bounds write
        }
    }
}
