// task: Initialize pBest positions (float) in-place with current positions and fitness.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pBest: output array of best positions (float*), pos: input array of current positions (const float*), fitness: input array of fitness values (const float*), N: number of elements (int)
// bounds: pBest, pos, and fitness are valid arrays of length N
// launch: grid-stride loop, block size 256, threads per block

extern "C" __global__ void kernel_entry(float* pBest, const float* pos, const float* fitness, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Change from "<" to "<="
        pBest[idx] = pos[idx]; // Original line
    }
}
