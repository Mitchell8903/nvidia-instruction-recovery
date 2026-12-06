// task: Initialize pBest positions (double) and pBest fitness (double) from initial states.
// injection_type: safe

#include <cuda_runtime.h>

// args:   pBestPos: output for best positions, pBestFit: output for best fitness, initStates: input initial states
// bounds: grid.x * blockDim.x must be at least the number of elements to initialize
// launch: 1D launch with grid and block size that covers all elements

extern "C" __global__ void kernel_entry(double* pBestPos, double* pBestFit, const double* initStates) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 0 || idx >= gridDim.x * blockDim.x) {
        return;
    }

    pBestPos[idx] = initStates[2 * idx];
    pBestFit[idx] = initStates[2 * idx + 1];
}
