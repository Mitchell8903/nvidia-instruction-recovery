// task: Initialize pBest positions (double) by copying current positions, ensuring aligned access.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos:       current positions (input, double)
//         pBest:     particle best positions (output, double)
//         nParticles: number of particles (int)
// bounds: pos and pBest arrays are at least nParticles elements long
// launch: (nParticles + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(double* pos, double* pBest, int nParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nParticles) { // Injected out-of-bounds read
        pBest[idx] = pos[idx];
    }
}
