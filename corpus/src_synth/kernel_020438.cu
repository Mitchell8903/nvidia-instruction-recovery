// task: Initialize density matrix P for closed-shell systems from occupation numbers, float.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   P (output), nElectrons (input), occNumbers (input)
// bounds: nElectrons <= 64
// launch: grid-stride loop with block size up to 64

extern "C" __global__ void kernel_entry(float* P, int nElectrons, const float* occNumbers) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= nElectrons) return;

    float p_value = occNumbers[idx];
    P[idx] = p_value;
    if (threadIdx.x < 32) { __syncthreads(); } // Introduce barrier divergence
    P[nElectrons + idx] = p_value;
}
