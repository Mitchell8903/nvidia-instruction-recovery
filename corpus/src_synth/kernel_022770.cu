// task: Initialize pBest binary positions (int) by copying current binary positions.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* pBest,   // [out] Destination for best positions
    const int* positions,  // [in] Current binary positions
    int numParticles)        // [in] Number of particles
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numParticles)
    {
        pBest[idx] = positions[idx];
    }
}
