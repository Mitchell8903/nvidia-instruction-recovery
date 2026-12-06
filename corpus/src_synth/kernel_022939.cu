// task: Initialize particle positions (double) from a pre-computed grid and random offset.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos (double*), grid (const double*), offset (const double*), numParticles (int)
// bounds: pos and grid are non-null, numParticles > 0
// launch: grid and offset have at least numParticles elements

__device__ void init_particle(double& pos, const double& gridVal, const double& offset) {
    pos = gridVal + offset;
}

extern "C" __global__ void kernel_entry(double* pos, const double* grid, const double* offset, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numParticles) {  // Introduce out-of-bounds write by changing '<' to '<='
        init_particle(pos[idx], grid[idx], offset[idx]);
    }
}
