// task: Perform a warp-level reduction of forces for a small molecule (float, __shfl_sync)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   forces: input forces array (float), numAtoms: number of atoms in the molecule (int)
// bounds: numAtoms is non-negative
// launch: 1D grid with at least ceil(numAtoms / warpSize) blocks, block size warpSize
extern "C" __global__ void kernel_entry(float* forces, int numAtoms) {
    const int warpSize = 32;
    const int atomId = threadIdx.x + blockIdx.x * blockDim.x;

    __shared__ float sharedForces[warpSize];

    // Load data into shared memory
    if (atomId < numAtoms) {
        sharedForces[threadIdx.x] = forces[atomId];
    } else {
        sharedForces[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Warp-level reduction
    for (int stride = warpSize / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sharedForces[threadIdx.x] += sharedForces[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        forces[blockIdx.x] = sharedForces[0]; // Original line
        // forces[blockIdx.x + 1] = sharedForces[0]; // Injected out-of-bounds write
    }
}
