// task: Use `__shfl_sync` for warp-wide reduction of per-particle energy (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double *energy: input per-particle energy array, double *result: output reduced energy
// bounds: nParticles is a multiple of warpSize
// launch: gridDim.x = 1, blockDim.x = warpSize

extern "C" __global__ void kernel_entry(double *energy, double *result) {
    int tid = threadIdx.x;
    __shared__ double sharedEnergy[32];

    // Load energy into shared memory
    if (tid < blockDim.x) {
        sharedEnergy[tid] = energy[blockIdx.x * blockDim.x + tid];
    }
    __syncthreads();

    // Perform warp-wide reduction with divergent thread
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedEnergy[tid] += sharedEnergy[tid + s];
        }
        if (tid == 0) { __syncthreads(); } // Divergent thread
    }

    // Write the result of this warp to global memory
    if (tid == 0) {
        result[blockIdx.x] = sharedEnergy[0];
    }
}
