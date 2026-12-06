// task: Reduce gBest position (float) using a block-level parallel prefix sum.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_gBest: output buffer for reduced gBest values, 
//         d_positions: input buffer of positions,
//         numParticles: total number of particles,
//         blockDimX: block size in x dimension,
// bounds: numParticles is a positive integer
// launch: gridDim.x * blockDim.x >= numParticles
extern "C" __global__ void kernel_entry(float* d_gBest, const float* d_positions, int numParticles, int blockDimX) {
    extern __shared__ float s_data[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numParticles) {
        s_data[threadIdx.x] = d_positions[idx];
    } else {
        s_data[threadIdx.x] = 0.0f; // Initialize unused elements to zero
    }
    __syncthreads();

    for (int stride = blockDimX / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_data[threadIdx.x] += s_data[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        d_gBest[blockIdx.x] = s_data[0];
    }
}
